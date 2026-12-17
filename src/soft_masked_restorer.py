"""Stage 1 Fast Path (PP 2 + PP 3): Soft-Masked BERT & Dual-Head 1-Pass Restorer.

Implements TWO directly comparable architectures under one unified ONNX-friendly interface
so the paper's Ablation Study can compare them apples-to-apples on the exact same data:
1. `architecture="soft_masked"` (True Soft-Masked BERT — Zhang et al., ACL 2020):
   - Lightweight BiGRU Detector over input token embeddings -> per-subword error probability p_i in [0, 1]
   - Soft-Masking Layer: e'_i = p_i * e_[MASK] + (1 - p_i) * e_i  (preserves clean tokens & English!)
   - Pretrained Encoder Corrector (BamiBERT / ViSoBERT / PhoBERT) over `inputs_embeds=e'`
   - Residual fusion + `torch.gather` word pooling -> Vietnamese Syllable Head (~7K classes + <KEEP>)
2. `architecture="dual_head"` (GECToR/Seq2Edit 1-Pass Baseline):
   - Pretrained Encoder directly over `input_ids` -> `torch.gather` word pooling
   - Parallel Action Gate Head (error prob p_i) + Syllable Head

Both architectures use pure `torch.gather` first-subword pooling so PyTorch training and
ONNX Runtime INT8 inference match 1-to-1 with zero pooling drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .candidate_generator import Candidate
from .qwerty_noise import weighted_telex_distance
from .telex_engine import decompose_to_telex
from .vietnamese_phonology import build_syllable_lexicon, is_valid_vietnamese_syllable, normalize_nfc, strip_all_diacritics

KEEP_TOKEN = "<KEEP>"
KEEP_ID = 0


class SyllableVocab:
    """Bijective mapping between valid Vietnamese syllables and class IDs (0 = <KEEP>)."""

    def __init__(self, syllables: Optional[Sequence[str]] = None) -> None:
        self.id_to_syl: List[str] = [KEEP_TOKEN]
        self.syl_to_id: Dict[str, int] = {KEEP_TOKEN: KEEP_ID}
        if syllables is None:
            syllables = sorted(build_syllable_lexicon().keys())
        for syl in syllables:
            self.add(syl)

    def add(self, syllable: str) -> int:
        s = normalize_nfc(syllable.lower().strip())
        if not s:
            return KEEP_ID
        if s not in self.syl_to_id:
            self.syl_to_id[s] = len(self.id_to_syl)
            self.id_to_syl.append(s)
        return self.syl_to_id[s]

    def get_id(self, syllable: str, default: int = -1) -> int:
        if syllable == KEEP_TOKEN:
            return KEEP_ID
        return self.syl_to_id.get(normalize_nfc(syllable.lower().strip()), default)

    def get_syllable(self, idx: int) -> str:
        return self.id_to_syl[idx] if 0 <= idx < len(self.id_to_syl) else KEEP_TOKEN

    def __len__(self) -> int:
        return len(self.id_to_syl)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.id_to_syl, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SyllableVocab":
        items = json.loads(path.read_text(encoding="utf-8"))
        vocab = cls(syllables=[])
        vocab.id_to_syl = list(items)
        vocab.syl_to_id = {s: i for i, s in enumerate(vocab.id_to_syl)}
        return vocab


def encode_words_first_subword(
    tokenizer,
    words: Sequence[str],
    max_subwords: int = 192,
) -> Tuple[List[int], List[int]]:
    """Tokenize word-split text and return `(input_ids, first_subword_indices)` for `torch.gather`."""
    bos_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

    input_ids: List[int] = [bos_id] if bos_id is not None else []
    word_indices: List[int] = []
    limit = max_subwords - (1 if eos_id is not None else 0)

    for idx, word in enumerate(words):
        piece = word if idx == 0 else f" {word}"
        sub_ids = tokenizer.encode(piece, add_special_tokens=False)
        if not sub_ids:
            sub_ids = tokenizer.encode(word, add_special_tokens=False)
        if not sub_ids:
            sub_ids = [tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0]
        if len(input_ids) + len(sub_ids) > limit:
            break
        word_indices.append(len(input_ids))
        input_ids.extend(sub_ids)

    if eos_id is not None:
        input_ids.append(eos_id)
    return input_ids, word_indices


def build_stage1_model_class():
    """Lazily construct the PyTorch `nn.Module` so lightweight modules stay torch-free."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel

    class ViRestoreStage1(nn.Module):
        """Unified ONNX-exportable Stage 1 Restorer supporting `soft_masked` (PP 2) and `dual_head` (PP 3)."""

        def __init__(
            self,
            backbone_name: str = "Qualcomm-AI-Research/BamiBERT",
            vocab_size: int = 7000,
            architecture: str = "soft_masked",
            mask_token_id: int = 4,
            dropout: float = 0.1,
            det_loss_weight: float = 0.40,
            label_smoothing: float = 0.05,
            trust_remote_code: bool = True,
            from_scratch_config: Optional[object] = None,
        ) -> None:
            super().__init__()
            if architecture not in ("soft_masked", "dual_head"):
                raise ValueError(f"Unsupported architecture='{architecture}'. Use 'soft_masked' or 'dual_head'.")

            self.backbone_name = backbone_name
            self.vocab_size = vocab_size
            self.architecture = architecture
            self.mask_token_id = int(mask_token_id)
            self.det_loss_weight = det_loss_weight
            self.label_smoothing = label_smoothing

            if from_scratch_config is not None:
                self.encoder = AutoModel.from_config(from_scratch_config)
            else:
                cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=trust_remote_code)
                self.encoder = AutoModel.from_pretrained(
                    backbone_name, config=cfg, trust_remote_code=trust_remote_code
                )

            hidden = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(dropout)
            self.syllable_head = nn.Linear(hidden, vocab_size)

            if architecture == "soft_masked":
                # Zhang et al. (ACL 2020): Lightweight BiGRU Detector -> per-subword error prob p_i
                self.detector_gru = nn.GRU(
                    input_size=hidden,
                    hidden_size=hidden // 2,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
                self.detector_proj = nn.Linear(hidden, 1)
            else:
                # Dual-Head 1-Pass Seq2Edit Detector over encoder contextual states
                self.action_proj = nn.Linear(hidden, 1)

        def enable_gradient_checkpointing(self) -> None:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                self.encoder.gradient_checkpointing_enable()

        def forward_logits(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            word_indices: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Pure tensor forward pass (directly exportable to ONNX).

            Args:
                input_ids:      [B, T]
                attention_mask: [B, T]
                word_indices:   [B, W] first-subword index per word
            Returns:
                syllable_logits: [B, W, V]
                word_det_logits: [B, W] (apply sigmoid -> error probability p_i in [0, 1])
            """
            gather_idx = word_indices.unsqueeze(-1).expand(-1, -1, self.encoder.config.hidden_size)

            if self.architecture == "soft_masked":
                embed_layer = self.encoder.get_input_embeddings()
                raw_embeds = embed_layer(input_ids)  # [B, T, H]
                # Pass explicit h0 so ONNX export supports dynamic batch sizes cleanly
                h0 = raw_embeds.new_zeros((2, raw_embeds.size(0), self.encoder.config.hidden_size // 2))
                det_hidden, _ = self.detector_gru(raw_embeds, h0)  # [B, T, H]
                subword_det_logits = self.detector_proj(det_hidden).squeeze(-1)  # [B, T]
                p_err = torch.sigmoid(subword_det_logits)  # [B, T]

                # Keep CLS (position 0) and PAD positions unmasked using pure ONNX-safe comparison
                pos_idx = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
                non_cls = (pos_idx > 0).to(p_err.dtype)
                p_mask = (p_err * attention_mask.to(p_err.dtype) * non_cls).unsqueeze(-1)  # [B, T, 1]

                mask_id_t = torch.full((1, 1), self.mask_token_id, dtype=torch.long, device=input_ids.device)
                mask_embed = embed_layer(mask_id_t).to(raw_embeds.dtype)  # [1, 1, H]
                soft_embeds = p_mask.to(raw_embeds.dtype) * mask_embed + (1.0 - p_mask.to(raw_embeds.dtype)) * raw_embeds

                enc_out = self.encoder(inputs_embeds=soft_embeds, attention_mask=attention_mask)
                # Residual skip connection from raw embeddings (Zhang et al., ACL 2020)
                fused = enc_out.last_hidden_state + raw_embeds
                word_repr = self.drop(self.norm(torch.gather(fused, dim=1, index=gather_idx)))
                syl_logits = self.syllable_head(word_repr)
                word_det_logits = torch.gather(subword_det_logits, dim=1, index=word_indices)
                return syl_logits, word_det_logits

            # Dual-head 1-pass architecture
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            word_repr = self.drop(self.norm(torch.gather(enc_out.last_hidden_state, dim=1, index=gather_idx)))
            syl_logits = self.syllable_head(word_repr)
            word_det_logits = self.action_proj(word_repr).squeeze(-1)
            return syl_logits, word_det_logits

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            word_indices: torch.Tensor,
            syllable_labels: Optional[torch.Tensor] = None,
            det_labels: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            syl_logits, det_logits = self.forward_logits(input_ids, attention_mask, word_indices)
            out: Dict[str, torch.Tensor] = {
                "syllable_logits": syl_logits,
                "det_logits": det_logits,
                "det_probs": torch.sigmoid(det_logits),
            }
            if syllable_labels is not None:
                loss_syl = F.cross_entropy(
                    syl_logits.reshape(-1, self.vocab_size),
                    syllable_labels.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=self.label_smoothing,
                )
                total = loss_syl
                if det_labels is not None:
                    valid_det = det_labels >= 0
                    if valid_det.any():
                        loss_det = F.binary_cross_entropy_with_logits(
                            det_logits[valid_det].float(),
                            det_labels[valid_det].float(),
                        )
                        total = total + self.det_loss_weight * loss_det
                        out["det_loss"] = loss_det
                out["syllable_loss"] = loss_syl
                out["loss"] = total
            return out

        def save_checkpoint(self, save_dir: Path, tokenizer, vocab: SyllableVocab) -> None:
            save_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                "backbone_name": self.backbone_name,
                "architecture": self.architecture,
                "vocab_size": len(vocab),
                "mask_token_id": self.mask_token_id,
                "det_loss_weight": self.det_loss_weight,
                "label_smoothing": self.label_smoothing,
            }
            (save_dir / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            vocab.save(save_dir / "syllable_vocab.json")
            self.encoder.config.save_pretrained(str(save_dir))
            tokenizer.save_pretrained(str(save_dir))
            torch.save(self.state_dict(), save_dir / "stage1_weights.pt")

        @classmethod
        def load_checkpoint(
            cls,
            ckpt_dir: Path,
            device: Optional[str] = None,
            trust_remote_code: bool = True,
        ):
            from transformers import AutoConfig, AutoTokenizer

            meta = json.loads((ckpt_dir / "model_meta.json").read_text(encoding="utf-8"))
            vocab = SyllableVocab.load(ckpt_dir / "syllable_vocab.json")
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
            cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)

            model = cls(
                backbone_name=meta["backbone_name"],
                vocab_size=len(vocab),
                architecture=meta.get("architecture", "soft_masked"),
                mask_token_id=meta.get("mask_token_id", tokenizer.mask_token_id or 4),
                det_loss_weight=meta.get("det_loss_weight", 0.40),
                label_smoothing=meta.get("label_smoothing", 0.05),
                from_scratch_config=cfg,
            )
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model.load_state_dict(torch.load(ckpt_dir / "stage1_weights.pt", map_location=dev))
            infer_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            model = model.to(dev, dtype=infer_dtype)
            model.eval()
            return model, tokenizer, vocab, dev

    return ViRestoreStage1


def export_stage1_to_onnx(ckpt_dir: Path, quantize_int8: bool = True) -> Path:
    """Export a saved Stage 1 checkpoint (Soft-Masked or Dual-Head) to ONNX (and optional INT8)."""
    import torch

    cls = build_stage1_model_class()
    model, _tok, _vocab, _dev = cls.load_checkpoint(ckpt_dir, device="cpu")
    model = model.float().eval()

    class _ExportWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, word_indices):
            return self.inner.forward_logits(input_ids, attention_mask, word_indices)

    wrapper = _ExportWrapper(model)
    fp32_path = ckpt_dir / "model_fp32.onnx"
    dummy_ids = torch.randint(0, 100, (1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    dummy_widx = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask, dummy_widx),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "word_indices"],
        output_names=["syllable_logits", "det_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "word_indices": {0: "batch", 1: "num_words"},
            "syllable_logits": {0: "batch", 1: "num_words"},
            "det_logits": {0: "batch", 1: "num_words"},
        },
        opset_version=14,
        dynamo=False,
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = ckpt_dir / "model_int8.onnx"
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        return int8_path
    return fp32_path


class _FastJsonTokenizer:
    """Lightweight `tokenizers.Tokenizer` wrapper so ONNX inference works across transformers 4.x & 5.x."""

    def __init__(self, ckpt_dir: Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
        cfg_p = ckpt_dir / "tokenizer_config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}

        def _tok_str(val, default: str) -> str:
            if isinstance(val, dict):
                return str(val.get("content", default))
            return str(val) if val else default

        self.cls_token_id = self._tok.token_to_id(_tok_str(cfg.get("cls_token", cfg.get("bos_token")), "<s>"))
        self.bos_token_id = self.cls_token_id
        self.sep_token_id = self._tok.token_to_id(_tok_str(cfg.get("sep_token", cfg.get("eos_token")), "</s>"))
        self.eos_token_id = self.sep_token_id
        self.unk_token_id = self._tok.token_to_id(_tok_str(cfg.get("unk_token"), "<unk>"))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)


def _is_physically_plausible_edit(orig_low: str, cand_low: str) -> bool:
    """Allow neural edit candidates that are diacritic-equivalent or close in 2D Telex/QWERTY space."""
    if orig_low == cand_low:
        return True
    if strip_all_diacritics(orig_low) == strip_all_diacritics(cand_low):
        return True
    if not is_valid_vietnamese_syllable(cand_low):
        return False
    orig_tx = (decompose_to_telex(orig_low) or [orig_low])[0]
    cand_tx = (decompose_to_telex(cand_low) or [cand_low])[0]
    return weighted_telex_distance(orig_tx, cand_tx) <= 3.00


class ConstrainedStage1Scorer:
    """Unified Stage 1 Fast-Path Scorer (supports both PyTorch and ONNX Runtime INT8 checkpoints)."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        backend: str = "auto",
        device: Optional[str] = None,
        alpha_neural: float = 1.00,
        beta_channel: float = 0.10,
        det_gate_weight: float = 0.00,
        keep_bias: float = 0.00,
        allow_neural_local_edits: bool = True,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.alpha_neural = alpha_neural
        self.beta_channel = beta_channel
        self.det_gate_weight = det_gate_weight
        self.keep_bias = keep_bias
        self.allow_neural_local_edits = allow_neural_local_edits

        onnx_int8 = self.ckpt_dir / "model_int8.onnx"
        onnx_fp32 = self.ckpt_dir / "model_fp32.onnx"
        use_onnx = (backend == "onnx") or (backend == "auto" and (onnx_int8.exists() or onnx_fp32.exists()))

        if use_onnx:
            import os
            import numpy as np
            import onnxruntime as ort

            self._mode = "onnx"
            self.np = np
            self.vocab = SyllableVocab.load(self.ckpt_dir / "syllable_vocab.json")
            if (self.ckpt_dir / "tokenizer.json").exists():
                self.tokenizer = _FastJsonTokenizer(self.ckpt_dir)
            else:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(str(self.ckpt_dir), trust_remote_code=True)
            onnx_file = onnx_int8 if onnx_int8.exists() else onnx_fp32
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
            avail = ort.get_available_providers()
            provs = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=provs)
        else:
            import torch

            self._mode = "torch"
            self.torch = torch
            cls = build_stage1_model_class()
            self.model, self.tokenizer, self.vocab, self.device = cls.load_checkpoint(self.ckpt_dir, device=device)

    def _run_forward(self, word_tokens: Sequence[str]):
        """Return `(per_word_log_probs [W, V] ndarray, per_word_det_probs [W] list)` — zero `.tolist()` overhead."""
        ids, widx = encode_words_first_subword(self.tokenizer, word_tokens)
        if not widx:
            return [], []

        if self._mode == "onnx":
            np = self.np
            syl_logits, det_logits = self.session.run(
                None,
                {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                    "word_indices": np.array([widx], dtype=np.int64),
                },
            )
            syl = syl_logits[0]  # [W, V]
            det = det_logits[0]  # [W]
            syl_max = np.max(syl, axis=-1, keepdims=True)
            syl_lp = (syl - syl_max) - np.log(np.sum(np.exp(syl - syl_max), axis=-1, keepdims=True))
            det_p = 1.0 / (1.0 + np.exp(-np.clip(det, -30.0, 30.0)))
            return syl_lp, det_p.tolist()

        torch = self.torch
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_t = torch.ones_like(ids_t)
        widx_t = torch.tensor([widx], dtype=torch.long, device=self.device)
        with torch.no_grad():
            syl_logits, det_logits = self.model.forward_logits(ids_t, mask_t, widx_t)
            syl_lp = torch.log_softmax(syl_logits[0].float(), dim=-1).cpu().numpy()
            det_p = torch.sigmoid(det_logits[0].float()).cpu().tolist()
        return syl_lp, det_p

    def decode(
        self,
        word_tokens: Sequence[str],
        candidate_lists: Sequence[Sequence[Candidate]],
        context_tokens: Optional[Sequence[str]] = None,
        word_to_ctx_idx: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Candidate], List[float], List[float]]:
        """Constrained Noisy-Channel decoding gated by Detector error probabilities."""
        n = len(word_tokens)
        if n == 0:
            return [], [], []

        if context_tokens is not None and word_to_ctx_idx is not None:
            ctx_lps, ctx_dets = self._run_forward(context_tokens)
            syl_lps = [ctx_lps[idx] if idx < len(ctx_lps) else [] for idx in word_to_ctx_idx]
            det_probs = [ctx_dets[idx] if idx < len(ctx_dets) else 0.0 for idx in word_to_ctx_idx]
        else:
            syl_lps, det_probs = self._run_forward(word_tokens)
        chosen: List[Candidate] = []
        confidences: List[float] = []
        out_det: List[float] = []

        for i in range(n):
            cands = candidate_lists[i]
            if not cands:
                continue
            p_err = det_probs[i] if i < len(det_probs) else 0.0
            out_det.append(p_err)

            if cands[0].channel in ("protected", "teencode_preserve", "casual_keep") or (
                len(cands) == 1 and not self.allow_neural_local_edits
            ):
                chosen.append(cands[0])
                confidences.append(1.0)
                continue
            if i >= len(syl_lps) or len(syl_lps[i]) == 0:
                chosen.append(cands[0])
                confidences.append(0.5)
                continue

            orig_low = normalize_nfc(word_tokens[i].lower())
            lp_row = syl_lps[i]
            lp_keep_cls = float(lp_row[KEEP_ID])
            lp_keep_det = math.log(max(1.0 - p_err, 1e-6))
            lp_fix_det = math.log(max(p_err, 1e-6))

            # Augment candidate pool with Stage 1's top-1 neural prediction if phonologically/Telex plausible
            eval_cands = list(cands)
            if self.allow_neural_local_edits:
                top1_id = int(lp_row.argmax()) if hasattr(lp_row, "argmax") else max(range(len(lp_row)), key=lambda k: lp_row[k])
                if top1_id != KEEP_ID:
                    top1_syl = self.vocab.get_syllable(top1_id)
                    if (
                        top1_syl != orig_low
                        and all(normalize_nfc(c.text.lower()) != top1_syl for c in eval_cands)
                        and _is_physically_plausible_edit(orig_low, top1_syl)
                    ):
                        eval_cands.append(
                            Candidate(top1_syl, "neural_local", -0.20, 0.40, f"neural plausible '{orig_low}' -> '{top1_syl}'")
                        )

            # In formal mode, teencode_* candidates come from explicit TeencodeLexicon; Stage 1 was trained
            # in casual mode (`ko -> <KEEP>`), so do not let casual `<KEEP>` veto formal teencode expansions.
            has_teencode_cand = any(c.channel.startswith("teencode_") for c in eval_cands)

            scores: List[float] = []
            for cand in eval_cands:
                c_low = normalize_nfc(cand.text.lower())
                if cand.channel.startswith("teencode_"):
                    first_sid = self.vocab.get_id(c_low.split()[0], default=-1)
                    head_lp = float(lp_row[first_sid]) if first_sid > 0 else -3.0
                    # Blend strong teencode lexicon prior with mild contextual hint
                    scores.append(0.18 * head_lp + 1.20 * cand.channel_log_prob)
                    continue

                sid = self.vocab.get_id(c_low, default=-1)
                if c_low == orig_low:
                    if has_teencode_cand:
                        # Formal mode: keep original teencode only if lexicon prior is weak
                        scores.append(1.20 * cand.channel_log_prob - 1.25)
                    else:
                        neural_lp = max(lp_keep_cls, float(lp_row[sid]) if sid > 0 else -12.0)
                        neural_lp += self.det_gate_weight * lp_keep_det + self.keep_bias
                        # Respect high-confidence neural <KEEP> on proper nouns/OOV (do not apply keep_oov -4.8 penalty!)
                        ch_lp = 0.0 if (lp_keep_cls > -0.35 and cand.channel == "keep_oov") else cand.channel_log_prob
                        scores.append(self.alpha_neural * neural_lp + self.beta_channel * ch_lp)
                else:
                    neural_lp = (float(lp_row[sid]) if sid > 0 else -12.0) + self.det_gate_weight * lp_fix_det
                    scores.append(self.alpha_neural * neural_lp + self.beta_channel * cand.channel_log_prob)

            best_idx = max(range(len(scores)), key=lambda k: scores[k])
            max_sc = scores[best_idx]
            exps = [math.exp(max(s - max_sc, -30.0)) for s in scores]
            conf = exps[best_idx] / (sum(exps) or 1.0)
            chosen.append(eval_cands[best_idx])
            confidences.append(conf)

        return chosen, confidences, out_det
