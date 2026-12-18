"""Stage 2 Slow Path (PP 4 + PP 6): Dual-Mode Control-Token SLM with Prompt Lookup Decoding (PLD).

Supports:
1. Seq2Seq SLMs (`vinai/bartpho-syllable`, `nrl-ai/vn-spell-correction-small/base`, `VietAI/vit5-base`)
2. Causal Decoder-Only SLMs (`Qwen/Qwen3-0.6B`, `sail/Sailor2-1B-Chat`) + optional PEFT LoRA adapter
3. Control Tokens (`<casual>` vs `<formal>`) for style-controlled restoration (PP 6)
4. Real Prompt Lookup Decoding (`prompt_lookup_num_tokens`) for 2x-5x lossless inference speedup (PP 4)
5. Lightweight keystroke-distance anti-hallucination guard (pure QWERTY/Telex physics, zero hardcoded wordlists)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .qwerty_noise import weighted_telex_distance
from .telex_engine import decompose_to_telex
from .vietnamese_phonology import is_valid_vietnamese_syllable, normalize_nfc, strip_all_diacritics


def format_stage2_prompt(text: str, mode: str = "casual", arch: str = "seq2seq") -> str:
    """Format input with explicit Control Token `<casual>` or `<formal>` (PP 6)."""
    tag = "<formal>" if mode == "formal" else "<casual>"
    clean = normalize_nfc(text.strip())
    if arch == "causal":
        return f"{tag} [IN] {clean}\n[OUT] "
    return f"{tag} {clean}"


def is_plausible_stage2_rewrite(src: str, pred: str, mode: str = "casual") -> bool:
    """Pure physics/structure sanity guard to reject severe Stage 2 hallucinations."""
    s_toks = normalize_nfc(src.strip()).split()
    p_toks = normalize_nfc(pred.strip()).split()
    if not s_toks or not p_toks:
        return False
    # Allow wider expansion in formal mode ('ntn' -> 'như thế nào'), tighter in casual
    max_ratio = 1.85 if mode == "formal" else 1.35
    if len(p_toks) > max(len(s_toks) + 6, int(len(s_toks) * max_ratio)):
        return False
    if len(p_toks) < max(1, int(len(s_toks) * 0.60)):
        return False
    # For same-length casual outputs, check average keystroke plausibility
    if mode == "casual" and len(s_toks) == len(p_toks):
        bad = 0
        for st, pt in zip(s_toks, p_toks):
            s_low, p_low = st.lower(), pt.lower()
            if s_low == p_low or strip_all_diacritics(s_low) == strip_all_diacritics(p_low):
                continue
            s_tx = (decompose_to_telex(s_low) or [s_low])[0]
            p_tx = (decompose_to_telex(p_low) or [p_low])[0]
            dist = weighted_telex_distance(s_tx, p_tx)
            if dist > max(2.8, 0.70 * max(len(s_tx), len(p_tx))) and is_valid_vietnamese_syllable(s_low):
                bad += 1
        if bad > max(2, int(0.40 * len(s_toks))):
            return False
    return True


@dataclass
class Stage2Output:
    text: str
    latency_ms: float
    used_pld: bool
    reverted_by_guard: bool = False


class Stage2SLM:
    """Slow-Path Generative SLM supporting Control Tokens (`<casual>`/`<formal>`) & Prompt Lookup Decoding."""

    def __init__(
        self,
        model_id_or_dir: str | Path,
        arch: str = "seq2seq",
        lora_adapter_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        use_pld: bool = True,
        pld_num_tokens: int = 5,
        use_control_token: bool = True,
    ) -> None:
        import json
        import os
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            PreTrainedTokenizerFast,
        )

        self.torch = torch
        self.arch = arch
        self.use_pld = use_pld
        self.pld_num_tokens = pld_num_tokens
        self.use_control_token = use_control_token
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        model_ref = str(model_id_or_dir)
        tok_ref = (
            str(lora_adapter_dir)
            if (lora_adapter_dir is not None and (Path(lora_adapter_dir) / "tokenizer_config.json").exists())
            else model_ref
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_ref, trust_remote_code=True)
        except TypeError:
            # transformers 5.x breaks legacy SentencePiece Unigram (e.g. ViT5); load saved tokenizer.json directly.
            tok_dir = Path(tok_ref)
            tok_json = tok_dir / "tokenizer.json"
            if tok_json.exists():
                cfg_p = tok_dir / "tokenizer_config.json"
                cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                def _tok_val(v, default):
                    return str(v.get("content", default)) if isinstance(v, dict) else (str(v) if v else default)
                self.tokenizer = PreTrainedTokenizerFast(
                    tokenizer_file=str(tok_json),
                    eos_token=_tok_val(cfg.get("eos_token"), "</s>"),
                    pad_token=_tok_val(cfg.get("pad_token"), "<pad>"),
                    unk_token=_tok_val(cfg.get("unk_token"), "<unk>"),
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(tok_ref, use_fast=False, trust_remote_code=True)
        if self.arch == "causal" and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.device == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif self.device == "cuda" and self.arch == "causal":
            dtype = torch.float16
        else:
            dtype = torch.float32
        loader = AutoModelForCausalLM if self.arch == "causal" else AutoModelForSeq2SeqLM
        try:
            self.model = loader.from_pretrained(model_ref, dtype=dtype, trust_remote_code=True)
        except TypeError:
            self.model = loader.from_pretrained(model_ref, torch_dtype=dtype, trust_remote_code=True)

        if lora_adapter_dir is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(lora_adapter_dir))
            self.model = self.model.merge_and_unload()

        self.model = self.model.to(self.device)
        self.model.eval()

    def correct(self, text: str, mode: str = "casual", max_new_tokens: int = 128) -> Stage2Output:
        """Run Stage 2 generation with optional Prompt Lookup Decoding (greedy lossless speculative check)."""
        torch = self.torch
        t0 = time.perf_counter()

        src_text = text
        if self.arch == "seq2seq":
            # Prevent legacy SentencePiece Unigram (ViT5) from dropping typographic quotes/ellipses as <unk>
            src_text = src_text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "…": "..."}))

        prompt = (
            format_stage2_prompt(src_text, mode=mode, arch=self.arch)
            if self.use_control_token
            else normalize_nfc(src_text.strip())
        )
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(self.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if self.tokenizer.pad_token_id is not None:
            gen_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        pld_active = False
        if self.use_pld and self.pld_num_tokens > 0:
            gen_kwargs["prompt_lookup_num_tokens"] = self.pld_num_tokens
            pld_active = True

        with torch.no_grad():
            try:
                out_ids = self.model.generate(**enc, **gen_kwargs)
            except (TypeError, ValueError):
                # Graceful fallback if a specific backbone/transformers build rejects prompt_lookup_num_tokens
                gen_kwargs.pop("prompt_lookup_num_tokens", None)
                pld_active = False
                out_ids = self.model.generate(**enc, **gen_kwargs)

        if self.arch == "causal":
            new_ids = out_ids[0][enc["input_ids"].shape[1] :]
            decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            lines = [ln.strip() for ln in decoded.splitlines() if ln.strip()]
            pred = lines[0] if lines else ""
        else:
            pred = self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not is_plausible_stage2_rewrite(text, pred, mode=mode):
            return Stage2Output(text=text, latency_ms=round(latency_ms, 2), used_pld=pld_active, reverted_by_guard=True)
        return Stage2Output(text=pred, latency_ms=round(latency_ms, 2), used_pld=pld_active, reverted_by_guard=False)
