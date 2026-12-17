"""Kaggle Account #1 — Train Stage 1 Fast Path (Soft-Masked BERT / Dual-Head 1-Pass) + ONNX INT8 Export.

Supports direct ablation comparison across:
  - Architectures: `--arch soft_masked` (PP 2) vs `--arch dual_head` (PP 3)
  - Backbones:     `Qualcomm-AI-Research/BamiBERT`, `uitnlp/visobert`, `vinai/phobert-base-v2`
  - Anti-overfit:  `--dynamic-noise` (on-the-fly Telex/QWERTY corruption each epoch),
                   Val F0.5 checkpoint selection + `--patience` early stopping
  - Deployment:    `--export-onnx` (produces `model_int8.onnx` matching PyTorch 1-to-1!)

Usage (Kaggle T4 / P100 or local GPU):
    python scripts/train_stage1.py \
        --train-jsonl data/distilled/train_stage1.jsonl \
        --val-jsonl data/distilled/dev_stage1.jsonl \
        --backbone Qualcomm-AI-Research/BamiBERT \
        --arch soft_masked \
        --dynamic-noise \
        --export-onnx \
        --output-dir checkpoints/bamibert-softmasked
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics
from src.qwerty_noise import simulate_regional_error, simulate_telex_slip
from src.soft_masked_restorer import (
    KEEP_ID,
    SyllableVocab,
    build_stage1_model_class,
    encode_words_first_subword,
    export_stage1_to_onnx,
)
from src.teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from src.vietnamese_phonology import is_valid_vietnamese_syllable, normalize_nfc, strip_all_diacritics


def load_aligned_pairs(path: Path) -> List[Tuple[List[str], List[str]]]:
    pairs: List[Tuple[List[str], List[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        inp = normalize_nfc(str(rec["input"]).strip()).split()
        tgt = normalize_nfc(str(rec.get("target", rec.get("casual", ""))).strip()).split()
        if inp and len(inp) == len(tgt):
            pairs.append((inp, tgt))
    return pairs


def _keep_cap(orig: str, rep: str) -> str:
    return (rep[0].upper() + rep[1:]) if (orig and rep and orig[0].isupper()) else rep


def dynamic_corrupt_words(tgt_words: Sequence[str], rng: random.Random) -> List[str]:
    """Generate fresh 1-to-1 word-aligned Telex/insertion/diacritic/regional/coda noise on the fly each epoch."""
    mode = rng.choices(["unaccented", "telex_mixed", "regional", "clean"], weights=[0.28, 0.40, 0.18, 0.14], k=1)[0]
    if mode == "clean":
        return list(tgt_words)
    out: List[str] = []
    for w in tgt_words:
        low = w.lower()
        if low in PRESERVED_TEENCODE_TOKENS or low in PROTECTED_CODE_SWITCH_WORDS or not is_valid_vietnamese_syllable(low):
            out.append(w)
            continue
        if mode == "unaccented":
            mut = simulate_telex_slip(low, rng)[0] if rng.random() < 0.12 else strip_all_diacritics(low)
            out.append(_keep_cap(w, mut))
        elif mode == "telex_mixed":
            r = rng.random()
            if r < 0.30:
                out.append(_keep_cap(w, simulate_telex_slip(low, rng)[0]))
            elif r < 0.60:
                out.append(_keep_cap(w, strip_all_diacritics(low)))
            else:
                out.append(w)
        else:
            out.append(_keep_cap(w, simulate_regional_error(low, rng)[0]) if rng.random() < 0.35 else w)
    return out


def build_vocab(pairs: Sequence[Tuple[List[str], List[str]]], min_freq: int = 2) -> SyllableVocab:
    vocab = SyllableVocab()
    counts: Counter = Counter()
    for _inp, tgt in pairs:
        for w in tgt:
            low = w.lower()
            if low not in PRESERVED_TEENCODE_TOKENS and low not in PROTECTED_CODE_SWITCH_WORDS and is_valid_vietnamese_syllable(low):
                counts[low] += 1
    for syl, c in counts.items():
        if c >= min_freq:
            vocab.add(syl)
    return vocab


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train Stage 1 Fast Path (Soft-Masked / Dual-Head)")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default="Qualcomm-AI-Research/BamiBERT")
    parser.add_argument("--arch", choices=["soft_masked", "dual_head"], default="soft_masked")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage1-softmasked"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--max-subwords", type=int, default=160)
    parser.add_argument("--dynamic-noise", action="store_true")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 1] arch={args.arch} | backbone={args.backbone} | device={device}")

    train_pairs = load_aligned_pairs(args.train_jsonl)
    val_pairs = load_aligned_pairs(args.val_jsonl)
    vocab = build_vocab(train_pairs)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    mask_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 4
    print(f"[Data] Train={len(train_pairs):,} | Val={len(val_pairs):,} | SyllableVocab={len(vocab):,}")

    class Stage1Dataset(Dataset):
        def __init__(self, pairs: Sequence[Tuple[List[str], List[str]]], dyn: bool = False) -> None:
            self.pairs = pairs
            self.dyn = dyn
            self.epoch = 1

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int) -> Dict[str, object]:
            inp_w, tgt_w = self.pairs[idx]
            if self.dyn:
                # 50% keep real noisy input, 50% dynamically re-corrupt clean target for diversity
                rng = random.Random(args.seed + self.epoch * 1_000_003 + idx)
                if rng.random() < 0.50:
                    inp_w = dynamic_corrupt_words(tgt_w, rng)

            ids, widx = encode_words_first_subword(tokenizer, inp_w, max_subwords=args.max_subwords)
            nw = len(widx)
            syl_lbls: List[int] = []
            det_lbls: List[float] = []
            for wi, wt in zip(inp_w[:nw], tgt_w[:nw]):
                il, tl = wi.lower(), wt.lower()
                changed = 1.0 if il != tl else 0.0
                det_lbls.append(changed)
                if tl in PRESERVED_TEENCODE_TOKENS or tl in PROTECTED_CODE_SWITCH_WORDS:
                    syl_lbls.append(KEEP_ID)
                else:
                    sid = vocab.get_id(tl, default=-1)
                    syl_lbls.append(sid if sid > 0 else (KEEP_ID if changed == 0.0 else -100))

            return {
                "ids": ids,
                "widx": widx,
                "syl": syl_lbls,
                "det": det_lbls,
                "inp_w": list(inp_w[:nw]),
                "tgt_w": list(tgt_w[:nw]),
            }

    def collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        ml = max(len(x["ids"]) for x in batch)
        mw = max(len(x["widx"]) for x in batch)
        ids_p, mask_p, widx_p, syl_p, det_p = [], [], [], [], []
        for x in batch:
            n_id = len(x["ids"])
            ids_p.append(x["ids"] + [pad_id] * (ml - n_id))
            mask_p.append([1] * n_id + [0] * (ml - n_id))
            nw = len(x["widx"])
            widx_p.append(x["widx"] + [0] * (mw - nw))
            syl_p.append(x["syl"] + [-100] * (mw - nw))
            det_p.append(x["det"] + [-1.0] * (mw - nw))
        return {
            "input_ids": torch.tensor(ids_p, dtype=torch.long),
            "attention_mask": torch.tensor(mask_p, dtype=torch.long),
            "word_indices": torch.tensor(widx_p, dtype=torch.long),
            "syllable_labels": torch.tensor(syl_p, dtype=torch.long),
            "det_labels": torch.tensor(det_p, dtype=torch.float32),
            "inp_w": [x["inp_w"] for x in batch],
            "tgt_w": [x["tgt_w"] for x in batch],
        }

    train_ds = Stage1Dataset(train_pairs, dyn=args.dynamic_noise)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=(device == "cuda"))
    val_loader = DataLoader(Stage1Dataset(val_pairs, dyn=False), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    cls = build_stage1_model_class()
    model = cls(
        backbone_name=args.backbone,
        vocab_size=len(vocab),
        architecture=args.arch,
        mask_token_id=mask_id,
    ).to(device)
    model.enable_gradient_checkpointing()

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.encoder_lr, "weight_decay": 0.01}, {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01}]
    )
    total_steps = max(1, math.ceil(len(train_loader) / args.grad_accum)) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    best_f05 = -1.0
    no_improve = 0
    for ep in range(1, args.epochs + 1):
        train_ds.epoch = ep
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        run_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            widx = batch["word_indices"].to(device)
            syl = batch["syllable_labels"].to(device)
            det = batch["det_labels"].to(device)

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = model(ids, mask, widx, syl, det)["loss"] / args.grad_accum
                scaler.scale(loss).backward()
            else:
                loss = model(ids, mask, widx, syl, det)["loss"] / args.grad_accum
                loss.backward()
            run_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                if device == "cuda":
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Validation: compute real span-level F0.5 + Over-Correction Rate + Detector Accuracy
        model.eval()
        val_in, val_tg, val_pr = [], [], []
        det_ok = det_tot = 0
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["word_indices"].to(device),
                )
                pred_ids = out["syllable_logits"].argmax(dim=-1).cpu().tolist()
                det_p = (out["det_probs"] >= 0.5).cpu()
                det_l = batch["det_labels"]
                valid_d = det_l >= 0
                det_ok += int((det_p[valid_d] == (det_l[valid_d] >= 0.5)).sum().item())
                det_tot += int(valid_d.sum().item())

                for iw, tw, pids in zip(batch["inp_w"], batch["tgt_w"], pred_ids):
                    pw = [w if pids[k] == KEEP_ID else vocab.get_syllable(pids[k]) for k, w in enumerate(iw)]
                    val_in.append(" ".join(iw))
                    val_tg.append(" ".join(tw))
                    val_pr.append(" ".join(pw))

        vm = compute_metrics(val_in, val_tg, val_pr, [])
        det_acc = det_ok / max(det_tot, 1)
        print(
            f"[Epoch {ep}/{args.epochs} - {time.perf_counter()-t0:.1f}s] "
            f"TrainLoss={run_loss/max(len(train_loader),1):.4f} | "
            f"Val F0.5={vm.f05*100:.2f}% | ERR={vm.err*100:.2f}% | "
            f"Over-Corr={vm.over_correction_rate*100:.2f}% | DetAcc={det_acc*100:.2f}%"
        )

        if vm.f05 > best_f05:
            best_f05 = vm.f05
            no_improve = 0
            model.save_checkpoint(args.output_dir, tokenizer, vocab)
            print(f"  -> Saved best checkpoint (Val F0.5={best_f05*100:.2f}%) to {args.output_dir}")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"[Early Stopping] No Val F0.5 gain for {args.patience} epochs.")
                break

    if args.export_onnx and (args.output_dir / "stage1_weights.pt").exists():
        onnx_path = export_stage1_to_onnx(args.output_dir, quantize_int8=True)
        print(f"[ONNX INT8] Exported -> {onnx_path}")


if __name__ == "__main__":
    main()
