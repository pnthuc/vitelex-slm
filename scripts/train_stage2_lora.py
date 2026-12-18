"""Kaggle Account #2 — Train Stage 2 Slow Path (LoRA + Control Tokens `<casual>`/`<formal>`) & PLD Benchmark.

Fine-tunes either:
  - `--arch seq2seq`: `vinai/bartpho-syllable` (recommended fast Seq2Seq) or `VietAI/vit5-base`
  - `--arch causal`:  `Qwen/Qwen3-0.6B` or `sail/Sailor2-1B-Chat` (Assistant-only loss masking)

After training, automatically measures real Prompt Lookup Decoding (PP 4) speedup
(`PLD=True` vs `PLD=False`) on the validation set!

Usage:
    python scripts/train_stage2_lora.py \
        --arch seq2seq --model-id vinai/bartpho-syllable \
        --train-jsonl data/distilled/train_stage2.jsonl \
        --val-jsonl data/distilled/dev_stage2.jsonl \
        --output-dir checkpoints/stage2-bartpho-lora
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics
from src.stage2_slm import Stage2SLM, format_stage2_prompt


def load_stage2_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        inp = str(rec.get("input", "")).strip()
        tgt = str(rec.get("target", "")).strip()
        mode = str(rec.get("mode", "casual")).strip().lower()
        if inp and tgt:
            rows.append({"input": inp, "target": tgt, "mode": "formal" if mode == "formal" else "casual"})
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train Stage 2 Slow Path LoRA with Control Tokens & PLD Eval")
    parser.add_argument("--arch", choices=["seq2seq", "causal"], default="seq2seq")
    parser.add_argument("--model-id", type=str, default="vinai/bartpho-syllable")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage2-lora"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--t5-full-lora", action="store_true", help="Include T5 FFN layers (wi, wo) in LoRA target_modules.")
    parser.add_argument("--group-by-length", action="store_true", help="Group similar-length samples to cut padding overhead.")
    parser.add_argument("--fp16-base", action="store_true", help="Load frozen causal base weights in FP16 with FP32 LoRA params (saves ~6GB VRAM for 1.7B+ on T4).")
    parser.add_argument("--init-lora-dir", type=Path, default=None, help="Initialize trainable LoRA adapter from a previous epoch checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pld-eval-limit", type=int, default=80)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        Trainer,
        TrainingArguments,
    )

    train_rows = load_stage2_rows(args.train_jsonl)
    val_rows = load_stage2_rows(args.val_jsonl)
    print(f"[Stage 2 LoRA] arch={args.arch} | model={args.model_id} | Train={len(train_rows):,} | Val={len(val_rows):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # Keep FP32 master weights on non-BF16 GPUs (T4/P100); T5 also stays FP32 (FP16 overflows T5 activations)
    is_t5 = "t5" in args.model_id.lower()
    use_fp16 = torch.cuda.is_available() and (not use_bf16) and (not is_t5)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    trainer_tmp = args.output_dir / "_trainer_tmp"

    if args.arch == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id, torch_dtype=dtype, trust_remote_code=True)
        if is_t5:
            t_mods = ["q", "v", "k", "o", "wi", "wo"] if args.t5_full_lora else ["q", "v", "k", "o"]
        else:
            t_mods = ["q_proj", "v_proj", "k_proj", "out_proj"]
        if args.init_lora_dir is not None:
            model = PeftModel.from_pretrained(model, str(args.init_lora_dir), is_trainable=True)
            print(f"[Resume LoRA] Initialized trainable adapter from {args.init_lora_dir}", flush=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, target_modules=t_mods),
            )
        model.print_trainable_parameters()

        def _prep_s2s(batch):
            prompts = [format_stage2_prompt(s, mode=m, arch="seq2seq") for s, m in zip(batch["input"], batch["mode"])]
            mi = tokenizer(prompts, max_length=160, truncation=True)
            mi["labels"] = tokenizer(text_target=batch["target"], max_length=160, truncation=True)["input_ids"]
            return mi

        tr_ds = Dataset.from_list(train_rows).map(_prep_s2s, batched=True, remove_columns=["input", "target", "mode"])
        va_ds = Dataset.from_list(val_rows).map(_prep_s2s, batched=True, remove_columns=["input", "target", "mode"])
        trainer = Seq2SeqTrainer(
            model=model,
            args=Seq2SeqTrainingArguments(
                output_dir=str(trainer_tmp),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                lr_scheduler_type="cosine",
                warmup_ratio=0.05,
                weight_decay=0.01,
                group_by_length=args.group_by_length,
                dataloader_num_workers=2,
                bf16=use_bf16,
                fp16=use_fp16,
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=1,
                load_best_model_at_end=True,
                logging_steps=50,
                seed=args.seed,
                report_to="none",
            ),
            train_dataset=tr_ds,
            eval_dataset=va_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        )
        trainer.train()
    else:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_dtype = torch.float16 if (use_fp16 and args.fp16_base) else dtype
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=base_dtype, trust_remote_code=True)
        model.config.use_cache = False
        if args.init_lora_dir is not None:
            model = PeftModel.from_pretrained(model, str(args.init_lora_dir), is_trainable=True)
            print(f"[Resume LoRA] Initialized trainable adapter from {args.init_lora_dir}", flush=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=args.lora_r,
                    lora_alpha=args.lora_r * 2,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                ),
            )
        if use_fp16 and args.fp16_base:
            # Keep trainable LoRA weights in FP32 so PyTorch AMP GradScaler unscales cleanly on T4
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        model.print_trainable_parameters()

        def _prep_causal(row: Dict[str, str]):
            p_txt = format_stage2_prompt(row["input"], mode=row["mode"], arch="causal")
            p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
            t_ids = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = (p_ids + t_ids)[:256]
            plen = min(len(p_ids), len(ids))
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * plen + ids[plen:]}

        tr_ds = Dataset.from_list(train_rows).map(_prep_causal, remove_columns=["input", "target", "mode"])
        va_ds = Dataset.from_list(val_rows).map(_prep_causal, remove_columns=["input", "target", "mode"])
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(trainer_tmp),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                lr_scheduler_type="cosine",
                warmup_ratio=0.05,
                weight_decay=0.01,
                group_by_length=args.group_by_length,
                dataloader_num_workers=2,
                bf16=use_bf16,
                fp16=use_fp16,
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=1,
                load_best_model_at_end=True,
                logging_steps=50,
                seed=args.seed,
                report_to="none",
            ),
            train_dataset=tr_ds,
            eval_dataset=va_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        )
        trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    shutil.rmtree(trainer_tmp, ignore_errors=True)
    print(f"[Saved] Stage 2 LoRA adapter -> {args.output_dir}", flush=True)

    # Benchmark Prompt Lookup Decoding (PLD=False vs PLD=True) on validation slice
    eval_slice = val_rows[: args.pld_eval_limit]
    if eval_slice:
        print(f"\n### Prompt Lookup Decoding Speedup Check (N={len(eval_slice)})\n")
        for use_pld in (False, True):
            slm = Stage2SLM(args.model_id, arch=args.arch, lora_adapter_dir=args.output_dir, use_pld=use_pld)
            ins, tgs, prs, lats = [], [], [], []
            pld_hits = 0
            for r in eval_slice:
                res = slm.correct(r["input"], mode=r["mode"])
                ins.append(r["input"])
                tgs.append(r["target"])
                prs.append(res.text)
                lats.append(res.latency_ms)
                pld_hits += int(res.used_pld)
            s = compute_metrics(ins, tgs, prs, lats)
            print(
                f"  PLD={str(use_pld):<5} (active={pld_hits}/{len(eval_slice)}) | "
                f"F0.5={s.f05*100:.2f}% | ERR={s.err*100:.2f}% | "
                f"Latency P50={s.latency_p50_ms:.1f}ms | P95={s.latency_p95_ms:.1f}ms"
            )


if __name__ == "__main__":
    main()
