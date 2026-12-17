"""Step 2: Evaluate Qwen-27B (FIT-AI) or ChatGPT as Zero-Shot LLM Baseline on Standard Benchmarks.

Produces publication-ready metrics (P, R, F0.5, ERR, Exact Match, Over-Correction, Latency P50/P95)
with incremental prediction caching so runs resume cleanly across daily budget windows.

Usage:
    python scripts/eval_llm_baseline.py --data data/vilexnorm_test.jsonl --provider fit_ai --mode formal
    python scripts/eval_llm_baseline.py --data data/vilexnorm_test.jsonl --provider openai --mode formal
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics
from src.teacher_client import (
    AllKeysExhaustedError,
    EVAL_SYSTEM_PROMPT_CASUAL,
    EVAL_SYSTEM_PROMPT_FORMAL,
    MultiKeyLLMClient,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Benchmark Qwen-27B or ChatGPT LLM Baseline")
    parser.add_argument("--data", type=Path, required=True, help="Held-out test JSONL (input + target/target_formal/target_casual).")
    parser.add_argument("--provider", choices=["fit_ai", "openai"], default="fit_ai")
    parser.add_argument("--mode", choices=["formal", "casual"], default="formal")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of test sentences (0 = all).")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads across configured keys.")
    parser.add_argument("--cache-out", type=Path, default=Path("outputs/llm_baseline_preds.jsonl"))
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    args.cache_out.parent.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Dict[str, object]] = {}
    if args.cache_out.exists():
        for line in args.cache_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[str(rec["id"])] = rec

    client = MultiKeyLLMClient.from_env(provider=args.provider)
    sys_prompt = EVAL_SYSTEM_PROMPT_CASUAL if args.mode == "casual" else EVAL_SYSTEM_PROMPT_FORMAL
    target_key = "target_casual" if args.mode == "casual" else "target_formal"

    pending: List[Tuple[str, str, str]] = []
    for idx, row in enumerate(rows):
        rid = str(row.get("id", f"row_{idx}"))
        if rid not in cached:
            inp = str(row.get("input", row.get("original", "")))
            tgt = str(row.get(target_key, row.get("target", row.get("normalized", ""))))
            pending.append((rid, inp, tgt))

    if pending:
        max_workers = min(args.workers, sum(s.max_concurrent for s in client.slots))
        print(f"[Eval] Đang chạy {len(pending):,}/{len(rows):,} câu qua {client.model} ({len(client.slots)} key, {max_workers} luồng)...")

        def _eval_one(item: Tuple[str, str, str]) -> Dict[str, object]:
            rid, inp, tgt = item
            pred, lat, _ = client.chat_completion(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": inp}],
                temperature=None if args.provider == "openai" else 0.0,
                max_tokens=320,
            )
            pred_clean = pred.splitlines()[0].strip() if pred else inp
            return {"id": rid, "input": inp, "target": tgt, "prediction": pred_clean, "latency_ms": round(lat, 2)}

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex, args.cache_out.open("a", encoding="utf-8") as cf:
            futs = [ex.submit(_eval_one, item) for item in pending]
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except AllKeysExhaustedError as e:
                    print(f"[Dừng sớm do hết quota] {e}")
                    for pf in futs:
                        pf.cancel()
                    break
                except Exception as err:
                    print(f"  [Lỗi câu, bỏ qua] {err}")
                    continue
                cached[str(rec["id"])] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(pending):
                    print(f"  [Tiến độ Eval] {done_cnt:,}/{len(pending):,} | {client.stats()}")

    inputs: List[str] = []
    targets: List[str] = []
    preds: List[str] = []
    lats: List[float] = []
    for idx, row in enumerate(rows):
        rid = str(row.get("id", f"row_{idx}"))
        if rid in cached:
            rec = cached[rid]
            inputs.append(str(rec["input"]))
            targets.append(str(rec["target"]))
            preds.append(str(rec["prediction"]))
            lats.append(float(rec["latency_ms"]))

    s = compute_metrics(inputs, targets, preds, lats)
    print(f"\n### LLM Baseline `{client.model}` ({args.provider}) on `{args.data.name}` (N={s.num_sentences}, mode=`{args.mode}`)\n")
    print("| Mô hình | Precision | Recall | **F0.5** | **ERR** | Exact Match | Over-Corr ↓ | Latency P50/P95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| {client.model} (Zero-Shot) | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
        f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | {s.exact_match*100:.2f}% | "
        f"{s.over_correction_rate*100:.2f}% | {s.latency_p50_ms:.0f} / {s.latency_p95_ms:.0f} |"
    )


if __name__ == "__main__":
    main()
