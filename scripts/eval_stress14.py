"""Evaluate a Stage 2 SLM across all 14 Vietnamese error categories (`stress14_test.jsonl`)
and verify Control Token (`<casual>` vs `<formal>`) teencode preservation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics
from src.stage2_slm import Stage2SLM
from src.teencode_lexicon import PRESERVED_TEENCODE_TOKENS


def _read_jsonl(path: Path) -> List[Dict[str, str]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Evaluate Stage 2 SLM on 14-Error Stress Test & Control Tokens")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--arch", choices=["causal", "seq2seq"], required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--stress-jsonl", type=Path, default=Path("data/benchmarks/stress14_test.jsonl"))
    parser.add_argument("--dev-stage2", type=Path, default=Path("data/final/dev_stage2.jsonl"))
    parser.add_argument("--control-limit", type=int, default=400)
    parser.add_argument("--use-pld", action="store_true")
    args = parser.parse_args()

    slm = Stage2SLM(
        model_id_or_dir=args.model_id,
        arch=args.arch,
        lora_adapter_dir=args.lora_dir,
        use_pld=args.use_pld,
        pld_num_tokens=5,
        use_control_token=True,
    )

    if args.stress_jsonl.exists():
        rows = _read_jsonl(args.stress_jsonl)
        by_cat: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in rows:
            by_cat[r["error_type"]].append(r)

        print(f"\n### 14-Error-Type Stress Test (`{args.model_id}` + `{args.lora_dir.name}`, N={len(rows)})\n")
        print("| Error Category | N | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Lat P50 (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        all_in, all_tg, all_pr, all_lat = [], [], [], []
        for cat in sorted(by_cat):
            grp = by_cat[cat]
            ins, tgs, prs, lats = [], [], [], []
            for r in grp:
                out = slm.correct(r["input"], mode=r.get("mode", "formal"))
                ins.append(r["input"])
                tgs.append(r["target"])
                prs.append(out.text)
                lats.append(out.latency_ms)
            s = compute_metrics(ins, tgs, prs, lats)
            print(
                f"| `{cat}` | {len(grp)} | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
                f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | {s.exact_match*100:.2f}% | "
                f"{s.over_correction_rate*100:.2f}% | {s.latency_p50_ms:.1f} |"
            )
            all_in.extend(ins)
            all_tg.extend(tgs)
            all_pr.extend(prs)
            all_lat.extend(lats)

        ov = compute_metrics(all_in, all_tg, all_pr, all_lat)
        print(
            f"| **ALL 14 CATEGORIES** | **{len(all_in)}** | {ov.precision*100:.2f}% | {ov.recall*100:.2f}% | "
            f"**{ov.f05*100:.2f}%** | **{ov.err*100:.2f}%** | {ov.exact_match*100:.2f}% | "
            f"{ov.over_correction_rate*100:.2f}% | {ov.latency_p50_ms:.1f} |"
        )

    if args.dev_stage2.exists():
        dev_rows = _read_jsonl(args.dev_stage2)
        social_c = [r for r in dev_rows if r.get("mode") == "casual" and r.get("domain") in ("social_distill", "bilingual")][: args.control_limit]
        social_f = [r for r in dev_rows if r.get("mode") == "formal" and r.get("domain") in ("social_distill", "bilingual", "vilexnorm")][: args.control_limit]
        print(f"\n### Control Token (`<casual>` vs `<formal>`) Check (`{args.lora_dir.name}`)\n")
        print("| Mode | N | P | R | **F0.5** | **ERR** | Exact | Teencode Preserved % |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, sub, mode in (("`<casual>`", social_c, "casual"), ("`<formal>`", social_f, "formal")):
            ins, tgs, prs, lats = [], [], [], []
            tc_total = tc_kept = 0
            for r in sub:
                out = slm.correct(r["input"], mode=mode)
                ins.append(r["input"])
                tgs.append(r["target"])
                prs.append(out.text)
                lats.append(out.latency_ms)
                in_tc = [w.lower() for w in r["input"].split() if w.lower() in PRESERVED_TEENCODE_TOKENS]
                pr_set = {w.lower() for w in out.text.split()}
                for tok in in_tc:
                    tc_total += 1
                    if tok in pr_set:
                        tc_kept += 1
            s = compute_metrics(ins, tgs, prs, lats)
            pct = (tc_kept / tc_total * 100.0) if tc_total else 0.0
            print(
                f"| {label} | {len(sub)} | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
                f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | {s.exact_match*100:.2f}% | "
                f"**{pct:.1f}%** ({tc_kept}/{tc_total}) |"
            )


if __name__ == "__main__":
    main()
