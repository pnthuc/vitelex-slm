"""Publication-Grade Main Results & Ablation Study Benchmark Runner.

Evaluates cleanly on any held-out JSONL (`ViLexNorm test`, `VSEC`, or human-annotated Telex test)
with ZERO hardcoded eval bigrams. Prints a paper-ready Markdown table covering:
  - Leave-As-Is baseline
  - Stage 1 Fast Path (PyTorch / ONNX INT8) + ablations:
      * w/o Reverse-Telex
      * w/o QWERTY 2D Weights
      * w/o Confidence Gate
  - Stage 2 Slow Path (with & without Prompt Lookup Decoding)
  - Full Two-Stage Cascade (Fast Path + Slow Path routed by `tau`)
  - Optional external baseline: `nrl-ai/vn-spell-correction-small`

Usage:
    python scripts/benchmark_cascade.py \
        --data data/vilexnorm_test.jsonl --mode formal \
        --stage1-ckpt checkpoints/bamibert-softmasked \
        --stage2-model vinai/bartpho-syllable \
        --stage2-lora checkpoints/stage2-bartpho-lora \
        --tau 0.72
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_generator import VietnameseCandidateGenerator
from src.cascade import CorpusBigramScorer, ViTelexCascade
from src.evaluate import EvalSummary, compute_metrics
from src.soft_masked_restorer import ConstrainedStage1Scorer
from src.stage2_slm import Stage2SLM


def load_eval_rows(path: Path, mode: str) -> List[Tuple[str, str]]:
    target_key = "target_casual" if mode == "casual" else "target_formal"
    pairs: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        inp = str(row.get("input", row.get("original", ""))).strip()
        tgt = str(row.get(target_key, row.get("target", row.get("normalized", "")))).strip()
        if inp and tgt:
            pairs.append((inp, tgt))
    return pairs


def run_eval(
    pairs: List[Tuple[str, str]],
    fn: Callable[[str], Tuple[str, float, bool]],
) -> Tuple[EvalSummary, float]:
    ins, tgs, prs, lats = [], [], [], []
    slow_cnt = 0
    for inp, tgt in pairs:
        pred, lat_ms, used_slow = fn(inp)
        ins.append(inp)
        tgs.append(tgt)
        prs.append(pred)
        lats.append(lat_ms)
        slow_cnt += int(used_slow)
    return compute_metrics(ins, tgs, prs, lats), (slow_cnt / max(len(pairs), 1))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run ViTelex-SLM Main Results & Ablation Study")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=["casual", "formal"], default="formal")
    parser.add_argument("--train-corpus-for-stat", type=Path, default=None, help="Optional clean train JSONL/TXT for non-neural baseline.")
    parser.add_argument("--stage1-ckpt", type=Path, default=None, help="Stage 1 checkpoint dir (PyTorch or ONNX INT8).")
    parser.add_argument("--stage1-backend", choices=["auto", "onnx", "torch"], default="auto")
    parser.add_argument("--stage2-model", type=str, default=None)
    parser.add_argument("--stage2-arch", choices=["seq2seq", "causal"], default="seq2seq")
    parser.add_argument("--stage2-lora", type=Path, default=None)
    parser.add_argument("--tau", type=float, default=0.72)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on evaluated sentences (0 = all).")
    parser.add_argument("--skip-stage1-ablations", action="store_true", help="Skip Stage 1 ablations (useful when benchmarking Stage 2 standalone).")
    parser.add_argument("--no-pld-ablation", action="store_true", help="Only evaluate Stage 2 with PLD enabled (faster on huge test sets).")
    parser.add_argument("--include-nom", action="store_true", help="Benchmark nrl-ai/vn-spell-correction-small.")
    parser.add_argument("--include-bmd", action="store_true", help="Benchmark bmd1905/vietnamese-correction-v2.")
    args = parser.parse_args()

    pairs = load_eval_rows(args.data, args.mode)
    if args.max_samples > 0:
        pairs = pairs[: args.max_samples]
    systems: List[Tuple[str, Callable[[str], Tuple[str, float, bool]]]] = [
        ("Leave-As-Is", lambda s: (s, 0.0, False)),
    ]

    if args.stage1_ckpt is not None:
        s1_scorer = ConstrainedStage1Scorer(args.stage1_ckpt, backend=args.stage1_backend)
        label_s1 = f"Stage1 ({args.stage1_ckpt.name}, {s1_scorer._mode})"
    else:
        corpus_lines: List[str] = []
        if args.train_corpus_for_stat and args.train_corpus_for_stat.exists():
            for raw in args.train_corpus_for_stat.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    if args.train_corpus_for_stat.suffix == ".jsonl":
                        rec = json.loads(raw)
                        corpus_lines.append(str(rec.get("target", rec.get("formal", ""))))
                    else:
                        corpus_lines.append(raw.strip())
        s1_scorer = CorpusBigramScorer.from_corpus(corpus_lines) if corpus_lines else CorpusBigramScorer()
        label_s1 = f"Stage1-Stat (corpus_bigrams={len(s1_scorer.bigrams)})"

    def _wrap_cascade(cas: ViTelexCascade):
        def _f(text: str) -> Tuple[str, float, bool]:
            res = cas.normalize(text, mode=args.mode)
            return res.normalized, res.latency_ms, res.used_slow_path
        return _f

    if not args.skip_stage1_ablations:
        systems.extend(
            [
                (
                    f"{label_s1} w/o Reverse-Telex",
                    _wrap_cascade(ViTelexCascade(VietnameseCandidateGenerator(enable_reverse_telex=False), stage1_scorer=s1_scorer)),
                ),
                (
                    f"{label_s1} w/o QWERTY Weights",
                    _wrap_cascade(ViTelexCascade(VietnameseCandidateGenerator(enable_qwerty_weights=False), stage1_scorer=s1_scorer)),
                ),
                (
                    f"{label_s1} w/o Confidence Gate",
                    _wrap_cascade(ViTelexCascade(stage1_scorer=s1_scorer, enable_confidence_gate=False)),
                ),
                (label_s1, _wrap_cascade(ViTelexCascade(stage1_scorer=s1_scorer))),
            ]
        )

    if args.stage2_model:
        s2_tag = Path(args.stage2_model).name
        if not args.no_pld_ablation:
            s2_no_pld = Stage2SLM(args.stage2_model, arch=args.stage2_arch, lora_adapter_dir=args.stage2_lora, use_pld=False)
            systems.append((f"Stage2 {s2_tag} (No PLD)", lambda t, m=s2_no_pld: (lambda r: (r.text, r.latency_ms, True))(m.correct(t, args.mode))))
        s2_pld = Stage2SLM(args.stage2_model, arch=args.stage2_arch, lora_adapter_dir=args.stage2_lora, use_pld=True)
        systems.append((f"Stage2 {s2_tag} (+ PLD)", lambda t, m=s2_pld: (lambda r: (r.text, r.latency_ms, True))(m.correct(t, args.mode))))
        if args.stage1_ckpt is not None:
            systems.append(
                (
                    f"Full Cascade (tau={args.tau})",
                    _wrap_cascade(ViTelexCascade(stage1_scorer=s1_scorer, stage2_slm=s2_pld, cascade_tau=args.tau)),
                )
            )

    if args.include_nom:
        nom = Stage2SLM("nrl-ai/vn-spell-correction-small", arch="seq2seq", use_pld=False, use_control_token=False)
        systems.append(("Baseline: nrl-ai Nom-small", lambda t, m=nom: (lambda r: (r.text, r.latency_ms, True))(m.correct(t, args.mode))))

    if args.include_bmd:
        bmd = Stage2SLM("bmd1905/vietnamese-correction-v2", arch="seq2seq", use_pld=False, use_control_token=False)
        systems.append(("Baseline: bmd1905 vi-corr-v2", lambda t, m=bmd: (lambda r: (r.text, r.latency_ms, True))(m.correct(t, args.mode))))

    print(f"\n### Benchmark on `{args.data.name}` (N={len(pairs)}, mode=`{args.mode}`)\n", flush=True)
    print("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |", flush=True)
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    for name, fn in systems:
        s, slow_rate = run_eval(pairs, fn)
        print(
            f"| {name} | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
            f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | {s.exact_match*100:.2f}% | "
            f"{s.over_correction_rate*100:.2f}% | {slow_rate*100:.1f}% | "
            f"{s.latency_p50_ms:.1f} / {s.latency_p95_ms:.1f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
