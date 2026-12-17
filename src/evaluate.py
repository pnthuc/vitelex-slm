"""Standard Evaluation Metrics for Vietnamese Text Normalization & GEC Research.

Computes publication-grade metrics aligned with ViLexNorm (EACL 2024), VSEC, and GEC benchmarks:
- Precision, Recall, F0.5 (Grammarly/GEC primary metric prioritizing precision!), F1
- Word Accuracy (Model vs Leave-As-Is baseline) & ERR (Error Reduction Rate)
- Exact Sentence Match Accuracy
- Over-Correction Rate (False Positive Rate on originally-correct tokens)
- Latency P50 & P95 (milliseconds/sentence)
- Per-category breakdown (telex_slip, ambiguous_teencode, unaccented, code_switching, hard_negative)
"""

from __future__ import annotations

import difflib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass
class EvalSummary:
    num_sentences: int
    precision: float
    recall: float
    f05: float
    f1: float
    lai_word_acc: float
    model_word_acc: float
    err: float
    exact_match: float
    over_correction_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    tp: int
    fp: int
    fn: int
    tn: int


def _tokenize_eval(text: str) -> List[str]:
    return [t for t in text.lower().strip().split() if t]


def _extract_edit_pairs(src: Sequence[str], tgt: Sequence[str]) -> Dict[Tuple[int, int], Tuple[str, ...]]:
    """Map span (i1, i2) in `src` to replacement tuple in `tgt` for non-equal spans."""
    matcher = difflib.SequenceMatcher(a=src, b=tgt, autojunk=False)
    edits: Dict[Tuple[int, int], Tuple[str, ...]] = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits[(i1, i2)] = tuple(tgt[j1:j2])
    return edits


def compute_metrics(
    inputs: Sequence[str],
    targets: Sequence[str],
    predictions: Sequence[str],
    latencies_ms: Sequence[float],
) -> EvalSummary:
    """Compute span-level P/R/F0.5/F1, word-level ERR, Over-Correction Rate, and Latency."""
    tp = fp = fn = tn = 0
    total_ref_tokens = 0
    lai_correct_tokens = 0
    model_correct_tokens = 0
    clean_tokens_total = 0
    over_corrected_tokens = 0
    exact_matches = 0

    for src_s, ref_s, pred_s in zip(inputs, targets, predictions):
        src = _tokenize_eval(src_s)
        ref = _tokenize_eval(ref_s)
        pred = _tokenize_eval(pred_s)

        if pred == ref:
            exact_matches += 1

        # Span-level Precision / Recall / F0.5 (handles 1-to-N expansions like 'ntn' -> 'như thế nào'!)
        gold_edits = _extract_edit_pairs(src, ref)
        pred_edits = _extract_edit_pairs(src, pred)

        for span, repl in pred_edits.items():
            if gold_edits.get(span) == repl:
                tp += 1
            else:
                fp += 1
        for span, repl in gold_edits.items():
            if pred_edits.get(span) != repl:
                fn += 1

        # Word-level accuracy & LAI accuracy via SequenceMatcher alignment
        m_lai = difflib.SequenceMatcher(a=src, b=ref, autojunk=False)
        m_mod = difflib.SequenceMatcher(a=pred, b=ref, autojunk=False)
        total_ref_tokens += max(len(ref), 1)
        lai_correct_tokens += sum(block.size for block in m_lai.get_matching_blocks())
        model_correct_tokens += sum(block.size for block in m_mod.get_matching_blocks())

        # Over-correction rate: among tokens in `src` that were ALREADY equal to `ref`,
        # how many did the model wrongly change?
        clean_src_indices = set()
        for tag, i1, i2, _j1, _j2 in m_lai.get_opcodes():
            if tag == "equal":
                clean_src_indices.update(range(i1, i2))
        clean_tokens_total += len(clean_src_indices)

        touched_src_indices = set()
        for i1, i2 in pred_edits.keys():
            touched_src_indices.update(range(i1, max(i2, i1 + 1)))

        wrongly_touched = clean_src_indices.intersection(touched_src_indices)
        over_corrected_tokens += len(wrongly_touched)
        tn += len(clean_src_indices) - len(wrongly_touched)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f05 = (1.25 * precision * recall) / (0.25 * precision + recall) if (precision + recall) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    lai_acc = lai_correct_tokens / max(total_ref_tokens, 1)
    model_acc = model_correct_tokens / max(total_ref_tokens, 1)
    err = (model_acc - lai_acc) / (1.0 - lai_acc) if lai_acc < 1.0 else 0.0
    over_corr = over_corrected_tokens / max(clean_tokens_total, 1)
    exact_match = exact_matches / max(len(inputs), 1)

    sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
    p50 = statistics.median(sorted_lat)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    p95 = sorted_lat[p95_idx]

    return EvalSummary(
        num_sentences=len(inputs),
        precision=precision,
        recall=recall,
        f05=f05,
        f1=f1,
        lai_word_acc=lai_acc,
        model_word_acc=model_acc,
        err=err,
        exact_match=exact_match,
        over_correction_rate=over_corr,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def evaluate_jsonl(
    dataset_path: Path,
    predict_fn: Callable[[str, str], Tuple[str, float]],
    mode: str = "formal",
) -> Tuple[EvalSummary, Dict[str, EvalSummary], List[Dict[str, object]]]:
    """Evaluate a predictor on a JSONL dataset with overall & per-category breakdown."""
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    target_key = "target_casual" if mode == "casual" else "target_formal"
    inputs: List[str] = []
    targets: List[str] = []
    preds: List[str] = []
    lats: List[float] = []
    by_cat: Dict[str, Tuple[List[str], List[str], List[str], List[float]]] = {}
    details: List[Dict[str, object]] = []

    for row in rows:
        inp = row["input"]
        tgt = row.get(target_key, row["target_formal"])
        cat = row.get("category", "general")
        pred, lat_ms = predict_fn(inp, mode)

        inputs.append(inp)
        targets.append(tgt)
        preds.append(pred)
        lats.append(lat_ms)

        if cat not in by_cat:
            by_cat[cat] = ([], [], [], [])
        by_cat[cat][0].append(inp)
        by_cat[cat][1].append(tgt)
        by_cat[cat][2].append(pred)
        by_cat[cat][3].append(lat_ms)

        details.append(
            {
                "id": row.get("id", ""),
                "category": cat,
                "input": inp,
                "target": tgt,
                "prediction": pred,
                "exact": _tokenize_eval(pred) == _tokenize_eval(tgt),
                "latency_ms": round(lat_ms, 2),
            }
        )

    overall = compute_metrics(inputs, targets, preds, lats)
    cat_summaries = {
        cat: compute_metrics(c_in, c_tg, c_pr, c_lt)
        for cat, (c_in, c_tg, c_pr, c_lt) in by_cat.items()
    }
    return overall, cat_summaries, details
