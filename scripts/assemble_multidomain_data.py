"""Assemble Balanced 4-Domain Training Splits (0% Leakage) for Stage 1 & Stage 2 on Kaggle.

Combines all 4 domains cleanly:
  - Domain 1A: ViLexNorm train (8,372 human-annotated `original -> normalized` gold formal pairs!)
  - Domain 1B: Distilled clean social comments (`data/distilled/teacher_raw.jsonl`)
  - Domain 2:  UIT-VSFC education feedback (`data/raw/uit_vsfc_clean.txt`, zero API cost)
  - Domain 3:  FineWeb-2 Vietnamese web/news (`data/raw/fineweb2_clean.txt`, zero API cost, boosts VSEC!)
  - Domain 4:  Bilingual VI-EN code-switching chat (`data/distilled/bilingual_chat.jsonl`)

Strictly filters every sentence against `ViLexNorm dev/test` and `VSEC` before writing:
  - `data/final/train_stage1.jsonl` & `data/final/dev_stage1.jsonl`  (1-to-1 aligned for Soft-Masked/Dual-Head)
  - `data/final/train_stage2.jsonl` & `data/final/dev_stage2.jsonl`  (dual-mode `<casual>` + `<formal>` for LoRA)
  - `data/final/clean_train_corpus.txt`                              (for data-driven CorpusBigramScorer baseline)

Usage:
    python scripts/assemble_multidomain_data.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_teacher_dataset import (
    corrupt_for_telex_training,
    filter_eval_leakage,
    load_excluded_eval_sentences,
)
from src.vietnamese_phonology import normalize_nfc


def _read_txt(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [normalize_nfc(l.strip()) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _read_jsonl(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Assemble balanced 4-domain leak-free training splits")
    parser.add_argument("--out-dir", type=Path, default=Path("data/final"))
    parser.add_argument("--dev-ratio", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    excluded = load_excluded_eval_sentences(
        [
            Path("data/benchmarks/vilexnorm_dev.jsonl"),
            Path("data/benchmarks/vilexnorm_test.jsonl"),
            Path("data/benchmarks/vsec_test.jsonl"),
        ]
    )
    rng = random.Random(args.seed)

    # Unified record schema: {"id", "domain", "raw", "casual", "formal"}
    unified: List[Dict[str, str]] = []
    seen_key = set()

    def _add(domain: str, raw: str, casual: str, formal: str) -> None:
        k = normalize_nfc(formal.lower())
        if not raw or not formal or k in seen_key:
            return
        seen_key.add(k)
        sid = hashlib.md5(f"{domain}||{raw.lower()}||{k}".encode("utf-8")).hexdigest()[:12]
        unified.append({"id": f"{domain}_{sid}", "domain": domain, "raw": raw, "casual": casual, "formal": formal})

    # 1A. Official ViLexNorm train (100% human gold formal!)
    vln_train = Path("data/raw/vilexnorm_train.csv")
    if vln_train.exists():
        with vln_train.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                orig = normalize_nfc(str(row.get("original", "")).strip())
                norm = normalize_nfc(str(row.get("normalized", "")).strip())
                if len(orig.split()) >= 3 and norm:
                    # ViLexNorm gold is formal-only; leave `casual` empty so Stage 2 <casual> never learns to expand teencode
                    _add("vilexnorm", orig, "", norm)

    # 1B. Qwen-27B Distilled social comments (casual + formal)
    for r in _read_jsonl(Path("data/distilled/teacher_raw.jsonl")):
        _add("social_distill", r["raw"], r["casual"], r["formal"])

    # 2. UIT-VSFC clean education feedback
    for s in _read_txt(Path("data/raw/uit_vsfc_clean.txt")):
        _add("uit_vsfc", s, s, s)

    # 3. FineWeb-2 clean multi-domain Vietnamese web/news (crucial for VSEC!)
    for s in _read_txt(Path("data/raw/fineweb2_clean.txt")):
        s = re.sub(r"^(?:[o•\-\*]\s+)+", "", s).strip()
        if len(s.split()) >= 5:
            _add("fineweb2", s, s, s)

    # 4. Bilingual VI-EN code-switching chat
    for r in _read_jsonl(Path("data/distilled/bilingual_chat.jsonl")):
        _add("bilingual", r["raw"], r["casual"], r["formal"])

    # Final global anti-leakage sweep across ALL 4 domains combined
    all_formals = [u["formal"] for u in unified]
    kept_formals_set = set(filter_eval_leakage(all_formals, excluded)[0])
    filtered = [u for u in unified if u["formal"] in kept_formals_set]
    dropped = len(unified) - len(filtered)

    rng.shuffle(filtered)
    n_dev = max(200, int(len(filtered) * args.dev_ratio))
    dev_recs = filtered[:n_dev]
    train_recs = filtered[n_dev:]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def _write_splits(recs: Sequence[Dict[str, str]], s1_path: Path, s2_path: Path) -> Tuple[int, int]:
        n1 = n2 = 0
        with s1_path.open("w", encoding="utf-8") as f1, s2_path.open("w", encoding="utf-8") as f2:
            for r in recs:
                dom = r["domain"]
                # --- Stage 1 (1-to-1 aligned) ---
                base_tgt = r["casual"] or r["formal"]
                if r["casual"] and len(r["raw"].split()) == len(r["casual"].split()) and r["raw"] != r["casual"]:
                    f1.write(json.dumps({"id": f"{r['id']}_real", "domain": dom, "input": r["raw"], "target": r["casual"]}, ensure_ascii=False) + "\n")
                    n1 += 1
                noisy, cmode = corrupt_for_telex_training(base_tgt, rng)
                if len(noisy.split()) == len(base_tgt.split()):
                    f1.write(json.dumps({"id": f"{r['id']}_{cmode}", "domain": dom, "input": noisy, "target": base_tgt}, ensure_ascii=False) + "\n")
                    n1 += 1

                # --- Stage 2 (dual-mode <casual> + <formal>) ---
                if r["casual"]:
                    f2.write(json.dumps({"id": f"{r['id']}_c", "domain": dom, "mode": "casual", "input": r["raw"] if r["raw"] != r["casual"] else noisy, "target": r["casual"]}, ensure_ascii=False) + "\n")
                    n2 += 1
                f2.write(json.dumps({"id": f"{r['id']}_f", "domain": dom, "mode": "formal", "input": r["raw"] if r["raw"] != r["formal"] else noisy, "target": r["formal"]}, ensure_ascii=False) + "\n")
                n2 += 1
                # Also add Telex-corrupted formal pair for social/vilexnorm/bilingual so Stage 2 handles combined Telex + teencode
                if dom in ("vilexnorm", "social_distill", "bilingual"):
                    src_for_telex = r["raw"] if dom == "vilexnorm" else (r["casual"] or r["formal"])
                    noisy_f, _ = corrupt_for_telex_training(src_for_telex, rng)
                    f2.write(json.dumps({"id": f"{r['id']}_tf", "domain": dom, "mode": "formal", "input": noisy_f, "target": r["formal"]}, ensure_ascii=False) + "\n")
                    n2 += 1
        return n1, n2

    tr1, tr2 = _write_splits(train_recs, args.out_dir / "train_stage1.jsonl", args.out_dir / "train_stage2.jsonl")
    dv1, dv2 = _write_splits(dev_recs, args.out_dir / "dev_stage1.jsonl", args.out_dir / "dev_stage2.jsonl")
    (args.out_dir / "clean_train_corpus.txt").write_text("\n".join(r["formal"] for r in train_recs) + "\n", encoding="utf-8")

    by_dom: Dict[str, int] = {}
    for r in filtered:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1

    print("=== Đã tổng hợp xong bộ dữ liệu 4 miền (0% leakage) ===")
    print(f"  Tổng câu sạch : {len(filtered):,} (đã loại thêm {dropped:,} câu trùng eval)")
    print(f"  Phân bổ miền  : {by_dom}")
    print(f"  Stage 1 Train : {tr1:,} | Dev: {dv1:,}")
    print(f"  Stage 2 Train : {tr2:,} | Dev: {dv2:,}")


if __name__ == "__main__":
    main()
