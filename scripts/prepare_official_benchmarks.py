"""Download & Standardize Official Vietnamese Benchmarks (ViLexNorm, VSEC) + Real Social Pool.

Zero external dependencies (Python standard library only). Produces:
  1. `data/benchmarks/vilexnorm_dev.jsonl`   (Official EACL 2024 dev split)
  2. `data/benchmarks/vilexnorm_test.jsonl`  (Official EACL 2024 blind test split — NEVER trained on!)
  3. `data/benchmarks/vsec_test.jsonl`       (Official VSEC 9,341 human spelling error benchmark — NEVER trained on!)
  4. `data/raw/social_pool.txt`              (Real social comments from ViLexNorm train, ViCTSD train/val, ViHSD train/dev)

Usage:
    python scripts/prepare_official_benchmarks.py
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vietnamese_phonology import normalize_nfc

SOURCES: Dict[str, str] = {
    "vilexnorm_train.csv": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/train.csv",
    "vilexnorm_dev.csv": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/dev.csv",
    "vilexnorm_test.csv": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/test.csv",
    "vsec.jsonl": "https://raw.githubusercontent.com/VSEC2021/VSEC/main/Dataset/VSEC.jsonl",
    "victsd_train.csv": "https://huggingface.co/datasets/tarudesu/ViCTSD/resolve/main/ViCTSD_train.csv",
    "victsd_valid.csv": "https://huggingface.co/datasets/tarudesu/ViCTSD/resolve/main/ViCTSD_valid.csv",
    "vihsd.csv": "https://huggingface.co/datasets/visolex/ViHSD/resolve/main/ViHSD.csv",
}


def ensure_downloads(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dst = raw_dir / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        print(f"[Download] {name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "ViTelex-SLM-Research/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            dst.write_bytes(r.read())


def export_vilexnorm_split(csv_path: Path, out_jsonl: Path, prefix: str) -> int:
    count = 0
    with csv_path.open(encoding="utf-8", newline="") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(csv.DictReader(fin)):
            orig = normalize_nfc(str(row.get("original", "")).strip())
            norm = normalize_nfc(str(row.get("normalized", "")).strip())
            if orig and norm:
                fout.write(
                    json.dumps(
                        {"id": f"{prefix}_{idx:05d}", "input": orig, "target_formal": norm, "target": norm},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
    return count


def export_vsec(vsec_raw: Path, out_jsonl: Path) -> int:
    count = 0
    with vsec_raw.open(encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            obj = json.loads(line)
            anns = obj.get("annotations") or []
            if not anns:
                continue
            src_toks: List[str] = []
            tgt_toks: List[str] = []
            n_errs = 0
            for a in anns:
                cur = normalize_nfc(str(a.get("current_syllable", "")).strip())
                alts = a.get("alternative_syllables") or []
                is_ok = bool(a.get("is_correct", True))
                if not cur:
                    continue
                src_toks.append(cur)
                if not is_ok and alts:
                    tgt_toks.append(normalize_nfc(str(alts[0]).strip()))
                    n_errs += 1
                else:
                    tgt_toks.append(cur)
            if src_toks:
                src_s = " ".join(src_toks)
                tgt_s = " ".join(tgt_toks)
                fout.write(
                    json.dumps(
                        {
                            "id": f"vsec_{idx:05d}",
                            "input": src_s,
                            "target_formal": tgt_s,
                            "target_casual": tgt_s,
                            "target": tgt_s,
                            "num_errors": n_errs,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
    return count


def build_social_pool(raw_dir: Path, out_txt: Path) -> int:
    """Collect real Vietnamese social comments strictly from TRAIN/DEV splits (zero test leakage)."""
    sents: List[str] = []

    # 1. ViLexNorm train ONLY (dev/test held out for tuning & final evaluation)
    with (raw_dir / "vilexnorm_train.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            s = normalize_nfc(str(row.get("original", "")).strip())
            if s:
                sents.append(s)

    # 2. ViCTSD train + valid (non-toxic comments ONLY to avoid profanity hallucinations during distillation)
    for name in ("victsd_train.csv", "victsd_valid.csv"):
        with (raw_dir / name).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if str(row.get("Toxicity", "0")).strip() != "0":
                    continue
                s = normalize_nfc(str(row.get("Comment", "")).strip())
                if s:
                    sents.append(s)

    # 3. ViHSD train + dev CLEAN (label_id == 0) ONLY
    with (raw_dir / "vihsd.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("type", "")).strip().lower() in ("train", "dev") and str(row.get("label_id", "")).strip() == "0":
                s = normalize_nfc(str(row.get("free_text", "")).strip())
                if s:
                    sents.append(s)

    # Deduplicate single-line entries preserving order
    unique = list(dict.fromkeys(" ".join(s.split()) for s in sents if s.strip()))
    out_txt.write_text("\n".join(unique) + "\n", encoding="utf-8")
    return len(unique)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    raw_dir = Path("data/raw")
    bench_dir = Path("data/benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)

    ensure_downloads(raw_dir)
    n_vln_dev = export_vilexnorm_split(raw_dir / "vilexnorm_dev.csv", bench_dir / "vilexnorm_dev.jsonl", "vln_dev")
    n_vln_test = export_vilexnorm_split(raw_dir / "vilexnorm_test.csv", bench_dir / "vilexnorm_test.jsonl", "vln_test")
    n_vsec = export_vsec(raw_dir / "vsec.jsonl", bench_dir / "vsec_test.jsonl")
    n_pool = build_social_pool(raw_dir, raw_dir / "social_pool.txt")

    print("=== Đã chuẩn hóa xong toàn bộ benchmark & kho bình luận thật ===")
    print(f"  ViLexNorm Dev  : {n_vln_dev:,} -> data/benchmarks/vilexnorm_dev.jsonl")
    print(f"  ViLexNorm Test : {n_vln_test:,} -> data/benchmarks/vilexnorm_test.jsonl  (BLIND HOLDOUT)")
    print(f"  VSEC Test      : {n_vsec:,} -> data/benchmarks/vsec_test.jsonl       (BLIND HOLDOUT)")
    print(f"  Social Pool    : {n_pool:,} -> data/raw/social_pool.txt")


if __name__ == "__main__":
    main()
