"""Fetch Domain 2 (UIT-VSFC Education) & Domain 3 (FineWeb-2 Vietnamese Web/News) — Zero Heavy Deps.

Pulls clean, properly accented Vietnamese sentences directly via HTTPS:
  1. Domain 2 (`ura-hcmut/UIT-VSFC` train + valid ONLY) -> `data/raw/uit_vsfc_clean.txt`
  2. Domain 3 (`HuggingFaceFW/fineweb-2` vie_Latn via HF Datasets Server `/rows`) -> `data/raw/fineweb2_clean.txt`

Both outputs are deduplicated and strictly filtered against `ViLexNorm dev/test` and `VSEC` (0% leakage).

Usage:
    python scripts/fetch_extra_domains.py --fineweb-target 25000
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_teacher_dataset import filter_eval_leakage, load_excluded_eval_sentences
from src.vietnamese_phonology import normalize_nfc

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?])\s+|\n+")
_SPACE_RE = re.compile(r"\s+")
_BAD_WEB_RE = re.compile(r"(cookie|javascript|copyright|©|đăng nhập|đăng ký ngay|xem thêm tại|http|www\.|@gmail)", re.IGNORECASE)


def clean_formal_sentence(raw: str, min_words: int = 5, max_words: int = 36, min_accent_ratio: float = 0.42) -> Optional[str]:
    s = normalize_nfc(raw.strip())
    if not s or _BAD_WEB_RE.search(s):
        return None
    s = _URL_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip(" -–—•*|>")
    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return None
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) < min_words:
        return None
    # Reject shouty all-caps headers or heavy symbol/number spam
    upper_words = sum(1 for w in alpha_words if w.isupper() and len(w) > 1)
    if upper_words / len(alpha_words) > 0.35:
        return None
    accented = sum(1 for w in alpha_words if not w.isascii())
    if (accented / len(alpha_words)) < min_accent_ratio:
        return None
    return s


def fetch_uit_vsfc(raw_dir: Path) -> List[str]:
    urls = {
        "uit_vsfc_train.csv": "https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/resolve/main/UIT-VSFC_train.csv",
        "uit_vsfc_valid.csv": "https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/resolve/main/UIT-VSFC_valid.csv",
    }
    sents: List[str] = []
    for fname, url in urls.items():
        dst = raw_dir / fname
        if not dst.exists() or dst.stat().st_size == 0:
            req = urllib.request.Request(url, headers={"User-Agent": "ViTelex-SLM-Research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dst.write_bytes(r.read())
        with dst.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            text_col = next((c for c in ("sentence", "Sentence", "text", "Text", "comment") if c in cols), cols[0])
            for row in reader:
                c = clean_formal_sentence(str(row.get(text_col, "")), min_words=5, max_words=36, min_accent_ratio=0.35)
                if c:
                    sents.append(c)
    return list(dict.fromkeys(sents))


def fetch_fineweb2_vietnamese(target_sentences: int = 25000, stride: int = 100) -> List[str]:
    """Stream clean Vietnamese web/news sentences from HuggingFaceFW/fineweb-2 without downloading 4.8GB parquet."""
    collected: List[str] = []
    seen = set()
    offset = 0
    page_size = 100
    consecutive_errors = 0

    while len(collected) < target_sentences and offset < 50000:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceFW/fineweb-2&config=vie_Latn&split=train&offset={offset}&length={page_size}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ViTelex-SLM-Research/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            consecutive_errors = 0
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                print(f"[FineWeb-2] Dừng sớm sau 5 lỗi liên tiếp tại offset={offset}: {err}")
                break
            time.sleep(min(15.0, 2.0 ** consecutive_errors))
            continue

        rows = data.get("rows") or []
        if not rows:
            break

        for item in rows:
            row = item.get("row") or {}
            if float(row.get("language_score", 1.0)) < 0.90:
                continue
            txt = str(row.get("text", ""))
            # Take up to 12 clean sentences per web document to maximize topic diversity!
            doc_added = 0
            for part in _SENT_SPLIT_RE.split(txt):
                c = clean_formal_sentence(part, min_words=6, max_words=34, min_accent_ratio=0.45)
                if c and c.lower() not in seen:
                    seen.add(c.lower())
                    collected.append(c)
                    doc_added += 1
                    if doc_added >= 12 or len(collected) >= target_sentences:
                        break
            if len(collected) >= target_sentences:
                break

        offset += stride
        if offset % 1000 == 0 or len(collected) >= target_sentences:
            print(f"  [FineWeb-2] offset={offset:,} -> {len(collected):,}/{target_sentences:,} câu sạch")

    return collected


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Fetch UIT-VSFC (Domain 2) & FineWeb-2 vie_Latn (Domain 3)")
    parser.add_argument("--fineweb-target", type=int, default=25000)
    parser.add_argument(
        "--exclude-eval",
        type=Path,
        nargs="*",
        default=[
            Path("data/benchmarks/vilexnorm_dev.jsonl"),
            Path("data/benchmarks/vilexnorm_test.jsonl"),
            Path("data/benchmarks/vsec_test.jsonl"),
        ],
    )
    args = parser.parse_args()

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    excluded = load_excluded_eval_sentences(args.exclude_eval)

    print("[Domain 2] Đang tải UIT-VSFC (train + valid) ...")
    vsfc = fetch_uit_vsfc(raw_dir)
    vsfc_clean, rm_v = filter_eval_leakage(vsfc, excluded)
    (raw_dir / "uit_vsfc_clean.txt").write_text("\n".join(vsfc_clean) + "\n", encoding="utf-8")
    print(f"  -> UIT-VSFC sạch: {len(vsfc_clean):,} câu (đã loại {rm_v} câu trùng eval)")

    print(f"[Domain 3] Đang stream {args.fineweb_target:,} câu từ HuggingFaceFW/fineweb-2 (vie_Latn) ...")
    fw = fetch_fineweb2_vietnamese(target_sentences=args.fineweb_target)
    fw_clean, rm_f = filter_eval_leakage(fw, excluded)
    (raw_dir / "fineweb2_clean.txt").write_text("\n".join(fw_clean) + "\n", encoding="utf-8")
    print(f"  -> FineWeb-2 sạch: {len(fw_clean):,} câu (đã loại {rm_f} câu trùng eval)")


if __name__ == "__main__":
    main()
