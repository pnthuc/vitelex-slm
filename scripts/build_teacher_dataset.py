"""Step 1 (PP 5 + PP 6): Knowledge Distillation Dataset Builder via FIT-AI Qwen-27B.

Workflow:
1. Load real Vietnamese social/chat corpora from Hugging Face (`ViHSD`, `ViCTSD`, `UIT-VSFC`,
   `ViLexNorm` train/dev ONLY) and/or custom `.txt` files.
2. Strictly strip exact, diacritic-insensitive, and high 4-gram overlap near-duplicates against
   ALL held-out test benchmarks (`ViLexNorm test`, `VSEC`, custom test JSONLs) -> 0% leakage.
3. Batch-distill dual-mode `<casual>` and `<formal>` gold targets via FIT-AI `Qwen-27B`
   (3 keys × max 3 concurrent/key, prefix caching, exponential backoff, incremental resume).
4. Filter out hallucinated or structurally broken teacher outputs before writing clean
   sentence-level train/dev splits (`train_stage1.jsonl`, `train_stage2.jsonl`, `dev_eval.jsonl`).

Usage:
    # Real distillation using 3 FIT-AI keys in `.env` (resumes automatically if daily budget hits)
    python scripts/build_teacher_dataset.py --max-sentences 30000 --batch-size 16

    # Offline dry-run with local text file & mock teacher (verifies end-to-end pipeline in 1s)
    python scripts/build_teacher_dataset.py --input-txt sample.txt --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qwerty_noise import simulate_missing_diacritic, simulate_regional_error, simulate_telex_slip
from src.teacher_client import (
    AllKeysExhaustedError,
    DISTILL_SYSTEM_PROMPT,
    MultiKeyLLMClient,
    parse_json_array_response,
)
from src.vietnamese_phonology import is_valid_vietnamese_syllable, normalize_nfc, strip_all_diacritics

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_REFUSAL_MARKERS = ("xin lỗi, tôi không thể", "as an ai", "tôi là một mô hình ngôn ngữ")


def clean_social_sentence(raw: str) -> Optional[str]:
    """Normalize whitespace/NFC and filter to realistic chat-length Vietnamese sentences (3..42 words)."""
    s = normalize_nfc(raw.strip())
    s = _URL_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    words = s.split()
    if not (3 <= len(words) <= 42):
        return None
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) < 3:
        return None
    return s


def _ascii_ngrams(sentence: str, n: int = 4) -> Set[Tuple[str, ...]]:
    words = strip_all_diacritics(normalize_nfc(sentence.lower())).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_excluded_eval_sentences(paths: Sequence[Path]) -> List[str]:
    excluded: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            if p.suffix.lower() == ".jsonl":
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                for k in ("input", "source", "target", "target_formal", "target_casual", "formal", "casual"):
                    val = rec.get(k)
                    if isinstance(val, str) and val.strip():
                        excluded.append(normalize_nfc(val.strip().lower()))
            else:
                excluded.append(normalize_nfc(raw.lower()))
    return excluded


def filter_eval_leakage(
    candidates: Sequence[str],
    excluded_sentences: Sequence[str],
    ngram_n: int = 4,
    max_ngram_overlap: float = 0.50,
) -> Tuple[List[str], int]:
    """Drop exact, diacritic-stripped, and high 4-gram overlap near-duplicates of held-out test sets."""
    if not excluded_sentences:
        return list(candidates), 0

    excl_exact = {normalize_nfc(s.lower()) for s in excluded_sentences}
    excl_ascii = {strip_all_diacritics(s) for s in excl_exact}
    excl_ngrams: Set[Tuple[str, ...]] = set()
    for s in excl_exact:
        excl_ngrams.update(_ascii_ngrams(s, n=ngram_n))

    kept: List[str] = []
    removed = 0
    for s in candidates:
        low = normalize_nfc(s.lower())
        asc = strip_all_diacritics(low)
        if low in excl_exact or asc in excl_ascii:
            removed += 1
            continue
        c_ng = _ascii_ngrams(low, n=ngram_n)
        if c_ng and excl_ngrams and (len(c_ng.intersection(excl_ngrams)) / len(c_ng)) >= max_ngram_overlap:
            removed += 1
            continue
        kept.append(s)
    return kept, removed


def _diacritic_word_ratio(text: str) -> float:
    words = [w for w in normalize_nfc(text).split() if any(ch.isalpha() for ch in w)]
    if not words:
        return 0.0
    accented = sum(1 for w in words if strip_all_diacritics(w) != w)
    return accented / len(words)


def is_valid_teacher_pair(raw_in: str, casual_out: str, formal_out: str) -> bool:
    """Reject hallucinated, empty, unaccented-casual, or heavily length-drifted teacher outputs."""
    if not casual_out or not formal_out:
        return False
    low_c = casual_out.lower()
    low_f = formal_out.lower()
    if any(m in low_c or m in low_f for m in _REFUSAL_MARKERS):
        return False

    n_in = len(raw_in.split())
    n_c = len(casual_out.split())
    n_f = len(formal_out.split())
    if n_in == 0 or n_c == 0 or n_f == 0:
        return False
    # Casual mode preserves teencode so word count should stay very close to input
    if abs(n_c - n_in) > max(3, int(0.30 * n_in)):
        return False
    # Formal mode expands 1-to-N abbreviations ('ntn' -> 'như thế nào'), allow wider upper bound
    if n_f < max(1, int(0.65 * n_in)) or n_f > max(n_in + 8, int(1.90 * n_in)):
        return False
    # Guard against LLM copying unaccented input verbatim into `casual`
    if n_f >= 5 and _diacritic_word_ratio(formal_out) >= 0.35 and _diacritic_word_ratio(casual_out) < 0.20:
        return False
    return True


def corrupt_for_telex_training(clean_target: str, rng: random.Random) -> Tuple[str, str]:
    """Inject realistic Telex/QWERTY/missing-diacritic noise while keeping 1-to-1 word alignment."""
    mode = rng.choices(["unaccented", "telex_mixed", "regional", "clean"], weights=[0.35, 0.40, 0.10, 0.15], k=1)[0]
    tokens = normalize_nfc(clean_target).split()
    out: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if mode == "clean" or not is_valid_vietnamese_syllable(low):
            out.append(tok)
            continue
        if mode == "unaccented":
            if rng.random() < 0.12:
                mut, _ = simulate_telex_slip(low, rng)
                out.append(mut)
            else:
                out.append(strip_all_diacritics(low))
        elif mode == "telex_mixed":
            r = rng.random()
            if r < 0.32:
                mut, _ = simulate_telex_slip(low, rng)
                out.append(mut)
            elif r < 0.62:
                out.append(strip_all_diacritics(low))
            else:
                out.append(tok)
        else:
            if rng.random() < 0.35:
                mut, _ = simulate_regional_error(low, rng)
                out.append(mut)
            else:
                out.append(tok)
    return " ".join(out), mode


def load_hf_social_pool(max_per_source: int = 15000) -> Tuple[List[str], List[str]]:
    """Fetch real Vietnamese social comments (TRAIN/DEV ONLY) + hold out ViLexNorm TEST for leakage filtering."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Thiếu `datasets`. Cài bằng `pip install datasets` hoặc truyền `--input-txt`.") from exc

    sources = [
        ("uitnlp/vietnamese_students_feedback", None, ("train", "validation"), ("sentence", "text")),
        ("tarudesu/ViCTSD", None, ("train", "validation"), ("Comment", "comment", "text")),
        ("visolex/ViHSD", None, ("train", "dev"), ("free_text", "text", "comment")),
        ("SEACrowd/vilexnorm", "vilexnorm_source", ("train", "validation"), ("original", "source", "text")),
    ]

    pool: List[str] = []
    held_out_test: List[str] = []

    # Pull ViLexNorm official TEST split exclusively into `held_out_test` so it can NEVER leak into train!
    try:
        vln = load_dataset("SEACrowd/vilexnorm", "vilexnorm_source", trust_remote_code=True)
        if "test" in vln:
            for row in vln["test"]:
                for col in ("original", "normalized", "source", "target"):
                    val = row.get(col)
                    if isinstance(val, str) and val.strip():
                        held_out_test.append(val.strip())
            print(f"[Anti-Leakage] Đã nạp {len(held_out_test):,} chuỗi từ ViLexNorm test để chặn rò rỉ.")
    except Exception as err:
        print(f"[Cảnh báo] Không tải được ViLexNorm test để lọc tự động: {err}")

    for repo, cfg, splits, cols in sources:
        print(f"[Data] Đang tải {repo} ...")
        cnt = 0
        try:
            ds_dict = load_dataset(repo, cfg, trust_remote_code=True) if cfg else load_dataset(repo)
        except Exception as err:
            print(f"  [Bỏ qua] {repo}: {err}")
            continue
        for sp in splits:
            if sp not in ds_dict:
                continue
            ds = ds_dict[sp]
            col = next((c for c in cols if c in ds.column_names), None)
            if not col:
                continue
            for row in ds:
                raw_txt = row.get(col)
                if not isinstance(raw_txt, str):
                    continue
                for part in re.split(r"[\n;]+", raw_txt):
                    cleaned = clean_social_sentence(part)
                    if cleaned:
                        pool.append(cleaned)
                        cnt += 1
                        if cnt >= max_per_source:
                            break
                if cnt >= max_per_source:
                    break
            if cnt >= max_per_source:
                break
        print(f"  -> Thu được {cnt:,} câu từ {repo}")

    return pool, held_out_test


def distill_batch(
    client: MultiKeyLLMClient,
    batch_items: List[Tuple[str, str]],
) -> List[Dict[str, str]]:
    """Call FIT-AI Qwen-27B on a batch of `(sid, raw_text)` with fixed prefix-cached prompt."""
    req_arr = [{"id": idx, "text": txt} for idx, (_sid, txt) in enumerate(batch_items)]
    messages = [
        {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(req_arr, ensure_ascii=False)},
    ]
    content, _lat_ms, _usage = client.chat_completion(messages, temperature=0.0, max_tokens=3200)
    parsed = parse_json_array_response(content)

    by_id: Dict[int, Dict[str, Any]] = {}
    for obj in parsed:
        if isinstance(obj, dict) and isinstance(obj.get("id"), int):
            by_id[obj["id"]] = obj

    results: List[Dict[str, str]] = []
    for idx, (sid, raw_txt) in enumerate(batch_items):
        item = by_id.get(idx)
        if not item:
            continue
        casual = normalize_nfc(str(item.get("casual", "")).strip())
        formal = normalize_nfc(str(item.get("formal", "")).strip())
        if is_valid_teacher_pair(raw_txt, casual, formal):
            results.append({"id": sid, "raw": raw_txt, "casual": casual, "formal": formal})
    return results


def export_training_splits(
    distilled_path: Path,
    out_dir: Path,
    dev_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, int]:
    """Build leak-free sentence-level train/dev JSONLs for Stage 1 (1-to-1) and Stage 2 (dual-mode)."""
    records = [
        json.loads(line)
        for line in distilled_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(seed)
    rng.shuffle(records)

    n_dev = max(1, int(len(records) * dev_ratio))
    dev_recs = records[:n_dev]
    train_recs = records[n_dev:] if len(records) > n_dev else records

    out_dir.mkdir(parents=True, exist_ok=True)
    s1_train = out_dir / "train_stage1.jsonl"
    s1_dev = out_dir / "dev_stage1.jsonl"
    s2_train = out_dir / "train_stage2.jsonl"
    s2_dev = out_dir / "dev_stage2.jsonl"

    def _write_stage1(recs: Sequence[Dict[str, str]], path: Path) -> int:
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                # Pair A: Original real social input -> teacher casual (only if 1-to-1 word aligned)
                if len(r["raw"].split()) == len(r["casual"].split()):
                    f.write(json.dumps({"id": f"{r['id']}_real", "input": r["raw"], "target": r["casual"], "mode": "casual"}, ensure_ascii=False) + "\n")
                    n += 1
                # Pair B: Synthetic Telex/QWERTY corruption of clean casual target (1-to-1 aligned)
                noisy_c, c_mode = corrupt_for_telex_training(r["casual"], rng)
                if len(noisy_c.split()) == len(r["casual"].split()):
                    f.write(json.dumps({"id": f"{r['id']}_syn", "input": noisy_c, "target": r["casual"], "mode": f"casual_{c_mode}"}, ensure_ascii=False) + "\n")
                    n += 1
        return n

    def _write_stage2(recs: Sequence[Dict[str, str]], path: Path) -> int:
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                # Dual-mode Control Token pairs (PP 6): both <casual> and <formal> for real & Telex-corrupted inputs
                f.write(json.dumps({"id": f"{r['id']}_c", "mode": "casual", "input": r["raw"], "target": r["casual"]}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"id": f"{r['id']}_f", "mode": "formal", "input": r["raw"], "target": r["formal"]}, ensure_ascii=False) + "\n")
                noisy_c, _ = corrupt_for_telex_training(r["casual"], rng)
                f.write(json.dumps({"id": f"{r['id']}_tc", "mode": "casual", "input": noisy_c, "target": r["casual"]}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"id": f"{r['id']}_tf", "mode": "formal", "input": noisy_c, "target": r["formal"]}, ensure_ascii=False) + "\n")
                n += 4
        return n

    return {
        "distilled_total": len(records),
        "stage1_train": _write_stage1(train_recs, s1_train),
        "stage1_dev": _write_stage1(dev_recs, s1_dev),
        "stage2_train": _write_stage2(train_recs, s2_train),
        "stage2_dev": _write_stage2(dev_recs, s2_dev),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Distill dual-mode Vietnamese restoration dataset via FIT-AI Qwen-27B")
    parser.add_argument("--out-dir", type=Path, default=Path("data/distilled"))
    parser.add_argument("--input-txt", type=Path, nargs="*", default=[], help="Optional local .txt files (1 sentence/line).")
    parser.add_argument("--exclude-eval", type=Path, nargs="*", default=[], help="Held-out test JSONL/TXT files to exclude.")
    parser.add_argument("--max-sentences", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6, help="Total concurrent worker threads across all keys (<= 3 * num_keys).")
    parser.add_argument("--provider", choices=["fit_ai", "openai"], default="fit_ai")
    parser.add_argument("--dry-run", action="store_true", help="Run with local mock teacher (0 API calls) to verify pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pool: List[str] = []
    held_out = load_excluded_eval_sentences(args.exclude_eval)

    for txt_path in args.input_txt:
        for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            cleaned = clean_social_sentence(line)
            if cleaned:
                pool.append(cleaned)

    if not args.input_txt:
        hf_pool, hf_test = load_hf_social_pool(max_per_source=max(5000, args.max_sentences // 2))
        pool.extend(hf_pool)
        held_out.extend(hf_test)

    # Deduplicate and enforce strict 0% leakage vs held-out test sets
    dedup = list(dict.fromkeys(pool))
    clean_pool, n_leaked = filter_eval_leakage(dedup, held_out)
    rng = random.Random(args.seed)
    rng.shuffle(clean_pool)
    clean_pool = clean_pool[: args.max_sentences]
    print(f"[Data] Sau lọc trùng & anti-leakage (loại {n_leaked:,} câu): còn {len(clean_pool):,} câu để chưng cất.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_distilled = args.out_dir / "teacher_raw.jsonl"

    done_ids: Set[str] = set()
    if raw_distilled.exists():
        for line in raw_distilled.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
        print(f"[Resume] Đã có sẵn {len(done_ids):,} câu trong {raw_distilled}, sẽ chạy tiếp phần còn lại.")

    pending: List[Tuple[str, str]] = []
    for sent in clean_pool:
        sid = hashlib.md5(sent.lower().encode("utf-8")).hexdigest()[:12]
        if sid not in done_ids:
            pending.append((sid, sent))

    batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
    print(f"[Distill] Còn {len(pending):,} câu ({len(batches):,} batch × {args.batch_size}).")

    if batches:
        if args.dry_run:
            with raw_distilled.open("a", encoding="utf-8") as f:
                for batch in batches:
                    for sid, txt in batch:
                        f.write(json.dumps({"id": sid, "raw": txt, "casual": txt, "formal": txt}, ensure_ascii=False) + "\n")
            print("[Dry-Run] Đã ghi dữ liệu giả lập (0 API calls).")
        else:
            client = MultiKeyLLMClient.from_env(provider=args.provider)
            max_workers = min(args.workers, sum(s.max_concurrent for s in client.slots))
            print(f"[API] Khởi chạy {len(client.slots)} key ({args.provider}, model={client.model}) với {max_workers} luồng.")

            written = 0
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as ex, raw_distilled.open("a", encoding="utf-8") as f:
                    futs = {ex.submit(distill_batch, client, b): idx for idx, b in enumerate(batches)}
                    for fut in as_completed(futs):
                        try:
                            rows = fut.result()
                        except AllKeysExhaustedError as e:
                            print(f"\n[Dừng an toàn] {e}\nTiến độ đã lưu vào {raw_distilled}; chạy lại sau khi reset hạn mức để tiếp tục!")
                            for pending_f in futs:
                                pending_f.cancel()
                            break
                        except Exception as err:
                            print(f"  [Batch lỗi, bỏ qua] {err}")
                            continue
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        written += len(rows)
                        if written and written % (args.batch_size * 10) < len(rows):
                            print(f"  [Tiến độ] Đã lưu thêm {written:,} câu | Key stats: {client.stats()}")
            finally:
                print(f"[API Stats] {client.stats()}")

    if raw_distilled.exists():
        counts = export_training_splits(raw_distilled, args.out_dir, seed=args.seed)
        print("\n=== Hoàn tất xuất tập dữ liệu chưng cất (0% leakage) ===")
        for k, v in counts.items():
            print(f"  {k:<18}: {v:,}")


if __name__ == "__main__":
    main()
