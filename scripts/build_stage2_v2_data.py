"""Build Stage 2 v2 14-Error-Type Training Dataset & Independent `stress14_test.jsonl` Benchmark.

Reuses ONLY the already leak-filtered splits (`data/final/train_stage2.jsonl` and `dev_stage2.jsonl`)
so 0% overlap with `ViLexNorm dev/test` and `VSEC test` is preserved by construction, and adds
balanced supervision for all 5 previously under-covered error families:
  - #5  Key insertion / stretched chars (`khôong`, `quáaaa`)
  - #6  Vietnamese IME mangling English (`ưeb->web`, `côde->code`, `fĩ->fix`, `sẻver->server`)
  - #10 Regional rhyme/coda confusions (`n<->ng`, `t<->c`, `ươ<->ư`, `i<->y`)
  - #11 Glued words (`đihọc->đi học`, `vàahệ->và hệ`)
  - #12 Split words (`đ ược->được`, `sinh viê n->sinh viên`)
  - #13 Formal compound teencode + Telex hybrid (`sv dh`, `ddhoc`, `k bt`)

Also constructs `data/benchmarks/stress14_test.jsonl` (700 targeted examples: 50 per category
across all 14 error types) strictly from held-out `dev_stage2.jsonl` targets (0% train overlap).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qwerty_noise import (
    QWERTY_NEIGHBORS,
    REGIONAL_ONSET_SWAPS,
    corrupt_for_stage2_v2,
    inject_compound_teencode_formal,
    simulate_ime_english_corruption,
    simulate_key_insertion,
    simulate_missing_diacritic,
    simulate_rhyme_coda_error,
    simulate_word_boundary_error,
)
from src.telex_engine import compose_telex, decompose_to_telex
from src.vietnamese_phonology import (
    apply_tone_to_rhyme,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    parse_syllable,
)


def _read_jsonl(path: Path) -> List[Dict[str, str]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _preserve_case(orig: str, rep: str) -> str:
    if not orig or not rep:
        return rep
    if orig[0].isupper():
        return rep[0].upper() + rep[1:]
    return rep


def _apply_specific_category(clean: str, cat: str, rng: random.Random) -> Tuple[str, bool]:
    """Deterministically synthesize a specific error category (#1..#14) on a held-out clean sentence."""
    text = normalize_nfc(clean.strip())
    toks = text.split()
    vn_idx = [i for i, w in enumerate(toks) if is_valid_vietnamese_syllable(w.lower()) and len(w) >= 2]

    if cat == "14_clean_codeswitch":
        return text, True

    if cat == "01_raw_telex":
        cands = [i for i in vn_idx if (tx := decompose_to_telex(toks[i].lower())) and tx[0] != toks[i].lower()]
        if not cands:
            return text, False
        for i in rng.sample(cands, k=min(rng.randint(2, 4), len(cands))):
            tx = decompose_to_telex(toks[i].lower())[0]
            toks[i] = _preserve_case(toks[i], tx)
        return " ".join(toks), True

    if cat == "02_qwerty_sub":
        cands = [i for i in vn_idx if (tx := decompose_to_telex(toks[i].lower())) and len(tx[0]) >= 3]
        if not cands:
            return text, False
        edited = False
        for i in rng.sample(cands, k=min(2, len(cands))):
            tx = decompose_to_telex(toks[i].lower())[0]
            pos = len(tx) - 1
            nbrs = QWERTY_NEIGHBORS.get(tx[pos], [])
            if nbrs:
                new_ch = rng.choice([k for k, d in nbrs if d <= 1.25] or [nbrs[0][0]])
                mut = tx[:pos] + new_ch
                if rng.random() < 0.45:
                    cm = compose_telex(mut)
                    mut = cm if (cm != toks[i].lower() and not cm.isascii()) else mut
                if mut != toks[i].lower():
                    toks[i] = _preserve_case(toks[i], mut)
                    edited = True
        return " ".join(toks), edited

    if cat == "03_transposition":
        cands = [i for i in vn_idx if (tx := decompose_to_telex(toks[i].lower())) and len(tx[0]) >= 3]
        if not cands:
            return text, False
        edited = False
        for i in rng.sample(cands, k=min(2, len(cands))):
            tx = decompose_to_telex(toks[i].lower())[0]
            for pos in range(len(tx) - 2, -1, -1):
                if tx[pos] != tx[pos + 1]:
                    mut = tx[:pos] + tx[pos + 1] + tx[pos] + tx[pos + 2 :]
                    toks[i] = _preserve_case(toks[i], mut)
                    edited = True
                    break
        return " ".join(toks), edited

    if cat == "04_drop_char_mod":
        cands = [i for i in vn_idx if len(toks[i]) >= 3 and not toks[i].isascii()]
        if not cands:
            return text, False
        for i in rng.sample(cands, k=min(2, len(cands))):
            toks[i] = toks[i][:-1]
        return " ".join(toks), True

    if cat == "05_key_insertion":
        cands = [i for i in vn_idx if len(toks[i]) >= 3]
        if not cands:
            return text, False
        for i in rng.sample(cands, k=min(2, len(cands))):
            toks[i], _ = simulate_key_insertion(toks[i], rng)
        return " ".join(toks), True

    if cat == "06_ime_english":
        en_idx = [
            i for i, w in enumerate(toks)
            if w.isascii() and w.isalpha() and len(w) >= 3 and not is_valid_vietnamese_syllable(w.lower())
        ]
        if not en_idx:
            return text, False
        edited = False
        for i in rng.sample(en_idx, k=min(2, len(en_idx))):
            mut, st = simulate_ime_english_corruption(toks[i], rng)
            if st != "none" and mut != toks[i]:
                toks[i] = mut
                edited = True
        return " ".join(toks), edited

    if cat == "07_missing_diacritics":
        accented = [i for i in vn_idx if not toks[i].isascii()]
        if len(accented) < 2:
            return text, False
        for i in accented:
            mut, _ = simulate_missing_diacritic(toks[i].lower(), rng)
            toks[i] = _preserve_case(toks[i], mut)
        return " ".join(toks), True

    if cat == "08_tone_confusion":
        cands = [i for i in vn_idx if (p := parse_syllable(toks[i].lower())) and p[2] in (3, 4)]
        if not cands:
            return text, False
        for i in rng.sample(cands, k=min(2, len(cands))):
            onset, rhyme, tid = parse_syllable(toks[i].lower())
            nt = 4 if tid == 3 else 3
            toks[i] = _preserve_case(toks[i], normalize_nfc(onset + apply_tone_to_rhyme(rhyme, nt, onset=onset)))
        return " ".join(toks), True

    if cat == "09_regional_onset":
        cands = [i for i in vn_idx if (p := parse_syllable(toks[i].lower())) and p[0] in REGIONAL_ONSET_SWAPS]
        if not cands:
            return text, False
        for i in rng.sample(cands, k=min(2, len(cands))):
            onset, rhyme, tid = parse_syllable(toks[i].lower())
            no = rng.choice(REGIONAL_ONSET_SWAPS[onset])
            toks[i] = _preserve_case(toks[i], normalize_nfc(no + apply_tone_to_rhyme(rhyme, tid, onset=no)))
        return " ".join(toks), True

    if cat == "10_rhyme_coda":
        rng.shuffle(vn_idx)
        edited = 0
        for i in vn_idx:
            mut, st = simulate_rhyme_coda_error(toks[i].lower(), rng)
            if st != "none" and mut != toks[i].lower():
                toks[i] = _preserve_case(toks[i], mut)
                edited += 1
                if edited >= 2:
                    break
        return " ".join(toks), edited > 0

    if cat == "11_word_glue":
        out_t, st = simulate_word_boundary_error(toks, rng, force_kind="glue")
        return " ".join(out_t), st == "word_glue"

    if cat == "12_word_split":
        out_t, st = simulate_word_boundary_error(toks, rng, force_kind="split")
        return " ".join(out_t), st == "word_split"

    if cat == "13_teencode_hybrid":
        out_s, changed = inject_compound_teencode_formal(text, rng)
        return out_s, changed

    return text, False


def augment_split(rows: List[Dict[str, str]], rng: random.Random, aug_rate: float = 0.34) -> Tuple[List[Dict[str, str]], Counter]:
    out = list(rows)
    stats: Counter = Counter()
    seen_targets_per_mode = set()

    for r in rows:
        dom = r.get("domain", "")
        mode = r.get("mode", "formal")
        tgt = r["target"]
        key = (dom, mode, tgt)
        if key in seen_targets_per_mode:
            continue
        seen_targets_per_mode.add(key)

        # Bilingual sentences ALWAYS receive dedicated IME-mangled English (#6) + clean code-switch identity (#14)
        if dom == "bilingual":
            noisy_en, st = corrupt_for_stage2_v2(tgt, mode=mode, rng=rng, force_profile="ime_english")
            if st == "ime_english" and noisy_en != tgt:
                out.append({"id": f"{r['id']}_v2en", "domain": dom, "mode": mode, "input": noisy_en, "target": tgt})
                stats["ime_english"] += 1
            if rng.random() < 0.35:
                out.append({"id": f"{r['id']}_v2cl", "domain": dom, "mode": mode, "input": tgt, "target": tgt})
                stats["clean_bilingual"] += 1
            continue

        if rng.random() > aug_rate:
            continue

        noisy, prof = corrupt_for_stage2_v2(tgt, mode=mode, rng=rng)
        if prof == "clean":
            out.append({"id": f"{r['id']}_v2cl", "domain": dom, "mode": mode, "input": tgt, "target": tgt})
            stats["clean"] += 1
        elif noisy and noisy != tgt:
            out.append({"id": f"{r['id']}_v2_{prof}", "domain": dom, "mode": mode, "input": noisy, "target": tgt})
            stats[prof] += 1

    rng.shuffle(out)
    return out, stats


def build_stress14(dev_rows: List[Dict[str, str]], per_cat: int, rng: random.Random) -> List[Dict[str, str]]:
    """Build 700-row independent 14-error benchmark strictly from held-out `dev_stage2.jsonl` targets."""
    cats = [
        "01_raw_telex", "02_qwerty_sub", "03_transposition", "04_drop_char_mod",
        "05_key_insertion", "06_ime_english", "07_missing_diacritics", "08_tone_confusion",
        "09_regional_onset", "10_rhyme_coda", "11_word_glue", "12_word_split",
        "13_teencode_hybrid", "14_clean_codeswitch",
    ]
    # Collect unique clean dev targets (prefer bilingual for #06 and #14)
    bilingual_targets: List[str] = []
    general_targets: List[str] = []
    seen = set()
    for r in dev_rows:
        if r.get("mode") != "formal":
            continue
        t = normalize_nfc(r["target"].strip())
        if len(t.split()) < 5 or len(t.split()) > 35 or t in seen:
            continue
        seen.add(t)
        if r.get("domain") == "bilingual":
            bilingual_targets.append(t)
        else:
            general_targets.append(t)

    stress_rows: List[Dict[str, str]] = []
    for cat in cats:
        if cat in ("06_ime_english", "14_clean_codeswitch"):
            bi = list(bilingual_targets)
            gen = list(general_targets)
            rng.shuffle(bi)
            rng.shuffle(gen)
            pool = bi + gen
        else:
            pool = list(general_targets + bilingual_targets)
            rng.shuffle(pool)
        picked = 0
        for idx, tgt in enumerate(pool):
            noisy, ok = _apply_specific_category(tgt, cat, rng)
            if not ok:
                continue
            if cat != "14_clean_codeswitch" and noisy == tgt:
                continue
            stress_rows.append(
                {
                    "id": f"stress14_{cat}_{picked:03d}",
                    "error_type": cat,
                    "mode": "formal",
                    "input": noisy,
                    "target": tgt,
                }
            )
            picked += 1
            if picked >= per_cat:
                break
    return stress_rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Build Stage 2 v2 14-error dataset and stress14 benchmark")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--aug-rate", type=float, default=0.38)
    parser.add_argument("--stress-per-cat", type=int, default=50)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tr_in = _read_jsonl(ROOT / "data/final/train_stage2.jsonl")
    dv_in = _read_jsonl(ROOT / "data/final/dev_stage2.jsonl")

    tr_v2, tr_stats = augment_split(tr_in, rng, aug_rate=args.aug_rate)
    dv_v2, dv_stats = augment_split(dv_in, rng, aug_rate=args.aug_rate)
    stress_rows = build_stress14(dv_in, per_cat=args.stress_per_cat, rng=rng)

    def _write(path: Path, rows: List[Dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(ROOT / "data/final/train_stage2_v2.jsonl", tr_v2)
    _write(ROOT / "data/final/dev_stage2_v2.jsonl", dv_v2)
    _write(ROOT / "data/benchmarks/stress14_test.jsonl", stress_rows)

    print(f"[Stage2 v2] train_stage2_v2.jsonl: {len(tr_in):,} -> {len(tr_v2):,} rows | added={dict(tr_stats)}")
    print(f"[Stage2 v2] dev_stage2_v2.jsonl  : {len(dv_in):,} -> {len(dv_v2):,} rows | added={dict(dv_stats)}")
    cat_counts = Counter(r["error_type"] for r in stress_rows)
    print(f"[Stress14 ] stress14_test.jsonl  : {len(stress_rows):,} rows across {len(cat_counts)} categories")
    for c in sorted(cat_counts):
        ex = next(r for r in stress_rows if r["error_type"] == c)
        print(f"  {c:<22} ({cat_counts[c]:>2}): {ex['input'][:72]}  =>  {ex['target'][:72]}")


if __name__ == "__main__":
    main()
