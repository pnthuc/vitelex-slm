"""2D Physical QWERTY Keyboard Layout Distance & Realistic Vietnamese Noise Simulator.

Used in TWO core parts of the research project:
1. Inference (Candidate Scoring): Computing realistic physical finger-slip probability
   P_err(x | y) in Telex keystroke space (e.g. 'd' <-> 'f' has distance 1.0, so 'bod'
   is strongly favored as a slip of 'bof' -> 'bò').
2. Training / Evaluation (Synthetic Data Generation): Injecting realistic Vietnamese
   typing errors (Telex slips, QWERTY transpositions, omissions, missing diacritics,
   regional confusions, teencode) into clean text.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    CHAR_TO_VOWEL_TONE,
    VOWEL_TONE_TABLE,
    apply_tone_to_rhyme,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    parse_syllable,
    strip_all_diacritics,
)

# Physical QWERTY coordinates with realistic horizontal row stagger
_QWERTY_ROWS: Tuple[Tuple[str, float], ...] = (
    ("qwertyuiop", 0.00),
    ("asdfghjkl", 0.25),
    ("zxcvbnm", 0.75),
)

QWERTY_COORDS: Dict[str, Tuple[float, float]] = {}
for _row_idx, (_keys, _x_offset) in enumerate(_QWERTY_ROWS):
    for _col_idx, _k in enumerate(_keys):
        QWERTY_COORDS[_k] = (_col_idx + _x_offset, float(_row_idx))


def qwerty_distance(k1: str, k2: str) -> float:
    """Return physical Euclidean distance between two ASCII keys on a QWERTY keyboard."""
    a, b = k1.lower(), k2.lower()
    if a == b:
        return 0.0
    if a not in QWERTY_COORDS or b not in QWERTY_COORDS:
        return 3.5
    x1, y1 = QWERTY_COORDS[a]
    x2, y2 = QWERTY_COORDS[b]
    return math.hypot(x1 - x2, y1 - y2)


# Precompute close QWERTY neighbors (distance <= 1.55 covers horizontal, vertical, and tight diagonals)
QWERTY_NEIGHBORS: Dict[str, List[Tuple[str, float]]] = {}
for _k1 in QWERTY_COORDS:
    _nbrs = [
        (_k2, qwerty_distance(_k1, _k2))
        for _k2 in QWERTY_COORDS
        if _k2 != _k1 and qwerty_distance(_k1, _k2) <= 1.55
    ]
    _nbrs.sort(key=lambda item: item[1])
    QWERTY_NEIGHBORS[_k1] = _nbrs


def key_substitution_cost(k1: str, k2: str) -> float:
    """Cost in [0.0, 2.0] for mistyping key `k2` as `k1` based on physical proximity."""
    if k1 == k2:
        return 0.0
    dist = qwerty_distance(k1, k2)
    if dist <= 1.08:
        # Direct horizontal/vertical neighbor (e.g., d<->f, j<->k, s<->d, e<->r)
        return 0.55
    if dist <= 1.55:
        # Diagonal neighbor (e.g., f<->r, d<->e, f<->v, j<->u)
        return 0.85
    if dist <= 2.3:
        return 1.35
    return 1.90


def weighted_telex_distance(observed: str, target_telex: str) -> float:
    """Compute QWERTY-weighted Optimal String Alignment (Damerau-Levenshtein) distance.

    Lower cost means higher likelihood that `observed` was accidentally typed while
    intending `target_telex`.
    """
    a = observed.lower()
    b = target_telex.lower()
    if a == b:
        return 0.0

    m, n = len(a), len(b)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i * 1.05  # insertion (extra accidental keystroke)
    for j in range(1, n + 1):
        dp[0][j] = j * 1.00  # deletion (missed keystroke, e.g. phowr -> phor)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = key_substitution_cost(a[i - 1], b[j - 1])
            ins_cost = 0.70 if (i >= 2 and a[i - 1] == a[i - 2]) else 1.05  # accidental double tap
            del_cost = 0.85 if b[j - 1] in "wfsrxj" else 1.05  # commonly dropped Telex modifiers

            best = min(
                dp[i - 1][j] + ins_cost,
                dp[i][j - 1] + del_cost,
                dp[i - 1][j - 1] + sub_cost,
            )
            # Adjacent transposition (e.g., hocj -> hcoj, bof -> bfo)
            if i >= 2 and j >= 2 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 0.65)
            dp[i][j] = best

    return dp[m][n]


# Regional Vietnamese phonetic confusion pairs (for both simulation and candidate generation)
REGIONAL_ONSET_SWAPS: Dict[str, List[str]] = {
    "s": ["x"], "x": ["s"],
    "ch": ["tr"], "tr": ["ch"],
    "d": ["gi", "r"], "gi": ["d", "r"], "r": ["d", "gi"],
    "l": ["n"], "n": ["l"],
    "v": ["d", "gi"],
}

# Tone confusion pairs (especially hỏi <-> ngã in Southern/Central/Northern speech)
TONE_CONFUSIONS: Dict[int, List[int]] = {
    3: [4],  # hỏi <-> ngã
    4: [3],
    1: [5],  # huyền <-> nặng (occasional slip)
    5: [1],
}

# Regional coda & vowel-rhyme confusions (Error #10: hào quang<->hào quan, bước<->bức, kỹ<->kỉ)
REGIONAL_CODA_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("ng", "n"), ("n", "ng"),
    ("nh", "n"), ("n", "nh"),
    ("ch", "c"), ("c", "ch"),
    ("t", "c"), ("c", "t"),
    ("p", "t"), ("t", "p"),
)

REGIONAL_VOWEL_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("ươ", "ư"), ("ư", "ươ"),
    ("uô", "u"), ("u", "uô"),
    ("iê", "i"), ("yê", "iê"),
    ("i", "y"), ("y", "i"),
)

# Common Vietnamese compound formal phrases -> realistic social/hybrid abbreviations (Error #13)
COMPOUND_TEENCODE_MAP: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("đại học", ("đh", "dh", "ddhoc", "dai hoc")),
    ("sinh viên", ("sv", "svien", "s viên")),
    ("học sinh", ("hs", "hsinh", "hcoj sjnk")),
    ("trung bình", ("tb", "truq bìk", "trung bih")),
    ("mọi người", ("mn", "mng", "moi ng")),
    ("không biết", ("k bt", "ko bit", "ko bik", "khong biet")),
    ("bình thường", ("bth", "bt", "bthuong")),
    ("được không", ("dc ko", "đc k", "dc k", "dduowcj ko")),
    ("hôm nay", ("hnay", "hôm ny", "hom nay")),
    ("hôm qua", ("hqua", "hôm qa", "hom qua")),
    ("như thế nào", ("ntn", "như nào", "nhu the nao")),
    ("cảm ơn", ("tks", "cam on", "cám ơn", "thanks")),
    ("người yêu", ("ny", "ng iu", "ng yêu")),
    ("khách sạn", ("ks", "ksan", "khach san")),
    ("mình đang", ("mik dg", "mk đg", "m đang")),
    ("tiếng việt", ("tv", "tieengs viet", "tieng viet")),
    ("dễ thương", ("dth", "dthuong", "dễ thg")),
    ("phát triển", ("pt", "ptrien", "phat trien")),
    ("giảng viên", ("gv", "gvien", "giảng v")),
    ("thời gian", ("tg", "tgian", "thoi gian")),
    ("bài tập", ("bt", "btap", "bai tap")),
    ("không thể", ("ko thể", "k thể", "ko the")),
    ("của mình", ("của mik", "của mk", "cua mik")),
    ("với nhau", ("vs nhau", "với nh", "vs nh")),
    ("nhiều", ("nhìu", "nhiu", "nhiuu")),
    ("luôn", ("lun", "luon", "luoon")),
    ("nhưng", ("nhg", "nhưg", "nhung")),
    ("trường", ("trg", "trưg", "truong")),
    ("người", ("ng", "ngưi", "nguoi")),
    ("không", ("ko", "k", "kh", "khong")),
    ("được", ("dc", "đc", "duoc")),
    ("cũng", ("cx", "cug", "cung")),
    ("với", ("vs", "vơi", "voi")),
)

_EN_TONE_KEY_TO_ID = {"s": 2, "f": 1, "r": 3, "x": 4, "j": 5}
_ASCII_VOWEL_HAT = {"a": "â", "e": "ê", "o": "ô", "u": "ư"}


def simulate_key_insertion(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Error #5: Simulate stuck key / stretched char (`không -> khôong`, `quá -> quáaaa`) or accidental neighbor insert."""
    if len(syllable) < 2:
        return syllable, "none"
    if rng.random() < 0.72:
        # Repeat a vowel or trailing char (1-3 extra copies)
        vowel_idx = [i for i, ch in enumerate(syllable) if ch.lower() in CHAR_TO_VOWEL_TONE]
        pos = rng.choice(vowel_idx) if (vowel_idx and rng.random() < 0.65) else len(syllable) - 1
        ch = syllable[pos]
        # Strip tone on repeated copy ~50% of the time (`khôong` vs `quáaaa`)
        base_ch = strip_all_diacritics(ch) if (pos < len(syllable) - 1 and rng.random() < 0.5) else ch
        reps = rng.choices([1, 2, 3], weights=[0.55, 0.30, 0.15], k=1)[0]
        mutated = syllable[: pos + 1] + (base_ch * reps) + syllable[pos + 1 :]
        return normalize_nfc(mutated), "key_insertion_repeat"
    # Accidental neighboring key hit while pressing a letter (`làm -> làmn`, `học -> họcj`)
    telex_forms = decompose_to_telex(syllable)
    pos = rng.randint(0, len(syllable) - 1)
    base_ascii = strip_all_diacritics(syllable[pos].lower())
    nbrs = QWERTY_NEIGHBORS.get(base_ascii, [])
    if nbrs:
        extra = rng.choice([k for k, d in nbrs if d <= 1.25] or [nbrs[0][0]])
        return normalize_nfc(syllable[: pos + 1] + extra + syllable[pos + 1 :]), "key_insertion_neighbor"
    if telex_forms:
        return telex_forms[0] + telex_forms[0][-1], "key_insertion_repeat"
    return syllable, "none"


def simulate_ime_english_corruption(word: str, rng: random.Random) -> Tuple[str, str]:
    """Error #6: Simulate UniKey/EVKey Vietnamese Telex accidentally mangling an English word.

    Examples: `web -> ưeb`, `code -> côde`, `fix -> fĩ`, `test -> tét`, `server -> sẻver`,
    `google -> gôgle`, `add -> ađ`, `workflow -> ưorkflơ`, `screen -> scrên`.
    """
    low = word.lower()
    if len(low) < 2 or not low.isascii() or not low.isalpha():
        return word, "none"

    cands: List[str] = []
    # 1. 'w' -> 'ư' / 'aw'->'ă' / 'ow'->'ơ' / 'uw'->'ư' (`web -> ưeb`, `workflow -> ưorkflơ`)
    if "w" in low:
        m = low.replace("aw", "ă").replace("ow", "ơ").replace("uw", "ư").replace("w", "ư")
        if m != low:
            cands.append(m)
    # 2. Double-char IME fold: dd->đ, aa->â, ee->ê, oo->ô (`google -> gôgle`, `screen -> scrên`, `add -> ađ`)
    for seq, rep in (("dd", "đ"), ("ee", "ê"), ("oo", "ô"), ("aa", "â")):
        if seq in low:
            cands.append(low.replace(seq, rep, 1))
    # 3. Vowel + Telex tone key s/f/r/x/j eaten onto vowel (`fix -> fĩ`, `test -> tét`, `server -> sẻver`, `push -> púh`)
    for i in range(len(low) - 1):
        if low[i] in "aeiouy" and low[i + 1] in _EN_TONE_KEY_TO_ID:
            tid = _EN_TONE_KEY_TO_ID[low[i + 1]]
            toned = VOWEL_TONE_TABLE.get(low[i], (low[i],) * 6)[tid]
            cands.append(low[:i] + toned + low[i + 2 :])
    # 4. Accidental circumflex/horn on first English vowel (`code -> côde`, `file -> filê`)
    v_pos = [i for i, ch in enumerate(low) if ch in _ASCII_VOWEL_HAT]
    if v_pos and (not cands or rng.random() < 0.25):
        p = rng.choice(v_pos)
        cands.append(low[:p] + _ASCII_VOWEL_HAT[low[p]] + low[p + 1 :])

    if not cands:
        return word, "none"
    picked = rng.choice(cands)
    if word[0].isupper():
        picked = picked[0].upper() + picked[1:]
    return normalize_nfc(picked), "ime_english_mangle"


def simulate_telex_slip(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Corrupt a valid Vietnamese syllable by simulating a realistic Telex + QWERTY slip.

    Returns (corrupted_token, error_subtype).
    """
    telex_forms = decompose_to_telex(syllable)
    if not telex_forms:
        return syllable, "none"

    tx = telex_forms[0]
    if len(tx) < 2:
        return syllable, "none"

    op = rng.choices(
        ["qwerty_sub", "transpose", "drop_modifier", "drop_coda_char", "key_insert", "raw_telex_leak"],
        weights=[0.36, 0.18, 0.12, 0.12, 0.12, 0.10],
        k=1,
    )[0]

    if op == "key_insert":
        return simulate_key_insertion(syllable, rng)

    if op == "qwerty_sub":
        # Prefer corrupting the tone/modifier key or last 2 keys (most realistic Telex slip!)
        indices = list(range(len(tx)))
        weights = [2.5 if tx[i] in "sfrxjw" or i == len(tx) - 1 else 1.0 for i in indices]
        pos = rng.choices(indices, weights=weights, k=1)[0]
        orig_ch = tx[pos]
        nbrs = QWERTY_NEIGHBORS.get(orig_ch, [])
        if nbrs:
            # Bias strongly toward immediate horizontal/vertical neighbors
            top_nbrs = [k for k, d in nbrs if d <= 1.25] or [nbrs[0][0]]
            new_ch = rng.choice(top_nbrs)
            mutated = tx[:pos] + new_ch + tx[pos + 1:]
            # 45% of the time, simulate UniKey/EVKey ON (composing `looif` -> real-word typo `lồi`!)
            if rng.random() < 0.45:
                comp_mut = compose_telex(mutated)
                if comp_mut != syllable and not comp_mut.isascii():
                    return comp_mut, "unikey_composed_sub"
            return mutated, "telex_qwerty_sub"

    if op == "transpose" and len(tx) >= 3:
        pos = rng.randint(0, len(tx) - 2)
        if tx[pos] != tx[pos + 1]:
            mutated = tx[:pos] + tx[pos + 1] + tx[pos] + tx[pos + 2:]
            return mutated, "telex_transposition"

    if op == "drop_modifier":
        mod_positions = [i for i, ch in enumerate(tx) if ch in "wsfrxj"]
        if mod_positions:
            pos = rng.choice(mod_positions)
            mutated = tx[:pos] + tx[pos + 1:]
            if mutated and mutated != syllable:
                return mutated, "telex_omission"

    if op == "drop_coda_char" and len(syllable) >= 3:
        # Simulate dropping final coda/semivowel on composed or raw Telex ('liệu' -> 'liệ' or 'lieej')
        if rng.random() < 0.55 and not syllable[:-1].isascii():
            return syllable[:-1], "truncated_syllable"
        if len(tx) >= 4:
            # Drop the character right before the trailing tone key (e.g. 'lieeuj' -> 'lieej')
            if tx[-1] in "sfrxj":
                return tx[:-2] + tx[-1], "truncated_telex"
            return tx[:-1], "truncated_telex"

    # Fallback: raw uncomposed Telex leaked (e.g., when IME was turned off -> 'bof', 'tieengs')
    if tx != syllable:
        return tx, "raw_telex_ime_off"

    return syllable, "none"


def simulate_missing_diacritic(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Strip all diacritics or only the tone mark from a syllable."""
    stripped = strip_all_diacritics(syllable)
    if stripped != syllable:
        return stripped, "missing_diacritic"
    return syllable, "none"


def simulate_rhyme_coda_error(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Error #10: Simulate Vietnamese rhyme/coda confusions (`n<->ng`, `t<->c`, `ươ<->ư`, `i<->y`)."""
    parsed = parse_syllable(syllable)
    if parsed is None:
        return syllable, "none"
    onset, rhyme, tone_id = parsed
    cands: List[str] = []

    for old_coda, new_coda in REGIONAL_CODA_SWAPS:
        if rhyme.endswith(old_coda) and len(rhyme) > len(old_coda):
            new_rhyme = rhyme[: -len(old_coda)] + new_coda
            cand = normalize_nfc(onset + apply_tone_to_rhyme(new_rhyme, tone_id, onset=onset))
            if cand != syllable and is_valid_vietnamese_syllable(cand):
                cands.append(cand)

    for old_v, new_v in REGIONAL_VOWEL_SWAPS:
        if old_v in rhyme:
            new_rhyme = rhyme.replace(old_v, new_v, 1)
            cand = normalize_nfc(onset + apply_tone_to_rhyme(new_rhyme, tone_id, onset=onset))
            if cand != syllable and is_valid_vietnamese_syllable(cand):
                cands.append(cand)

    if cands:
        return rng.choice(cands), "regional_rhyme_coda"
    return syllable, "none"


def simulate_regional_error(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Simulate common Vietnamese regional mistakes: hỏi/ngã (#8), onset s/x/tr/ch/l/n (#9), rhyme/coda (#10)."""
    parsed = parse_syllable(syllable)
    if parsed is None:
        return syllable, "none"
    onset, rhyme, tone_id = parsed

    r = rng.random()
    # Try tone confusion (hỏi <-> ngã)
    if tone_id in (3, 4) and r < 0.40:
        new_tone = 4 if tone_id == 3 else 3
        mutated = onset + apply_tone_to_rhyme(rhyme, new_tone, onset=onset)
        return normalize_nfc(mutated), "regional_tone"

    # Try rhyme / coda swap (#10: n<->ng, t<->c, ươ<->ư, i<->y)
    if r < 0.72:
        mut_rc, st_rc = simulate_rhyme_coda_error(syllable, rng)
        if mut_rc != syllable:
            return mut_rc, st_rc

    # Try onset confusion (#9: s/x, ch/tr, l/n, d/gi/r)
    if onset in REGIONAL_ONSET_SWAPS:
        new_onset = rng.choice(REGIONAL_ONSET_SWAPS[onset])
        mutated = new_onset + apply_tone_to_rhyme(rhyme, tone_id, onset=new_onset)
        return normalize_nfc(mutated), "regional_onset"

    # Fallback to rhyme/coda if onset didn't apply
    return simulate_rhyme_coda_error(syllable, rng)


def simulate_word_boundary_error(tokens: List[str], rng: random.Random, force_kind: str = "") -> Tuple[List[str], str]:
    """Errors #11 & #12 (Stage 2 Seq2Seq/Causal specialty): glue 2 adjacent words (`đihọc`, `vàahệ`) or split 1 word (`đ ược`)."""
    out = list(tokens)
    if len(out) < 2:
        return out, "none"

    kind = force_kind or rng.choice(["glue", "split"])
    if kind == "glue":
        valid_pairs = [
            i
            for i in range(len(out) - 1)
            if out[i].isalpha() and out[i + 1].isalpha() and len(out[i]) + len(out[i + 1]) <= 12
        ]
        if valid_pairs:
            idx = rng.choice(valid_pairs)
            # 25% of the time duplicate the trailing vowel while gluing (`và hệ -> vàahệ`, matching real VSEC typos)
            glue_mid = out[idx][-1] if (rng.random() < 0.25 and out[idx][-1].lower() in "aeiouyăâêôơư") else ""
            out[idx : idx + 2] = [out[idx] + glue_mid + out[idx + 1]]
            return out, "word_glue"

    if kind == "split" or not force_kind:
        splittable = [i for i, w in enumerate(out) if w.isalpha() and len(w) >= 4 and is_valid_vietnamese_syllable(w.lower())]
        if splittable:
            idx = rng.choice(splittable)
            w = out[idx]
            cut = rng.randint(1, len(w) - 1)
            out[idx : idx + 1] = [w[:cut], w[cut:]]
            return out, "word_split"

    return out, "none"


def inject_compound_teencode_formal(sentence: str, rng: random.Random) -> Tuple[str, bool]:
    """Error #13 (Formal mode only): inject realistic Vietnamese compound teencode + Telex hybrids (`sv`, `đh`, `ddhoc`, `k bt`)."""
    low = normalize_nfc(sentence).lower()
    changed = False
    out = normalize_nfc(sentence)
    hits = [item for item in COMPOUND_TEENCODE_MAP if item[0] in low]
    if not hits:
        return out, False
    rng.shuffle(hits)
    for phrase, variants in hits[: rng.randint(1, min(2, len(hits)))]:
        pos = out.lower().find(phrase)
        if pos == -1:
            continue
        before_ok = (pos == 0) or (not out[pos - 1].isalpha())
        after_pos = pos + len(phrase)
        after_ok = (after_pos == len(out)) or (not out[after_pos].isalpha())
        if not (before_ok and after_ok):
            continue
        rep = rng.choice(variants)
        if out[pos].isupper() and rep:
            rep = rep[0].upper() + rep[1:]
        out = out[:pos] + rep + out[after_pos:]
        changed = True
    return out, changed


def corrupt_for_stage2_v2(
    clean_target: str,
    mode: str,
    rng: random.Random,
    force_profile: str = "",
) -> Tuple[str, str]:
    """Generate rich 14-error-type training/stress noise for Stage 2 v2 (`<casual>` & `<formal>`).

    Profiles cover every previously missing error family:
      - `insertion`     (#5: stuck key / stretched chars `khôong`, `quáaaa`)
      - `ime_english`   (#6: UniKey/EVKey eating English `web->ưeb`, `code->côde`, `fix->fĩ`)
      - `rhyme_coda`    (#10: `n<->ng`, `t<->c`, `ươ<->ư`, `i<->y`)
      - `word_glue`     (#11: `đi học->đihọc`, `và hệ->vàahệ`)
      - `word_split`    (#12: `được->đ ược`, `viên->viê n`)
      - `teencode_mix`  (#13: formal compound teencode + Telex hybrid `sv dh`, `ddhoc`)
      - `mixed_realistic` (combines 1-2 realistic errors from all families, plus ~12% clean identity)
    """
    text = normalize_nfc(clean_target.strip())
    if not text:
        return text, "none"

    profile = force_profile or rng.choices(
        ["mixed_realistic", "word_glue", "word_split", "rhyme_coda", "insertion", "ime_english", "teencode_mix", "clean"],
        weights=[0.26, 0.14, 0.12, 0.14, 0.10, 0.06, 0.12 if mode == "formal" else 0.0, 0.06],
        k=1,
    )[0]
    if profile == "clean":
        return text, "clean"

    if profile == "teencode_mix" and mode == "formal":
        tc_text, changed = inject_compound_teencode_formal(text, rng)
        if changed:
            # Optionally layer 1 light Telex/diacritic slip on another word for true hybrid noise
            toks = tc_text.split()
            for i, w in enumerate(toks):
                if is_valid_vietnamese_syllable(w.lower()) and rng.random() < 0.18:
                    mut, _ = simulate_telex_slip(w.lower(), rng)
                    toks[i] = mut[0].upper() + mut[1:] if w[0].isupper() and mut else mut
            return " ".join(toks), "teencode_mix"
        profile = "mixed_realistic"

    toks = text.split()
    if profile == "ime_english":
        en_idx = [
            i
            for i, w in enumerate(toks)
            if w.isascii() and w.isalpha() and len(w) >= 3 and not is_valid_vietnamese_syllable(w.lower())
        ]
        if en_idx:
            for idx in rng.sample(en_idx, k=min(2, len(en_idx))):
                mut, st = simulate_ime_english_corruption(toks[idx], rng)
                if st != "none":
                    toks[idx] = mut
            return " ".join(toks), "ime_english"
        profile = "insertion"

    if profile == "word_glue":
        out_t, st = simulate_word_boundary_error(toks, rng, force_kind="glue")
        return " ".join(out_t), st

    if profile == "word_split":
        out_t, st = simulate_word_boundary_error(toks, rng, force_kind="split")
        return " ".join(out_t), st

    if profile == "insertion":
        vn_idx = [i for i, w in enumerate(toks) if is_valid_vietnamese_syllable(w.lower()) and len(w) >= 3]
        if vn_idx:
            for idx in rng.sample(vn_idx, k=min(rng.randint(1, 2), len(vn_idx))):
                mut, _ = simulate_key_insertion(toks[idx], rng)
                toks[idx] = mut
            return " ".join(toks), "insertion"
        return text, "none"

    if profile == "rhyme_coda":
        vn_idx = [i for i, w in enumerate(toks) if is_valid_vietnamese_syllable(w.lower()) and len(w) >= 3]
        rng.shuffle(vn_idx)
        edited = 0
        for idx in vn_idx:
            mut, st = simulate_rhyme_coda_error(toks[idx].lower(), rng)
            if st != "none" and mut != toks[idx].lower():
                toks[idx] = mut[0].upper() + mut[1:] if toks[idx][0].isupper() else mut
                edited += 1
                if edited >= 2:
                    break
        return " ".join(toks), ("rhyme_coda" if edited else "none")

    # `mixed_realistic`: combine word-level slips (Telex, insertion, coda, English IME) + occasional boundary error
    for i, w in enumerate(toks):
        low = w.lower()
        if w.isascii() and w.isalpha() and len(w) >= 3 and not is_valid_vietnamese_syllable(low):
            if rng.random() < 0.35:
                mut, st = simulate_ime_english_corruption(w, rng)
                if st != "none":
                    toks[i] = mut
            continue
        if not is_valid_vietnamese_syllable(low):
            continue
        r = rng.random()
        if r < 0.14:
            mut, _ = simulate_telex_slip(low, rng)
            toks[i] = mut[0].upper() + mut[1:] if w[0].isupper() and mut else mut
        elif r < 0.22:
            mut, _ = simulate_regional_error(low, rng)
            toks[i] = mut[0].upper() + mut[1:] if w[0].isupper() and mut else mut
        elif r < 0.28:
            mut, _ = simulate_key_insertion(w, rng)
            toks[i] = mut
    if rng.random() < 0.28:
        toks, _ = simulate_word_boundary_error(toks, rng)
    out_s = " ".join(toks)
    if mode == "formal" and rng.random() < 0.30:
        out_s, _ = inject_compound_teencode_formal(out_s, rng)
    return out_s, "mixed_realistic"
