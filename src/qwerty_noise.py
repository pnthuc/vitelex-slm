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
        ["qwerty_sub", "transpose", "drop_modifier", "drop_coda_char", "raw_telex_leak"],
        weights=[0.42, 0.20, 0.14, 0.14, 0.10],
        k=1,
    )[0]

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


def simulate_regional_error(syllable: str, rng: random.Random) -> Tuple[str, str]:
    """Simulate common Vietnamese regional spelling mistakes (hỏi/ngã, s/x, ch/tr, l/n)."""
    parsed = parse_syllable(syllable)
    if parsed is None:
        return syllable, "none"
    onset, rhyme, tone_id = parsed

    # Try tone confusion (hỏi <-> ngã)
    if tone_id in (3, 4) and rng.random() < 0.6:
        new_tone = 4 if tone_id == 3 else 3
        mutated = onset + apply_tone_to_rhyme(rhyme, new_tone, onset=onset)
        return normalize_nfc(mutated), "regional_tone"

    # Try onset confusion (s/x, ch/tr, l/n, d/gi/r)
    if onset in REGIONAL_ONSET_SWAPS:
        new_onset = rng.choice(REGIONAL_ONSET_SWAPS[onset])
        mutated = new_onset + apply_tone_to_rhyme(rhyme, tone_id, onset=new_onset)
        return normalize_nfc(mutated), "regional_onset"

    return syllable, "none"
