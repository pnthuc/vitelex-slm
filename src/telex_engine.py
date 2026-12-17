"""Bidirectional Vietnamese Telex Engine (Forward IME + Reverse Keystroke Decomposition).

Key insight for Vietnamese SLM Spelling Correction:
    Vietnamese typing errors happen in *Telex keystroke space*, NOT Unicode character space!
    Example:
        Target syllable: 'bò'
        Telex sequence : 'bof'
        Finger slips 'f' -> 'd' (adjacent key on QWERTY): user types 'bod'!
        In Unicode space: 'bod' vs 'bò' looks distant.
        In Telex space  : 'bod' vs 'bof' is a single adjacent-key substitution (dist = 1.0)!

    More real-world examples:
        - 'được'   <-> 'dduowcj' / 'dduocwj'  -> slip j->k -> 'dduowck'
        - 'tiếng'  <-> 'tieengs' / 'tienges'  -> slip s->d -> 'tieengd'
        - 'học'    <-> 'hocj'                 -> swap o<->c -> 'hcoj'
        - 'phở'    <-> 'phowr'                -> drop 'w' -> 'phor'
        - 'người'  <-> 'nguwowif' / 'nguowif' -> swap w<->f -> 'nguwfoi'
"""

from __future__ import annotations

from typing import List, Set

from .vietnamese_phonology import (
    TELEX_TO_TONE,
    TONE_TO_TELEX,
    apply_tone_to_rhyme,
    normalize_nfc,
    parse_syllable,
)

# Reverse mapping for vowel modifiers in Telex
VOWEL_TO_TELEX = {
    "ă": "aw",
    "â": "aa",
    "ê": "ee",
    "ô": "oo",
    "ơ": "ow",
    "ư": "uw",
}

TONE_KEYS = set("sfrxj")


def compose_telex(raw: str) -> str:
    """Convert a raw ASCII Telex keystroke sequence into a composed Vietnamese syllable.

    Supports both inline Telex (e.g., 'tieengs', 'dduowcj', 'nguwowif', 'bof')
    and deferred/end-of-syllable Telex (e.g., 'tiengse', 'dduocwj', 'nguoiwf', 'anhr').
    """
    s = normalize_nfc(raw.lower().strip())
    if not s or not s.isascii():
        return s

    chars = list(s)

    # 1. Extract tone key (scan from right so 's'/'r' at onset like 'sa', 'ra' are preserved)
    tone_id = 0
    # Valid onset 's' or 'r' at index 0 should never be consumed as a tone key!
    # Also 'tr' has 'r' at index 1!
    protected_prefix = 0
    if s.startswith(("tr", "ngh")):
        protected_prefix = 2
    elif s.startswith(("s", "r", "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th")):
        protected_prefix = 1 if s[0] in ("s", "r") else 2

    tone_idx = -1
    for i in range(len(chars) - 1, max(0, protected_prefix) - 1, -1):
        if chars[i] in TONE_KEYS:
            # Ensure there is at least one vowel before this tone key
            if any(c in "aeiouy" for c in chars[:i]):
                tone_id = TELEX_TO_TONE[chars[i]]
                tone_idx = i
                break

    if tone_idx != -1:
        chars.pop(tone_idx)

    work = "".join(chars)

    # 2. Handle 'dd' -> 'đ' (either contiguous 'dd...' or deferred 'd...d')
    if work.startswith("dd"):
        work = "đ" + work[2:]
    elif work.startswith("d") and work.count("d") >= 2:
        # Remove the last 'd' (deferred Telex like 'duowcjd' -> 'được')
        last_d = work.rfind("d")
        work = "đ" + work[1:last_d] + work[last_d + 1:]

    # 3. Handle contiguous double vowels (aa->â, ee->ê, oo->ô)
    work = work.replace("aa", "â").replace("ee", "ê").replace("oo", "ô")

    # 4. Handle deferred double vowels (e.g., 'tienge' -> 'tiêng', 'thange' no, 'toan' no)
    # Only collapse trailing a/e/o if an identical vowel already exists before coda
    for base_v, hat_v in (("a", "â"), ("e", "ê"), ("o", "ô")):
        if len(work) >= 3 and work.endswith(base_v):
            idx = work[:-1].rfind(base_v)
            if idx != -1 and any(c not in "aeiouyâêôăơư" for c in work[idx + 1:-1]):
                work = work[:idx] + hat_v + work[idx + 1:-1]

    # 5. Handle 'w' modifier (uwow -> ươ, uow -> ươ, uo...w -> ươ, aw -> ă, ow -> ơ, uw -> ư)
    if "w" in work:
        # First normalize explicit 'uwow' -> 'ươ'
        work = work.replace("uwow", "ươ")
        # Normalize 'uow' -> 'ươ' (common shortcut in Unikey/EVKey: 'dduowcj' -> 'được', 'nguowif' -> 'người')
        work = work.replace("uow", "ươ")
        # Inline aw, ow, uw
        work = work.replace("aw", "ă").replace("ow", "ơ").replace("uw", "ư")
        # Deferred 'w' after coda (e.g., 'duocw' -> 'dươc', 'nguoiw' -> 'ngươi', 'phow' handled above)
        while "w" in work:
            w_idx = work.find("w")
            prefix = work[:w_idx]
            suffix = work[w_idx + 1:]
            if "uo" in prefix:
                prefix = prefix.replace("uo", "ươ", 1)
            elif "uơ" in prefix:
                prefix = prefix.replace("uơ", "ươ", 1)
            elif "ưo" in prefix:
                prefix = prefix.replace("ưo", "ươ", 1)
            elif "o" in prefix:
                idx = prefix.rfind("o")
                prefix = prefix[:idx] + "ơ" + prefix[idx + 1:]
            elif "u" in prefix:
                idx = prefix.rfind("u")
                prefix = prefix[:idx] + "ư" + prefix[idx + 1:]
            elif "a" in prefix:
                idx = prefix.rfind("a")
                prefix = prefix[:idx] + "ă" + prefix[idx + 1:]
            else:
                # Standalone 'w' -> 'ư' (e.g., 'w' -> 'ư')
                prefix = prefix + "ư"
            work = prefix + suffix

    # 6. Place tone mark onto the canonical nucleus vowel
    if tone_id != 0:
        parsed = parse_syllable(work)
        if parsed is not None:
            onset, rhyme, _ = parsed
            if onset == "g" and rhyme == "i":
                return "g" + apply_tone_to_rhyme("i", tone_id)
            return onset + apply_tone_to_rhyme(rhyme, tone_id, onset=onset)
        # Fallback: place tone on the last vowel group directly
        return apply_tone_to_rhyme(work, tone_id)

    return work


def decompose_to_telex(syllable: str) -> List[str]:
    """Decompose a valid Vietnamese syllable into its canonical & common Telex keystroke sequences.

    Examples:
        'bò'    -> ['bof']
        'được'  -> ['dduowcj', 'dduwowcj', 'dduocwj']
        'tiếng' -> ['tieengs', 'tiengse']
        'người' -> ['nguowif', 'nguwowif', 'nguoiwf']
        'phở'   -> ['phowr', 'phorw']
    """
    parsed = parse_syllable(syllable)
    if parsed is None:
        return []

    onset, rhyme, tone_id = parsed
    tone_key = TONE_TO_TELEX[tone_id]

    # Convert onset ('đ' -> 'dd')
    telex_onset = "dd" if onset == "đ" else onset

    # Special case: 'g' + 'i' -> 'gi'
    if onset == "g" and rhyme == "i":
        base_seq = "gi"
        return [base_seq + tone_key] if tone_key else [base_seq]

    variants: List[str] = []
    seen: Set[str] = set()

    def _add_variant(v: str) -> None:
        if v and v not in seen:
            seen.add(v)
            variants.append(v)

    # Build inline Telex for the rhyme
    def _encode_rhyme_inline(r: str, compact_uo: bool = True) -> str:
        if "ươ" in r:
            if compact_uo:
                return r.replace("ươ", "uow")
            return r.replace("ươ", "uwow")
        out: List[str] = []
        for ch in r:
            out.append(VOWEL_TO_TELEX.get(ch, ch))
        return "".join(out)

    # Priority 1: Inline vowel modifiers + tone at end (most common Unikey/EVKey style: bof, dduowcj, tieengs, phowr)
    r_compact = _encode_rhyme_inline(rhyme, compact_uo=True)
    _add_variant(telex_onset + r_compact + tone_key)

    # Priority 2: Full 'uwow' spelling & common 'ươ' variants (nguwowif, dduwowcj, nguwoif, dduocwj)
    if "ươ" in rhyme:
        r_full = _encode_rhyme_inline(rhyme, compact_uo=False)
        _add_variant(telex_onset + r_full + tone_key)
        # Very common fast-typing 'uwo' -> 'ươ' variant (e.g., 'nguwoif', 'nguwofi')
        r_uwo = rhyme.replace("ươ", "uwo")
        _add_variant(telex_onset + r_uwo + tone_key)
        if tone_key and len(r_uwo) > 3:
            _add_variant(telex_onset + r_uwo[:3] + tone_key + r_uwo[3:])
            _add_variant(telex_onset + r_uwo[:2] + tone_key + r_uwo[2:])
        # Deferred 'w' at end: 'dduocwj', 'dduocjw', 'nguoiwf'
        r_plain = rhyme.replace("ươ", "uo")
        _add_variant(telex_onset + r_plain + "w" + tone_key)
        if tone_key:
            _add_variant(telex_onset + r_plain + tone_key + "w")

    # Priority 3: Deferred single modifier after coda (e.g., 'tiengse', 'phorw')
    for vn_v, tx in VOWEL_TO_TELEX.items():
        if vn_v in rhyme and "ươ" not in rhyme:
            base_v, mod_key = tx[0], tx[1]
            r_plain = rhyme.replace(vn_v, base_v)
            _add_variant(telex_onset + r_plain + mod_key + tone_key)
            if tone_key:
                _add_variant(telex_onset + r_plain + tone_key + mod_key)

    # Priority 4: Tone typed immediately after vowel before coda (e.g., 'bosng' for 'bóng', 'hojc' for 'học')
    if tone_key:
        vowel_pos = [i for i, ch in enumerate(r_compact) if ch in "aeiouy"]
        if vowel_pos and vowel_pos[-1] < len(r_compact) - 1:
            split_at = vowel_pos[-1] + 1
            _add_variant(telex_onset + r_compact[:split_at] + tone_key + r_compact[split_at:])

    return variants
