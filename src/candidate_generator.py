"""Multi-Channel Vietnamese Candidate Generator (Reverse-Telex + QWERTY + Diacritics + Teencode).

Instead of brute-forcing the entire vocabulary per token, this module builds an O(1)
SymSpell-style Delete-1 Index *in Telex keystroke space*, enabling sub-millisecond
candidate generation even for severe Telex finger-slip typos like:
    - 'bod'     -> 'bof'     -> 'bò'     (QWERTY f<->d, dist=1.00)
    - 'dduowck' -> 'dduowcj' -> 'được'   (QWERTY j<->k, dist=1.00)
    - 'tieengd' -> 'tieengs' -> 'tiếng'  (QWERTY s<->d, dist=1.00)
    - 'hcoj'    -> 'hocj'    -> 'học'    (adjacent transposition)
    - 'phor'    -> 'phowr'   -> 'phở'    (dropped Telex 'w')
    - 'nguwfoi' -> 'nguwowif'-> 'người'  (transposed Telex keys)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .qwerty_noise import (
    REGIONAL_ONSET_SWAPS,
    TONE_CONFUSIONS,
    weighted_telex_distance,
)
from .teencode_lexicon import (
    PRESERVED_TEENCODE_TOKENS,
    PROTECTED_CODE_SWITCH_WORDS,
    TEENCODE_LEXICON,
)
from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    apply_tone_to_rhyme,
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    parse_syllable,
    strip_all_diacritics,
)


@dataclass(frozen=True)
class Candidate:
    text: str
    channel: str
    channel_log_prob: float  # log P_err(x | y): higher (closer to 0) is more probable
    edit_cost: float
    explanation: str


def _delete_1_variants(s: str) -> Set[str]:
    """Return all strings formed by deleting 1 character from `s`."""
    if len(s) <= 1:
        return set()
    return {s[:i] + s[i + 1:] for i in range(len(s))}


class VietnameseCandidateGenerator:
    """Fast multi-channel candidate generator for real-time Vietnamese normalization."""

    def __init__(
        self,
        lexicon: Optional[Dict[str, float]] = None,
        enable_reverse_telex: bool = True,
        enable_qwerty_weights: bool = True,
        enable_teencode: bool = True,
    ) -> None:
        self.lexicon: Dict[str, float] = lexicon or build_syllable_lexicon()
        self.enable_reverse_telex = enable_reverse_telex
        self.enable_qwerty_weights = enable_qwerty_weights
        self.enable_teencode = enable_teencode

        # Index 1: ASCII diacritic-stripped -> valid Vietnamese syllables (for missing diacritics)
        self.ascii_index: Dict[str, List[str]] = {}
        # Index 2: Exact Telex string -> valid Vietnamese syllables
        self.telex_exact: Dict[str, List[str]] = {}
        # Index 3: Delete-1 Telex string -> list of (canonical_telex, syllable)
        self.telex_del1: Dict[str, List[Tuple[str, str]]] = {}

        self._build_indices()

    def _build_indices(self) -> None:
        # Sort lexicon by frequency prior descending so high-freq syllables appear first
        ordered = sorted(self.lexicon.items(), key=lambda kv: kv[1], reverse=True)
        for syl, _prior in ordered:
            ascii_key = strip_all_diacritics(syl)
            self.ascii_index.setdefault(ascii_key, []).append(syl)

            if self.enable_reverse_telex:
                telex_forms = decompose_to_telex(syl)
                # Index all canonical & common Telex realizations (typically 1-6 per syllable)
                for tx in telex_forms:
                    self.telex_exact.setdefault(tx, []).append(syl)
                    for d1 in _delete_1_variants(tx):
                        self.telex_del1.setdefault(d1, []).append((tx, syl))

    def is_protected_token(self, token: str) -> bool:
        """Detect tokens that should NOT be corrupted (URLs, numbers, @mentions, code-switch English)."""
        t = token.strip()
        if not t:
            return True
        low = t.lower()
        if low.startswith(("http://", "https://", "www.", "@", "#")):
            return True
        if any(ch.isdigit() for ch in t):
            return True
        if not all(ch.isalpha() or ch == "-" for ch in t):
            return True
        if low in PROTECTED_CODE_SWITCH_WORDS:
            return True
        return False

    def generate(
        self,
        token: str,
        mode: str = "preserve",
        max_candidates: int = 12,
        is_sentence_ascii_noisy: bool = False,
    ) -> List[Candidate]:
        """Generate ranked correction candidates for a single token.

        Args:
            token: Input token (raw surface form).
            mode:
                - 'preserve' (default): KEEP ALL intentional teencode/chat abbreviations as-is
                  ('t'->'t', 'm'->'m', 'ko'->'ko', 'dc'->'dc', 'mn'->'mn', 'bt'->'bt'),
                  while restoring missing diacritics & fixing Telex/QWERTY typos!
                - 'casual': keep chat pronouns/slang ('t', 'm', 'mn', 'oke'), expand other teencode.
                - 'formal': expand all teencode into standard formal Vietnamese.
            max_candidates: Maximum number of candidates to return.
            is_sentence_ascii_noisy: True if surrounding sentence has many unaccented tokens
                  (signals user is typing without diacritics, so allow diacritic restoration
                  even on valid bare syllables like 'hom', 'nay', 'an', 'bo', 'do', 'ngu').
        """
        raw = normalize_nfc(token.strip())
        low = raw.lower()
        if not raw:
            return []

        if self.is_protected_token(raw):
            return [Candidate(raw, "protected", 0.0, 0.0, "protected token (code-switch/entity)")]

        # In `preserve` mode (default), ALL intentional teencode tokens stay untouched!
        if mode == "preserve" and low in PRESERVED_TEENCODE_TOKENS:
            return [Candidate(low, "teencode_preserve", 0.0, 0.0, "preserved teencode (keep as-is)")]

        best_by_text: Dict[str, Candidate] = {}

        def _add(cand: Candidate) -> None:
            prev = best_by_text.get(cand.text)
            if prev is None or cand.channel_log_prob > prev.channel_log_prob:
                best_by_text[cand.text] = cand

        is_valid_vn = is_valid_vietnamese_syllable(low)
        is_known_high_freq = self.lexicon.get(low, 0.0) >= 7.0

        # Channel 0: Identity (keep token as-is)
        if is_valid_vn:
            # High prior to keep already-valid syllables unless strong context/teencode demands change
            keep_lp = -0.10 if is_known_high_freq else -0.45
            _add(Candidate(low, "keep", keep_lp, 0.0, "valid Vietnamese syllable"))
        else:
            # Illegal Vietnamese syllable (e.g. 'bod', 'hcoj', 'dduowck', 'phor') -> low keep prior
            _add(Candidate(low, "keep_oov", -4.8, 3.0, "OOV / invalid Vietnamese phonology"))

        # Channel 1: Teencode & Casual Abbreviation Lexicon (only active in `formal` or `casual` mode)
        if mode != "preserve" and self.enable_teencode and low in TEENCODE_LEXICON:
            entry = TEENCODE_LEXICON[low]
            if mode == "casual" and entry.keep_in_casual:
                # Immediately preserve intentional chat pronouns/slang in casual mode (anti-over-correction!)
                return [
                    Candidate(low, "casual_keep", 0.0, 0.0, f"preserved in casual mode ({entry.category})")
                ]
            else:
                for expansion, prob in entry.expansions:
                    lp = math.log(max(prob, 1e-4)) - 0.15
                    _add(
                        Candidate(
                            expansion,
                            f"teencode_{entry.category}",
                            lp,
                            0.25,
                            f"teencode '{low}' -> '{expansion}' (p={prob:.2f})",
                        )
                    )

        # Channel 2: Direct Telex Composition (user typed raw Telex with IME off: 'bof' -> 'bò', 'tieengs' -> 'tiếng')
        if self.enable_reverse_telex and low.isascii():
            composed = compose_telex(low)
            if composed != low and is_valid_vietnamese_syllable(composed):
                # Very strong signal when the input itself is illegal Vietnamese (e.g. 'bof', 'dduowcj')
                lp = -0.35 if not is_valid_vn else -1.80
                _add(
                    Candidate(
                        composed,
                        "telex_direct",
                        lp,
                        0.30,
                        f"direct Telex composition: '{low}' -> '{composed}'",
                    )
                )

        # Channel 3: Reverse-Telex + 2D QWERTY Edit Search (SymSpell Delete-1 in Telex Space!)
        # Handles: 'bod' -> 'bof' -> 'bò', 'dduowck' -> 'dduowcj' -> 'được', 'hcoj' -> 'hocj' -> 'học', 'phor' -> 'phowr' -> 'phở'
        # Skip heavy Delete-1 Telex search when token is already an exact unaccented syllable in an unaccented sentence (Channel 4 O(1))
        skip_del1_for_ascii = is_sentence_ascii_noisy and low.isascii() and (low in self.ascii_index)
        if self.enable_reverse_telex and not skip_del1_for_ascii and len(low) >= 2 and (not is_valid_vn or not is_known_high_freq):
            # Convert input to Telex space too (in case part of it already had accents, e.g. 'ngưfoi' or ASCII 'bod')
            query_forms: Set[str] = {low}
            if not low.isascii():
                query_forms.add(strip_all_diacritics(low))
                parsed_q = parse_syllable(low)
                if parsed_q:
                    query_forms.update(decompose_to_telex(low)[:1])

            matched_pairs: Set[Tuple[str, str]] = set()
            for q in query_forms:
                if not q.isascii():
                    continue
                # 3a. Exact Telex match
                for syl in self.telex_exact.get(q, []):
                    matched_pairs.add((q, syl))
                # 3b. Query matches a Delete-1 of a target Telex (i.e. 1 omission: 'phor' matches del1('phowr')!)
                for tx, syl in self.telex_del1.get(q, []):
                    matched_pairs.add((tx, syl))
                # 3c. Delete-1 of Query matches Exact Telex (i.e. 1 accidental insertion)
                q_del1 = _delete_1_variants(q)
                for qd in q_del1:
                    for syl in self.telex_exact.get(qd, []):
                        matched_pairs.add((qd, syl))
                    # 3d. Delete-1 of Query matches Delete-1 of Target (1 substitution! e.g. del1('bod')='bo' == del1('bof')!)
                    for tx, syl in self.telex_del1.get(qd, []):
                        matched_pairs.add((tx, syl))
                # 3e. Adjacent transpositions of Query (e.g. 'hcoj' -> 'hocj' -> 'học', 'nguwfoi' -> 'nguwowi'...)
                for i in range(len(q) - 1):
                    if q[i] != q[i + 1]:
                        swapped = q[:i] + q[i + 1] + q[i] + q[i + 2:]
                        for syl in self.telex_exact.get(swapped, []):
                            matched_pairs.add((swapped, syl))
                        for tx, syl in self.telex_del1.get(swapped, []):
                            matched_pairs.add((tx, syl))

            # Score all matched Telex candidates with exact 2D QWERTY weighted distance
            for target_tx, syl in matched_pairs:
                if syl == low or abs(len(low) - len(target_tx)) > 2:
                    continue
                if self.enable_qwerty_weights:
                    dist = weighted_telex_distance(low, target_tx)
                else:
                    # Unweighted ablation mode: uniform edit cost = 1.0 per diff
                    dist = _simple_damerau_levenshtein(low, target_tx)

                if dist <= 1.65:
                    # Combine physical edit likelihood + weak syllable frequency bonus
                    freq_bonus = (self.lexicon.get(syl, 4.2) - 4.2) * 0.08
                    lp = -1.65 * dist + freq_bonus
                    _add(
                        Candidate(
                            syl,
                            "telex_qwerty",
                            lp,
                            dist,
                            f"Telex/QWERTY '{low}' -> '{target_tx}' -> '{syl}' (cost={dist:.2f})",
                        )
                    )

        # Channel 4: Diacritic Restoration (when input is ASCII unaccented, e.g., 'hom' -> 'hôm', 'an' -> 'ăn')
        if low.isascii() and low in self.ascii_index:
            # Always explore diacritic variants if input is invalid/uncommon OR sentence looks unaccented
            should_restore = (not is_valid_vn) or is_sentence_ascii_noisy or (not is_known_high_freq)
            # Also allow restoring high-frequency bare ASCII syllables like 'an'->'ăn', 'di'->'đi', 'hom'->'hôm'
            if should_restore or any(self.lexicon.get(s, 0.0) >= 8.5 for s in self.ascii_index[low] if s != low):
                for syl in self.ascii_index[low]:
                    if syl == low:
                        continue
                    freq = self.lexicon.get(syl, 4.2)
                    if freq < 6.5 and not is_sentence_ascii_noisy and is_valid_vn:
                        continue
                    # Lower penalty when sentence is visibly unaccented
                    base_pen = -0.35 if is_sentence_ascii_noisy else (-0.85 if not is_valid_vn else -1.55)
                    lp = base_pen + (freq - 7.0) * 0.12
                    _add(
                        Candidate(
                            syl,
                            "diacritic_restore",
                            lp,
                            0.40 if is_sentence_ascii_noisy else 0.90,
                            f"diacritic restore '{low}' -> '{syl}'",
                        )
                    )

        # Channel 5: Regional / Phonetic Confusion (hỏi<->ngã, s<->x, ch<->tr, l<->n)
        parsed = parse_syllable(low)
        if parsed is not None:
            onset, rhyme, tone_id = parsed
            # Tone confusion (hỏi <-> ngã)
            for alt_tone in TONE_CONFUSIONS.get(tone_id, []):
                alt = normalize_nfc(onset + apply_tone_to_rhyme(rhyme, alt_tone, onset=onset))
                if alt in self.lexicon and alt != low:
                    _add(
                        Candidate(
                            alt,
                            "regional_tone",
                            -2.10,
                            1.10,
                            f"regional tone confusion '{low}' -> '{alt}'",
                        )
                    )
            # Onset confusion (only consider if candidate is high-frequency)
            for alt_onset in REGIONAL_ONSET_SWAPS.get(onset, []):
                alt = normalize_nfc(alt_onset + apply_tone_to_rhyme(rhyme, tone_id, onset=alt_onset))
                if self.lexicon.get(alt, 0.0) >= 7.5 and alt != low:
                    _add(
                        Candidate(
                            alt,
                            "regional_onset",
                            -2.35,
                            1.20,
                            f"regional onset confusion '{low}' -> '{alt}'",
                        )
                    )

        # Rank by combined channel log-prob + mild unigram prior to keep top-K concise
        ranked = sorted(
            best_by_text.values(),
            key=lambda c: c.channel_log_prob + 0.12 * self.lexicon.get(c.text.split()[0], 4.2),
            reverse=True,
        )
        return ranked[:max_candidates]


def _simple_damerau_levenshtein(a: str, b: str) -> float:
    """Unweighted Damerau-Levenshtein distance (used for ablation study w/o QWERTY weights)."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return float(dp[m][n])
