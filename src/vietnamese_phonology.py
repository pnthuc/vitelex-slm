"""Vietnamese phonological syllable rules, diacritic utilities, and syllable lexicon.

This module provides:
1. Fast diacritic/tone extraction and stripping.
2. Vietnamese phonological syllable validity checks (onset + rhyme + tone rules).
3. A compact frequency-weighted Vietnamese syllable lexicon built from valid
   phonological combinations + high-frequency everyday conversational syllables.
"""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Set, Tuple

# Tone codes:
# 0 = ngang (level), 1 = huyen (f), 2 = sac (s), 3 = hoi (r), 4 = nga (x), 5 = nang (j)
TONE_NAMES = ("ngang", "huyen", "sac", "hoi", "nga", "nang")
TONE_TO_TELEX = {0: "", 1: "f", 2: "s", 3: "r", 4: "x", 5: "j"}
TELEX_TO_TONE = {"": 0, "f": 1, "s": 2, "r": 3, "x": 4, "j": 5}

# Base vowel -> tuple of 6 tone variants (ngang, huyen, sac, hoi, nga, nang)
VOWEL_TONE_TABLE: Dict[str, Tuple[str, ...]] = {
    "a": ("a", "à", "á", "ả", "ã", "ạ"),
    "ă": ("ă", "ằ", "ắ", "ẳ", "ẵ", "ặ"),
    "â": ("â", "ầ", "ấ", "ẩ", "ẫ", "ậ"),
    "e": ("e", "è", "é", "ẻ", "ẽ", "ẹ"),
    "ê": ("ê", "ề", "ế", "ể", "ễ", "ệ"),
    "i": ("i", "ì", "í", "ỉ", "ĩ", "ị"),
    "o": ("o", "ò", "ó", "ỏ", "õ", "ọ"),
    "ô": ("ô", "ồ", "ố", "ổ", "ỗ", "ộ"),
    "ơ": ("ơ", "ờ", "ớ", "ở", "ỡ", "ợ"),
    "u": ("u", "ù", "ú", "ủ", "ũ", "ụ"),
    "ư": ("ư", "ừ", "ứ", "ử", "ữ", "ự"),
    "y": ("y", "ỳ", "ý", "ỷ", "ỹ", "ỵ"),
}

# Reverse lookup: any Vietnamese vowel char -> (base_vowel_with_quality, tone_id)
CHAR_TO_VOWEL_TONE: Dict[str, Tuple[str, int]] = {}
for _base, _variants in VOWEL_TONE_TABLE.items():
    for _tone_id, _ch in enumerate(_variants):
        CHAR_TO_VOWEL_TONE[_ch] = (_base, _tone_id)

# Strip all diacritics (vowel quality + tone + đ -> d)
BASE_TO_ASCII: Dict[str, str] = {
    "a": "a", "ă": "a", "â": "a",
    "e": "e", "ê": "e",
    "i": "i",
    "o": "o", "ô": "o", "ơ": "o",
    "u": "u", "ư": "u",
    "y": "y",
    "đ": "d",
}

ALL_VN_VOWELS: Set[str] = set(CHAR_TO_VOWEL_TONE.keys())

# Valid Vietnamese initial consonants (onsets), ordered longest-first for greedy parsing
VALID_ONSETS: Tuple[str, ...] = (
    "ngh", "ch", "gh", "gi", "kh", "ng", "nh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
    "",
)

# Stop codas can only take sắc (2) or nặng (5) tones in Vietnamese phonology
STOP_CODAS: Set[str] = {"c", "ch", "p", "t"}
VALID_CODAS: Tuple[str, ...] = ("ch", "ng", "nh", "c", "m", "n", "p", "t", "")

# Exhaustive set of valid tone-stripped Vietnamese rhymes (vần chuẩn tiếng Việt)
VALID_RHYMES: Set[str] = {
    # Open vowels & diphthongs/triphthongs
    "a", "ai", "ao", "au", "ay", "âu", "ây",
    "e", "eo", "ê", "êu",
    "i", "ia", "iêu", "iu",
    "o", "oa", "oai", "oao", "oay", "oe", "oeo", "oi",
    "ô", "ôi", "ơ", "ơi",
    "u", "ua", "uây", "uê", "ui", "uôi", "uơ", "uy", "uya", "uyu",
    "ư", "ưa", "ưi", "ươi", "ươu", "ưu",
    "y", "ya", "yêu",
    # With nasal/stop codas
    "ac", "ach", "am", "an", "ang", "anh", "ap", "at",
    "ăc", "ăm", "ăn", "ăng", "ăp", "ăt",
    "âc", "âm", "ân", "âng", "âp", "ât",
    "ec", "em", "en", "eng", "ep", "et",
    "êch", "êm", "ên", "ênh", "êp", "êt",
    "ich", "im", "in", "inh", "ip", "it",
    "iêc", "iêm", "iên", "iêng", "iêp", "iêt",
    "oc", "om", "on", "ong", "op", "ot",
    "oac", "oach", "oam", "oan", "oang", "oanh", "oap", "oat",
    "oăc", "oăm", "oăn", "oăng", "oăt",
    "oec", "oem", "oen", "oet",
    "ôc", "ôm", "ôn", "ông", "ôp", "ôt",
    "ơm", "ơn", "ơp", "ơt",
    "uc", "um", "un", "ung", "up", "ut",
    "uân", "uâng", "uât",
    "uêch", "uên", "uênh", "uêt",
    "uôc", "uôm", "uôn", "uông", "uôt",
    "uych", "uyn", "uynh", "uyp", "uyt", "uyêc", "uyên", "uyêt",
    "ưc", "ưm", "ưn", "ưng", "ưp", "ưt",
    "ươc", "ươm", "ươn", "ương", "ươp", "ươt",
    "yêm", "yên", "yêng", "yêt",
}


_ZERO_WIDTH_RE_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060")


def normalize_nfc(text: str) -> str:
    """Normalize Unicode text to NFC and strip zero-width editor artifacts (e.g. Messenger Lexical `\\u200b`)."""
    for zw in _ZERO_WIDTH_RE_CHARS:
        if zw in text:
            text = text.replace(zw, "")
    return unicodedata.normalize("NFC", text)


def strip_tone_only(word: str) -> Tuple[str, int]:
    """Remove tone mark from a syllable while preserving vowel quality (ă, â, ê, ô, ơ, ư, đ).

    Returns (toneless_syllable, tone_id). Returns tone_id = -1 if multiple tones exist.
    """
    word = normalize_nfc(word.lower())
    out: List[str] = []
    found_tone = 0
    for ch in word:
        if ch in CHAR_TO_VOWEL_TONE:
            base, tone = CHAR_TO_VOWEL_TONE[ch]
            out.append(base)
            if tone != 0:
                if found_tone != 0:
                    return "".join(out), -1
                found_tone = tone
        else:
            out.append(ch)
    return "".join(out), found_tone


def strip_all_diacritics(text: str) -> str:
    """Convert accented Vietnamese text to plain ASCII (e.g., 'tiếng Việt' -> 'tieng Viet')."""
    text = normalize_nfc(text)
    out: List[str] = []
    for ch in text:
        low = ch.lower()
        if low in CHAR_TO_VOWEL_TONE:
            base, _ = CHAR_TO_VOWEL_TONE[low]
            ascii_ch = BASE_TO_ASCII[base]
            out.append(ascii_ch.upper() if ch.isupper() else ascii_ch)
        elif low == "đ":
            out.append("D" if ch.isupper() else "d")
        else:
            out.append(ch)
    return "".join(out)


def apply_tone_to_rhyme(toneless_rhyme: str, tone_id: int, onset: str = "") -> str:
    """Place a Vietnamese tone mark on the canonical nucleus vowel of a rhyme.

    Follows modern standard Vietnamese tone placement rules (e.g. hòa/hoà handled cleanly,
    prioritizing marked vowels ê/ơ/ô/ă/â/ư, then main nucleus before coda).
    """
    if tone_id == 0:
        return toneless_rhyme

    vowel_indices = [i for i, ch in enumerate(toneless_rhyme) if ch in VOWEL_TONE_TABLE]
    if not vowel_indices:
        return toneless_rhyme

    target_idx: int
    if len(vowel_indices) == 1:
        target_idx = vowel_indices[0]
    else:
        # Priority 1: vowels with inherent hat/horn/breve (ê, ơ, ô, ă, â, ư)
        # Note: in 'ươ', tone always goes on 'ơ' (the second one).
        marked = [i for i in vowel_indices if toneless_rhyme[i] in ("ê", "ơ", "ô", "ă", "â", "ư")]
        if "ươ" in toneless_rhyme:
            target_idx = toneless_rhyme.index("ươ") + 1
        elif marked:
            target_idx = marked[-1]
        else:
            has_coda = vowel_indices[-1] < len(toneless_rhyme) - 1
            if len(vowel_indices) == 2:
                pair = toneless_rhyme[vowel_indices[0]] + toneless_rhyme[vowel_indices[1]]
                if has_coda:
                    target_idx = vowel_indices[1]
                elif pair in ("oa", "oe", "uy"):
                    # Modern style: hoà, khoẻ, thuỷ -> second vowel
                    target_idx = vowel_indices[1]
                else:
                    # Open diphthongs like ai, ao, au, ay, eo, ia, iu, oi, ua, ui, ưa -> first vowel
                    target_idx = vowel_indices[0]
            else:
                # Triphthongs like oai, oay, uya, uyu -> middle vowel
                target_idx = vowel_indices[1]

    chars = list(toneless_rhyme)
    chars[target_idx] = VOWEL_TONE_TABLE[chars[target_idx]][tone_id]
    return "".join(chars)


def parse_syllable(word: str) -> Optional[Tuple[str, str, int]]:
    """Parse a word into (onset, toneless_rhyme, tone_id) if valid Vietnamese phonology.

    Returns None if the word violates Vietnamese syllable structure.
    """
    w = normalize_nfc(word.lower())
    if not w or not all(ch.isalpha() for ch in w):
        return None
    # Foreign letters never appear in native Vietnamese syllables
    if any(ch in "fjwz" for ch in w):
        return None

    toneless, tone_id = strip_tone_only(w)
    if tone_id == -1:
        return None

    # Special case: "gì", "gi" (onset 'g' + rhyme 'i', or 'gi' + rhyme 'i' merged)
    if toneless == "gi":
        return ("g", "i", tone_id)

    onset = ""
    rhyme = ""
    for cand_onset in VALID_ONSETS:
        if cand_onset and toneless.startswith(cand_onset):
            rem = toneless[len(cand_onset):]
            # 'gi' + 'a'/'an'/... works; 'gi' + 'ê'/'êng' -> e.g. 'giếng' (gi + iêng collapsed)
            if cand_onset == "gi" and rem and rem[0] in ("ê", "e"):
                cand_rhyme = "i" + rem
                if cand_rhyme in VALID_RHYMES:
                    onset, rhyme = "g", cand_rhyme
                    break
            if rem in VALID_RHYMES:
                onset, rhyme = cand_onset, rem
                break
        elif not cand_onset:
            if toneless in VALID_RHYMES:
                onset, rhyme = "", toneless
                break

    if not rhyme:
        return None

    # Orthographic constraints for c/k, g/gh, ng/ngh
    first_v = rhyme[0]
    front_vowel = first_v in ("e", "ê", "i")
    if onset in ("k", "gh", "ngh") and not (front_vowel or first_v == "y"):
        return None
    if onset in ("c", "g", "ng") and front_vowel:
        # Exception: 'gi' handled above; 'g' + 'i' is valid
        if not (onset == "g" and first_v == "i"):
            return None
    if onset == "qu" and rhyme.startswith(("u", "ư")):
        return None

    # Stop coda tone restriction: syllables ending in c, ch, p, t can ONLY have sac(2) or nang(5)
    coda = ""
    for cand_coda in VALID_CODAS:
        if cand_coda and rhyme.endswith(cand_coda):
            coda = cand_coda
            break
    if coda in STOP_CODAS and tone_id not in (2, 5):
        return None

    return (onset, rhyme, tone_id)


def is_valid_vietnamese_syllable(word: str) -> bool:
    """Return True iff `word` conforms to Vietnamese syllable phonology & orthography."""
    return parse_syllable(word) is not None


# Curated high-frequency conversational & general Vietnamese syllable table
# Used to assign realistic unigram priors (higher weight = more common in daily Vietnamese).
HIGH_FREQ_SYLLABLES: Dict[str, float] = {
    # Pronouns, function words, particles
    "tôi": 9.5, "tao": 8.8, "mình": 9.4, "bạn": 9.3, "mày": 8.7, "anh": 9.5, "chị": 9.2,
    "em": 9.5, "nó": 9.1, "họ": 8.6, "mọi": 9.0, "người": 9.6, "ai": 9.1, "ta": 8.8,
    "không": 10.0, "có": 10.0, "là": 10.0, "và": 9.8, "của": 9.8, "cho": 9.7, "với": 9.6,
    "trong": 9.5, "này": 9.6, "đó": 9.5, "kia": 8.7, "đây": 9.4, "đấy": 8.8, "nào": 9.2,
    "gì": 9.4, "sao": 9.3, "thế": 9.3, "vậy": 9.2, "như": 9.4, "nhưng": 9.4, "mà": 9.6,
    "thì": 9.6, "nếu": 9.2, "vì": 9.2, "nên": 9.3, "hay": 9.3, "hoặc": 8.8, "cũng": 9.5,
    "đã": 9.6, "đang": 9.5, "sẽ": 9.5, "rồi": 9.6, "chưa": 9.4, "mới": 9.3, "vẫn": 9.2,
    "lại": 9.4, "rất": 9.3, "quá": 9.4, "lắm": 9.2, "hơn": 9.2, "nhất": 9.2, "càng": 8.7,
    "chỉ": 9.3, "còn": 9.4, "đều": 9.0, "cả": 9.2, "những": 9.4, "các": 9.4, "một": 9.7,
    "hai": 9.1, "ba": 9.0, "bốn": 8.6, "năm": 9.2, "sáu": 8.5, "bảy": 8.5, "tám": 8.4,
    "chín": 8.4, "mười": 8.6, "trăm": 8.5, "nghìn": 8.4, "triệu": 8.4, "nhiều": 9.4,
    "ít": 8.9, "vài": 8.7, "mấy": 9.0, "bao": 8.8, "nhiêu": 8.8, "tất": 8.7, "toàn": 8.6,
    "nha": 9.0, "nhé": 9.1, "nhỉ": 8.6, "ạ": 9.2, "ơi": 9.1, "à": 8.9, "ừ": 8.7, "ờ": 8.3,
    "ủa": 8.5, "hả": 8.6, "chứ": 8.9, "đâu": 9.2, "luôn": 9.2, "thôi": 9.2, "nhưng": 9.4,
    "được": 9.8, "bị": 9.3, "phải": 9.5, "cần": 9.3, "muốn": 9.4, "thích": 9.2, "yêu": 9.1,
    "ghét": 8.4, "biết": 9.6, "hiểu": 9.2, "nghĩ": 9.2, "thấy": 9.5, "nhìn": 9.0, "nghe": 9.1,
    "nói": 9.5, "hỏi": 9.1, "trả": 8.9, "lời": 9.0, "gọi": 9.0, "nhắn": 8.9, "tin": 9.1,
    "gửi": 8.9, "đọc": 9.0, "viết": 9.0, "gõ": 8.6, "sửa": 8.9, "xóa": 8.5, "lưu": 8.5,
    # Common verbs & daily life
    "đi": 9.7, "về": 9.5, "đến": 9.4, "tới": 9.1, "ra": 9.5, "vào": 9.5, "lên": 9.4,
    "xuống": 9.1, "qua": 9.3, "lại": 9.4, "ở": 9.5, "ngồi": 8.8, "đứng": 8.7, "nằm": 8.6,
    "chạy": 8.9, "bay": 8.5, "làm": 9.7, "học": 9.5, "chơi": 9.2, "ăn": 9.5, "uống": 9.1,
    "ngủ": 9.2, "dậy": 8.9, "tắm": 8.5, "mua": 9.1, "bán": 8.9, "dùng": 9.1, "xài": 8.6,
    "lấy": 9.2, "đưa": 9.0, "mang": 8.8, "cầm": 8.6, "bỏ": 9.0, "để": 9.5, "giữ": 8.8,
    "mở": 9.0, "đóng": 8.8, "bật": 8.6, "tắt": 8.6, "chờ": 8.9, "đợi": 9.0, "tìm": 9.1,
    "kiếm": 8.7, "gặp": 9.0, "giúp": 9.1, "nhờ": 8.8, "xin": 9.0, "cảm": 9.0, "ơn": 9.0,
    "lỗi": 9.1, "quên": 8.9, "nhớ": 9.1, "lo": 8.8, "sợ": 8.8, "vui": 9.1, "buồn": 8.9,
    "mệt": 9.0, "chán": 8.8, "đói": 8.8, "no": 8.5, "khát": 8.2, "đau": 8.8, "ốm": 8.4,
    "khỏe": 8.9, "tốt": 9.3, "xấu": 8.6, "đẹp": 9.2, "xinh": 8.9, "ngon": 9.1, "dở": 8.6,
    "nhanh": 9.1, "chậm": 8.7, "sớm": 8.9, "muộn": 8.8, "trễ": 8.7, "đúng": 9.4, "sai": 9.1,
    "thật": 9.2, "giả": 8.5, "dễ": 9.0, "khó": 9.1, "cao": 9.0, "thấp": 8.6, "to": 8.9,
    "nhỏ": 9.1, "lớn": 9.1, "bé": 8.8, "dài": 8.8, "ngắn": 8.7, "nặng": 8.7, "nhẹ": 8.7,
    "nóng": 8.8, "lạnh": 8.8, "ấm": 8.4, "mát": 8.5, "mới": 9.3, "cũ": 8.7, "sạch": 8.6,
    "bẩn": 8.2, "rẻ": 8.7, "đắt": 8.6, "mắc": 8.5, "giàu": 8.4, "nghèo": 8.4, "khác": 9.2,
    "giống": 9.0, "chung": 8.9, "riêng": 8.8, "bình": 9.0, "thường": 9.1, "đặc": 8.7, "biệt": 8.8,
    "quan": 9.0, "trọng": 8.9, "chính": 9.1, "phụ": 8.6, "xong": 9.3, "hết": 9.2, "đủ": 9.1,
    "thiếu": 8.9, "thừa": 8.4, "thêm": 9.1, "bớt": 8.6, "tăng": 8.8, "giảm": 8.8, "đổi": 8.8,
    "chuyển": 8.8, "chọn": 8.9, "thử": 9.0, "xem": 9.4, "coi": 9.0, "kiểm": 8.8, "tra": 8.8,
    "tính": 9.0, "đếm": 8.3, "chia": 8.7, "ghép": 8.4, "tách": 8.4, "nối": 8.4, "cắt": 8.6,
    "dán": 8.3, "kéo": 8.5, "đẩy": 8.5, "đánh": 8.9, "đập": 8.3, "rơi": 8.5, "vỡ": 8.4,
    "hỏng": 8.5, "hư": 8.4, "chết": 8.8, "sống": 9.0, "sinh": 8.9, "tạo": 8.9, "xây": 8.6,
    "dựng": 8.6, "phát": 9.0, "triển": 8.9, "nghiên": 8.8, "cứu": 8.8, "khoa": 8.8, "học": 9.5,
    # Food, time, places, study, work, tech (very frequent in Vietnamese daily chat!)
    "bò": 9.1, "gà": 9.0, "heo": 8.7, "lợn": 8.5, "cá": 8.9, "tôm": 8.6, "trứng": 8.6,
    "phở": 9.0, "bún": 8.9, "cơm": 9.2, "cháo": 8.4, "mì": 8.8, "bánh": 9.0, "mì": 8.8,
    "trà": 9.0, "sữa": 8.9, "cà": 8.8, "phê": 8.8, "nước": 9.3, "bia": 8.5, "rượu": 8.4,
    "rau": 8.5, "thịt": 8.9, "canh": 8.5, "lẩu": 8.6, "nướng": 8.6, "chiên": 8.4, "xào": 8.4,
    "quán": 8.9, "nhà": 9.5, "phòng": 9.0, "trường": 9.2, "lớp": 9.1, "công": 9.2, "ty": 9.0,
    "việc": 9.4, "bài": 9.3, "tập": 9.1, "thi": 9.0, "điểm": 9.1, "sách": 8.9, "vở": 8.4,
    "bút": 8.3, "máy": 9.2, "điện": 9.1, "thoại": 9.0, "mạng": 9.0, "xe": 9.1, "đường": 9.1,
    "phố": 8.7, "chợ": 8.7, "siêu": 8.6, "thị": 8.7, "bệnh": 8.7, "viện": 8.7, "ngân": 8.6,
    "hàng": 9.1, "tiền": 9.2, "giá": 9.1, "đồng": 9.0, "lương": 8.6, "phí": 8.6, "thuế": 8.3,
    "hôm": 9.4, "nay": 9.5, "qua": 9.3, "mai": 9.2, "mốt": 8.5, "kia": 8.7, "sáng": 9.1,
    "trưa": 8.9, "chiều": 9.0, "tối": 9.2, "đêm": 8.9, "khuya": 8.5, "giờ": 9.3, "phút": 8.9,
    "giây": 8.6, "ngày": 9.5, "tuần": 9.1, "tháng": 9.2, "mùa": 8.6, "lúc": 9.3, "khi": 9.5,
    "sau": 9.4, "trước": 9.4, "giữa": 8.9, "cuối": 9.0, "đầu": 9.3, "bây": 9.0, "vừa": 9.1,
    "mới": 9.3, "lâu": 9.0, "chút": 8.9, "xíu": 8.7, "tí": 8.8, "nữa": 9.3, "nửa": 8.6,
    "bố": 8.9, "ba": 9.0, "mẹ": 9.2, "má": 8.5, "ông": 9.0, "bà": 8.9, "con": 9.4, "cháu": 8.5,
    "vợ": 8.9, "chồng": 8.8, "gia": 9.0, "đình": 9.0, "bạn": 9.3, "bè": 8.6, "thầy": 9.0,
    "cô": 9.1, "sếp": 8.7, "khách": 8.9, "đội": 8.7, "nhóm": 9.0, "bên": 9.1, "ngoài": 9.1,
    "trên": 9.3, "dưới": 9.0, "cạnh": 8.7, "gần": 9.0, "xa": 8.8, "chỗ": 9.1, "nơi": 9.0,
    "đầu": 9.3, "mặt": 9.0, "mắt": 8.9, "tai": 8.6, "mũi": 8.4, "miệng": 8.5, "tay": 9.1,
    "chân": 8.9, "lưng": 8.5, "bụng": 8.6, "tim": 8.8, "tóc": 8.6, "da": 8.6, "áo": 8.9,
    "quần": 8.7, "giày": 8.6, "dép": 8.3, "mũ": 8.3, "nón": 8.3, "túi": 8.5, "kính": 8.5,
    "tiếng": 9.3, "việt": 9.3, "nam": 9.2, "bắc": 8.7, "trung": 9.0, "tây": 8.7, "đông": 8.8,
    "hà": 9.0, "nội": 9.0, "sài": 8.9, "gòn": 8.9, "đà": 8.7, "nẵng": 8.6, "huế": 8.4,
    "văn": 9.0, "bản": 9.1, "ngôn": 8.8, "ngữ": 8.8, "mô": 8.9, "hình": 9.1, "dữ": 8.9,
    "liệu": 8.9, "hệ": 9.0, "thống": 9.0, "chương": 8.8, "trình": 9.0, "phần": 9.1, "mềm": 8.7,
    "chuẩn": 9.0, "hóa": 8.9, "khôi": 8.6, "phục": 8.8, "ngữ": 8.8, "cảnh": 8.9, "câu": 9.2,
    "chữ": 9.0, "từ": 9.4, "âm": 8.8, "tiết": 8.8, "dấu": 8.9, "phím": 8.7, "gõ": 8.6,
    "tốc": 8.7, "độ": 9.0, "chính": 9.1, "xác": 9.0, "tả": 8.7, "cách": 9.2, "dạng": 8.8,
    "kiểu": 9.0, "loại": 8.9, "mức": 8.8, "giải": 8.9, "pháp": 8.9, "phương": 8.9, "án": 8.9,
    "kết": 9.0, "quả": 9.1, "hiệu": 8.9, "suất": 8.7, "vấn": 9.0, "đề": 9.1, "tài": 9.0,
    "mục": 8.9, "tiêu": 8.9, "ý": 9.0, "tưởng": 8.9, "nghĩa": 9.0, "chuyện": 9.1, "điều": 9.1,
    "thứ": 9.1, "lần": 9.1, "cái": 9.4, "chiếc": 8.8, "bức": 8.5, "tấm": 8.5, "quyển": 8.4,
    "cuốn": 8.6, "tờ": 8.5, "bộ": 9.1, "đôi": 8.8, "cặp": 8.6, "món": 8.8, "ly": 8.6, "cốc": 8.5,
    "chén": 8.4, "bát": 8.6, "đĩa": 8.5, "tô": 8.6, "chai": 8.5, "lon": 8.4, "gói": 8.6, "hộp": 8.6,
    "trời": 9.1, "mưa": 8.9, "nắng": 8.8, "gió": 8.7, "mây": 8.5, "biển": 8.7, "núi": 8.6,
    "sông": 8.6, "hồ": 8.7, "cây": 8.9, "hoa": 8.9, "lá": 8.6, "quả": 9.1, "trái": 8.8,
    "chó": 8.7, "mèo": 8.7, "chim": 8.5, "chuột": 8.5, "trâu": 8.3, "ngựa": 8.3, "vịt": 8.4,
    "màu": 8.9, "đỏ": 8.8, "xanh": 8.9, "vàng": 8.8, "trắng": 8.8, "đen": 8.8, "hồng": 8.7,
    "tím": 8.4, "cam": 8.5, "nâu": 8.3, "xám": 8.3, "sáng": 9.1, "tối": 9.2,
    "ngay": 9.2, "liền": 8.7, "tức": 8.6, "luôn": 9.2, "thật": 9.2, "sự": 9.2, "hoàn": 8.9,
    "toàn": 8.6, "chắc": 9.1, "chắn": 8.8, "hình": 9.1, "dường": 8.4, "có": 10.0, "thể": 9.4,
    "bắt": 9.0, "buộc": 8.5, "nên": 9.3, "đừng": 9.0, "chớ": 8.2, "hãy": 8.9, "cứ": 9.1,
    "về": 9.5, "theo": 9.3, "từ": 9.4, "bằng": 9.1, "nhờ": 8.8, "do": 9.1, "bởi": 8.8,
    "tuy": 8.7, "dù": 8.9, "mặc": 8.7, "nhằm": 8.6, "tránh": 8.7, "gây": 8.8, "dẫn": 8.8,
    "tới": 9.1, "mang": 8.8, "đem": 8.7, "làm": 9.7, "cho": 9.7, "khiến": 8.8, "giúp": 9.1,
    "nộp": 8.7, "báo": 9.0, "cáo": 8.8, "họp": 8.8, "lịch": 8.9, "hẹn": 8.7, "nhắc": 8.7,
    "đăng": 8.9, "ký": 8.9, "nhập": 8.9, "xuất": 8.8, "tải": 8.8, "cài": 8.7, "đặt": 9.0,
    "chỉnh": 8.8, "chọn": 8.9, "bấm": 8.7, "nhấn": 8.6, "màn": 8.7, "hình": 9.1, "loa": 8.4,
    "pin": 8.7, "sạc": 8.6, "cắm": 8.4, "rút": 8.5, "kết": 9.0, "nối": 8.4, "lỗi": 9.1,
    "kẹt": 8.5, "tắc": 8.5, "đơ": 8.4, "lag": 8.2, "văng": 8.3, "mất": 9.1, "hết": 9.2,
    "ổn": 8.9, "kệ": 8.6, "thây": 8.0, "vãi": 8.4, "chưởng": 8.1, "xỉu": 8.2, "trời": 9.1,
    "ôi": 8.5, "chao": 8.1, "huhu": 8.3, "haha": 8.5, "hihi": 8.3, "á": 8.6, "ấy": 8.8,
    "thiệt": 8.7, "ghê": 8.6, "đỉnh": 8.6, "xịn": 8.5, "ngầu": 8.4, "cưng": 8.4, "nhạt": 8.3,
    "mặn": 8.3, "cay": 8.5, "ngọt": 8.6, "chua": 8.4, "đắng": 8.4, "béo": 8.4, "gầy": 8.3,
    "mập": 8.4, "ốm": 8.4, "già": 8.6, "trẻ": 8.8, "khôn": 8.4, "ngu": 8.4, "ngáo": 8.2,
    "rảnh": 8.7, "bận": 8.9, "vội": 8.7, "gấp": 8.8, "kịp": 8.8, "trượt": 8.5, "đậu": 8.6,
    "đỗ": 8.6, "rớt": 8.6, "qua": 9.3, "môn": 8.8, "ngành": 8.7, "khoa": 8.8, "viện": 8.7,
    "bữa": 8.8, "chầu": 8.2, "kèo": 8.6, "hủy": 8.6, "dời": 8.4, "chốt": 8.8, "đơn": 8.9,
    "giao": 8.9, "nhận": 9.1, "trả": 8.9, "hoàn": 8.9, "hàng": 9.1, "quà": 8.6, "tặng": 8.7,
    "sinh": 8.9, "nhật": 8.9, "tết": 8.8, "lễ": 8.7, "nghỉ": 8.9, "phép": 8.7, "chơi": 9.2,
    "du": 8.7, "lịch": 8.9, "chụp": 8.8, "ảnh": 9.0, "quay": 8.9, "phim": 8.9, "nhạc": 8.9,
    "hát": 8.7, "múa": 8.3, "vẽ": 8.6, "đá": 8.7, "bóng": 8.8, "bơi": 8.5, "tập": 9.1,
    "yên": 8.7, "tâm": 9.0, "vững": 8.4, "tin": 9.1, "tưởng": 8.9, "ngờ": 8.6, "đoán": 8.6,
    "tự": 9.1, "nhiên": 9.0, "bất": 8.9, "ngờ": 8.6, "may": 8.8, "mắn": 8.6, "xui": 8.4,
    "đen": 8.8, "đỏ": 8.8, "hên": 8.4, "chịu": 8.9, "nổi": 8.8, "đỡ": 8.7, "khổ": 8.7,
    "sướng": 8.6, "đã": 9.6, "phê": 8.5, "mê": 8.7, "nghiện": 8.4, "ghiền": 8.3,
    "trả": 8.9, "góp": 8.6, "vay": 8.4, "mượn": 8.6, "nợ": 8.6, "túi": 8.5, "ví": 8.7,
    "thẻ": 8.7, "mã": 8.8, "số": 9.2, "tên": 9.1, "tuổi": 8.9, "quê": 8.6, "địa": 8.8,
    "chỉ": 9.3, "vị": 8.9, "trí": 8.9, "hướng": 8.9, "bản": 9.1, "đồ": 9.1, "trạm": 8.4,
    "bến": 8.4, "cổng": 8.5, "cửa": 8.9, "tầng": 8.6, "lầu": 8.4, "sân": 8.6, "vườn": 8.5,
    "bàn": 8.9, "ghế": 8.7, "giường": 8.6, "tủ": 8.5, "đèn": 8.7, "quạt": 8.5, "điều": 9.1,
    "hòa": 8.7, "tủ": 8.5, "lạnh": 8.8, "bếp": 8.6, "nồi": 8.4, "chảo": 8.2, "dao": 8.4,
    "kéo": 8.5, "thìa": 8.2, "muỗng": 8.2, "đũa": 8.3, "khăn": 8.4, "giấy": 8.8, "rác": 8.5,
    "nước": 9.3, "ngọt": 8.6, "đá": 8.7, "chanh": 8.5, "đào": 8.5, "vải": 8.4, "xoài": 8.4,
    "dưa": 8.4, "hấu": 8.2, "táo": 8.5, "cam": 8.5, "chuối": 8.4, "nho": 8.3, "dâu": 8.4,
    "bơ": 8.5, "sầu": 8.3, "riêng": 8.8, "mít": 8.3, "ổi": 8.2, "nhãn": 8.3, "chôm": 8.0,
    "mắm": 8.5, "muối": 8.5, "tiêu": 8.9, "ớt": 8.5, "tỏi": 8.4, "hành": 8.9, "gừng": 8.2,
    "sả": 8.2, "mỡ": 8.3, "dầu": 8.7, "xăng": 8.6, "ga": 8.5, "lửa": 8.6, "khói": 8.4,
    "bụi": 8.4, "đất": 8.9, "cát": 8.4, "đá": 8.7, "sắt": 8.4, "thép": 8.3, "vàng": 8.8,
    "bạc": 8.5, "gỗ": 8.5, "nhựa": 8.5, "vải": 8.4, "len": 8.2, "lụa": 8.2,
    "nguyên": 9.0, "nhân": 9.1, "kết": 9.0, "luận": 8.9, "phân": 9.0, "tích": 9.0, "so": 9.0,
    "sánh": 8.8, "đánh": 8.9, "giá": 9.1, "thử": 9.0, "nghiệm": 8.9, "thực": 9.2, "tế": 9.0,
    "ứng": 8.9, "dụng": 9.0, "viên": 8.9, "sinh": 8.9, "giảng": 8.7, "hội": 9.0, "đồng": 9.0,
    "bảo": 9.1, "vệ": 8.9, "luận": 8.9, "khóa": 8.8, "đồ": 9.1, "án": 8.9, "nhóm": 9.0,
    "cá": 8.9, "cơ": 9.0, "sở": 9.0, "lý": 9.0, "thuyết": 8.7, "thuật": 8.9, "toán": 8.9,
    "mạng": 9.0, "nơ": 8.2, "ron": 8.1, "học": 9.5, "sâu": 8.8, "tự": 9.1, "động": 9.0,
    "xử": 9.0, "lý": 9.0, "tốc": 8.7, "độ": 9.0, "nhanh": 9.1, "gọn": 8.6, "nhẹ": 8.7,
    "tiết": 8.8, "kiệm": 8.7, "chi": 8.9, "phí": 8.6, "tối": 9.2, "ưu": 8.9, "hóa": 8.9,
    "hỗ": 8.9, "trợ": 8.9, "gợi": 8.7, "ý": 9.0, "phát": 9.0, "hiện": 9.2, "khắc": 8.6,
    "tự": 9.1, "điện": 9.1, "tử": 8.9, "trực": 8.8, "tuyến": 8.8, "thời": 9.2, "gian": 9.1,
    "rõ": 9.0, "ràng": 8.8, "chi": 8.9, "tiết": 8.8, "đầy": 8.9, "đủ": 9.1, "ngắn": 8.7,
    "gọn": 8.6, "đơn": 8.9, "giản": 8.9, "phức": 8.7, "tạp": 8.7, "hợp": 9.1, "lý": 9.0,
    "bất": 8.9, "tiện": 8.8, "thuận": 8.7, "lợi": 8.9, "hại": 8.5, "nguy": 8.6, "hiểm": 8.6,
    "an": 8.9, "toàn": 8.6, "bảo": 9.1, "mật": 8.7, "riêng": 8.8, "tư": 9.0,
    "chửi": 8.6, "quýnh": 8.2, "uýnh": 7.8, "mắng": 8.3,
    "liệt": 8.2, "muối": 8.6, "tuyệt": 8.9, "luyện": 8.7, "quyền": 8.7, "nghiêng": 8.4,
    "cục": 8.7, "cực": 8.8, "ảo": 8.8, "đụng": 8.7, "dựng": 8.7, "chạm": 8.6, "tạm": 8.8,
    "mẫu": 8.8, "kiến": 8.9, "trúc": 8.7, "lớp": 9.1,
    "nhục": 8.6, "nhã": 8.4, "chuyên": 8.9, "sỉ": 8.2, "phục": 8.8, "tục": 8.5, "gục": 8.4,
    "chủ": 8.9, "hoàng": 8.6, "nội": 9.0, "dung": 8.8, "nguồn": 8.7, "luồng": 8.5,
    "tồn": 8.6, "vốn": 8.7, "tốn": 8.7, "trốn": 8.6, "cẩn": 8.6, "thận": 8.7, "hồn": 8.6,
    "tổ": 8.7, "cổ": 8.6, "đổ": 8.7, "nổ": 8.6, "lỗ": 8.6, "vỗ": 8.3, "thở": 8.6, "chở": 8.6,
    "trưởng": 8.8, "thưởng": 8.7, "hưởng": 8.7, "lượng": 8.8, "tượng": 8.7,
}

# Productive core rhymes used to generate a broader valid Vietnamese syllable inventory
_COMMON_RHYMES_FOR_GENERATION: Tuple[str, ...] = (
    "a", "ai", "ao", "au", "ay", "âu", "ây",
    "ac", "ach", "am", "an", "ang", "anh", "ap", "at",
    "ăc", "ăm", "ăn", "ăng", "ăp", "ăt",
    "âc", "âm", "ân", "âng", "âp", "ât",
    "e", "eo", "em", "en", "ep", "et",
    "ê", "êu", "êch", "êm", "ên", "ênh", "êp", "êt",
    "i", "ia", "iêu", "iu", "ich", "im", "in", "inh", "ip", "it",
    "iêc", "iêm", "iên", "iêng", "iêp", "iêt",
    "o", "oa", "oai", "oay", "oe", "oi",
    "oc", "om", "on", "ong", "op", "ot",
    "oan", "oang", "oanh", "oat",
    "ô", "ôi", "ôc", "ôm", "ôn", "ông", "ôp", "ôt",
    "ơ", "ơi", "ơm", "ơn", "ơp", "ơt",
    "u", "ua", "uê", "ui", "uôi", "uy", "uyên", "uyêt",
    "uc", "um", "un", "ung", "up", "ut", "uân", "uât",
    "uôc", "uôm", "uôn", "uông", "uôt",
    "ư", "ưa", "ưi", "ươi", "ươu", "ưu", "ưc", "ưng", "ưt",
    "ươc", "ươm", "ươn", "ương", "ươp", "ươt",
    "y", "yên", "yêu",
)

_CACHED_LEXICON: Optional[Dict[str, float]] = None


def build_syllable_lexicon(extra_words: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Build a Vietnamese syllable lexicon mapping syllable -> log-frequency prior (1.0 - 10.0).

    Includes ~6,000+ phonologically valid Vietnamese syllables with higher priors for
    curated everyday conversational syllables.
    """
    global _CACHED_LEXICON
    if _CACHED_LEXICON is None:
        lex: Dict[str, float] = {}
        # Generate valid syllables across standard onsets & productive rhymes
        for onset in VALID_ONSETS:
            for rhyme in _COMMON_RHYMES_FOR_GENERATION:
                coda = ""
                for c in VALID_CODAS:
                    if c and rhyme.endswith(c):
                        coda = c
                        break
                tones = (2, 5) if coda in STOP_CODAS else (0, 1, 2, 3, 4, 5)
                for tone_id in tones:
                    # Skip invalid orthographic combinations early
                    first_v = rhyme[0]
                    front = first_v in ("e", "ê", "i")
                    if onset in ("k", "gh", "ngh") and not (front or first_v == "y"):
                        continue
                    if onset in ("c", "g", "ng") and front and not (onset == "g" and first_v == "i"):
                        continue
                    if onset == "qu" and rhyme.startswith(("u", "ư")):
                        continue
                    if onset == "p" and rhyme not in ("a", "in", "ô", "ơ", "u", "e", "o", "i"):
                        continue

                    if onset == "g" and rhyme == "i":
                        syl = "g" + apply_tone_to_rhyme("i", tone_id)
                    elif onset == "gi" and rhyme.startswith("i"):
                        continue
                    else:
                        syl = onset + apply_tone_to_rhyme(rhyme, tone_id, onset=onset)
                    syl = normalize_nfc(syl)
                    # Base prior for phonologically valid but less common syllables
                    lex[syl] = 4.2

        # Overlay curated high-frequency conversational priors
        for syl, score in HIGH_FREQ_SYLLABLES.items():
            lex[normalize_nfc(syl.lower())] = score

        _CACHED_LEXICON = lex

    result = dict(_CACHED_LEXICON)
    if extra_words:
        for k, v in extra_words.items():
            result[normalize_nfc(k.lower())] = v
    return result
