"""Context-aware Vietnamese Teencode, Casual Slang & Code-Switching Protection Lexicon.

Crucial design principle for daily Vietnamese messaging (casual vs formal mode):
- In `formal` mode: expand teencode/abbreviations ('ko' -> 'không', 'bt' -> 'biết'/'bình thường'/'bài tập',
  'ntn' -> 'như thế nào', 'mn' -> 'mọi người', 't' -> 'tôi').
- In `casual` mode (Grammarly-for-chat): preserve intentional chat shorthand/slang ('t', 'm', 'mn', 'nha',
  'oke', 'vãi') while still correcting *unintentional* typos, Telex slips ('bod' -> 'bò'), and broken tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class TeencodeEntry:
    expansions: Tuple[Tuple[str, float], ...]  # (canonical_phrase, prior_prob)
    category: str  # 'abbrev', 'phonetic', 'pronoun', 'slang_keep'
    keep_in_casual: bool = False


# Curated high-frequency Vietnamese teencode & chat abbreviations
TEENCODE_LEXICON: Dict[str, TeencodeEntry] = {
    # Negation & high-frequency function words
    "ko": TeencodeEntry((("không", 0.98),), "abbrev", keep_in_casual=False),
    "k": TeencodeEntry((("không", 0.96),), "abbrev", keep_in_casual=False),
    "kh": TeencodeEntry((("không", 0.92),), "abbrev", keep_in_casual=False),
    "khg": TeencodeEntry((("không", 0.95),), "abbrev", keep_in_casual=False),
    "khum": TeencodeEntry((("không", 0.95),), "phonetic", keep_in_casual=True),
    "hong": TeencodeEntry((("không", 0.72), ("hỏng", 0.16), ("hồng", 0.12)), "phonetic", keep_in_casual=True),
    "hok": TeencodeEntry((("không", 0.62), ("học", 0.38)), "phonetic", keep_in_casual=False),
    "hk": TeencodeEntry((("không", 0.85), ("học kỳ", 0.15)), "abbrev", keep_in_casual=False),
    "dc": TeencodeEntry((("được", 0.97),), "abbrev", keep_in_casual=False),
    "đc": TeencodeEntry((("được", 0.98),), "abbrev", keep_in_casual=False),
    "đk": TeencodeEntry((("được", 0.65), ("đăng ký", 0.25), ("điều kiện", 0.10)), "abbrev", keep_in_casual=False),
    "dk": TeencodeEntry((("được", 0.55), ("đăng ký", 0.30), ("điều kiện", 0.15)), "abbrev", keep_in_casual=False),
    "đag": TeencodeEntry((("đang", 0.98),), "abbrev", keep_in_casual=False),
    "đg": TeencodeEntry((("đang", 0.75), ("đường", 0.25)), "abbrev", keep_in_casual=False),
    "vs": TeencodeEntry((("với", 0.94),), "abbrev", keep_in_casual=False),
    "v": TeencodeEntry((("vậy", 0.75), ("với", 0.25)), "abbrev", keep_in_casual=False),
    "z": TeencodeEntry((("vậy", 0.95),), "phonetic", keep_in_casual=False),
    "zậy": TeencodeEntry((("vậy", 0.98),), "phonetic", keep_in_casual=False),
    "j": TeencodeEntry((("gì", 0.98),), "phonetic", keep_in_casual=False),
    "ji": TeencodeEntry((("gì", 0.96),), "phonetic", keep_in_casual=False),
    "zì": TeencodeEntry((("gì", 0.96),), "phonetic", keep_in_casual=False),
    "r": TeencodeEntry((("rồi", 0.96),), "abbrev", keep_in_casual=False),
    "rùi": TeencodeEntry((("rồi", 0.96),), "phonetic", keep_in_casual=True),
    "ròi": TeencodeEntry((("rồi", 0.95),), "phonetic", keep_in_casual=False),
    "chx": TeencodeEntry((("chưa", 0.98),), "abbrev", keep_in_casual=False),
    "chs": TeencodeEntry((("chơi", 0.70), ("chưa", 0.30)), "abbrev", keep_in_casual=False),
    "cx": TeencodeEntry((("cũng", 0.98),), "abbrev", keep_in_casual=False),
    "cg": TeencodeEntry((("cũng", 0.92),), "abbrev", keep_in_casual=False),
    "nhg": TeencodeEntry((("nhưng", 0.96),), "abbrev", keep_in_casual=False),
    "nhma": TeencodeEntry((("nhưng mà", 0.98),), "abbrev", keep_in_casual=False),
    "nma": TeencodeEntry((("nhưng mà", 0.98),), "abbrev", keep_in_casual=False),
    "nhw": TeencodeEntry((("như", 0.96),), "phonetic", keep_in_casual=False),
    "ns": TeencodeEntry((("nói", 0.95),), "abbrev", keep_in_casual=False),
    "ng": TeencodeEntry((("người", 0.95),), "abbrev", keep_in_casual=False),
    "ngta": TeencodeEntry((("người ta", 0.98),), "abbrev", keep_in_casual=False),
    "nta": TeencodeEntry((("người ta", 0.96),), "abbrev", keep_in_casual=False),
    "mn": TeencodeEntry((("mọi người", 0.98),), "abbrev", keep_in_casual=True),
    "mng": TeencodeEntry((("mọi người", 0.98),), "abbrev", keep_in_casual=True),
    "ntn": TeencodeEntry((("như thế nào", 0.98),), "abbrev", keep_in_casual=False),
    "sao": TeencodeEntry((("sao", 0.98),), "slang_keep", keep_in_casual=True),
    "s": TeencodeEntry((("sao", 0.85), ("giây", 0.15)), "abbrev", keep_in_casual=False),
    "bh": TeencodeEntry((("bao giờ", 0.55), ("bây giờ", 0.45)), "abbrev", keep_in_casual=False),
    "bjo": TeencodeEntry((("bây giờ", 0.96),), "abbrev", keep_in_casual=False),
    "bgio": TeencodeEntry((("bây giờ", 0.96),), "abbrev", keep_in_casual=False),
    "h": TeencodeEntry((("giờ", 0.92), ("hôm", 0.08)), "abbrev", keep_in_casual=False),
    "hnay": TeencodeEntry((("hôm nay", 0.98),), "abbrev", keep_in_casual=False),
    "hqua": TeencodeEntry((("hôm qua", 0.98),), "abbrev", keep_in_casual=False),
    "hm": TeencodeEntry((("hôm", 0.90),), "abbrev", keep_in_casual=False),
    "trg": TeencodeEntry((("trong", 0.72), ("trường", 0.28)), "abbrev", keep_in_casual=False),
    "lm": TeencodeEntry((("làm", 0.96),), "abbrev", keep_in_casual=False),
    "làm": TeencodeEntry((("làm", 1.0),), "slang_keep", keep_in_casual=True),
    "đag": TeencodeEntry((("đang", 0.98),), "abbrev", keep_in_casual=False),
    "đ": TeencodeEntry((("đi", 0.55), ("đồng", 0.25), ("đó", 0.20)), "abbrev", keep_in_casual=False),

    # Highly context-ambiguous Vietnamese abbreviations (great for NCKH case studies!)
    "bt": TeencodeEntry((("biết", 0.45), ("bình thường", 0.35), ("bài tập", 0.20)), "abbrev", keep_in_casual=False),
    "bít": TeencodeEntry((("biết", 0.98),), "phonetic", keep_in_casual=False),
    "bik": TeencodeEntry((("biết", 0.98),), "phonetic", keep_in_casual=False),
    "bit": TeencodeEntry((("biết", 0.95),), "phonetic", keep_in_casual=False),
    "bth": TeencodeEntry((("bình thường", 0.98),), "abbrev", keep_in_casual=False),
    "bthg": TeencodeEntry((("bình thường", 0.98),), "abbrev", keep_in_casual=False),
    "btvn": TeencodeEntry((("bài tập về nhà", 0.98),), "abbrev", keep_in_casual=False),
    "sd": TeencodeEntry((("sử dụng", 0.95),), "abbrev", keep_in_casual=False),
    "xl": TeencodeEntry((("xin lỗi", 0.75), ("xử lý", 0.25)), "abbrev", keep_in_casual=False),
    "nv": TeencodeEntry((("nhân viên", 0.55), ("nhiệm vụ", 0.30), ("như vậy", 0.15)), "abbrev", keep_in_casual=False),
    "cty": TeencodeEntry((("công ty", 0.98),), "abbrev", keep_in_casual=False),
    "sv": TeencodeEntry((("sinh viên", 0.96),), "abbrev", keep_in_casual=False),
    "gv": TeencodeEntry((("giảng viên", 0.60), ("giáo viên", 0.40)), "abbrev", keep_in_casual=False),
    "đh": TeencodeEntry((("đại học", 0.96),), "abbrev", keep_in_casual=False),
    "đt": TeencodeEntry((("điện thoại", 0.85), ("đối tượng", 0.15)), "abbrev", keep_in_casual=False),
    "dt": TeencodeEntry((("điện thoại", 0.75), ("diện tích", 0.25)), "abbrev", keep_in_casual=False),
    "nt": TeencodeEntry((("nhắn tin", 0.92), ("như thế", 0.08)), "abbrev", keep_in_casual=False),
    "kb": TeencodeEntry((("kết bạn", 0.55), ("không biết", 0.45)), "abbrev", keep_in_casual=False),
    "kbt": TeencodeEntry((("không biết", 0.98),), "abbrev", keep_in_casual=False),
    "koc": TeencodeEntry((("không có", 0.95),), "abbrev", keep_in_casual=False),
    "tg": TeencodeEntry((("thời gian", 0.85), ("tác giả", 0.15)), "abbrev", keep_in_casual=False),
    "tgian": TeencodeEntry((("thời gian", 0.98),), "abbrev", keep_in_casual=False),
    "gd": TeencodeEntry((("gia đình", 0.70), ("giao dịch", 0.30)), "abbrev", keep_in_casual=False),
    "gđ": TeencodeEntry((("gia đình", 0.85), ("giám đốc", 0.15)), "abbrev", keep_in_casual=False),
    "sn": TeencodeEntry((("sinh nhật", 0.90), ("sinh năm", 0.10)), "abbrev", keep_in_casual=False),
    "ny": TeencodeEntry((("người yêu", 0.98),), "abbrev", keep_in_casual=True),
    "ck": TeencodeEntry((("chồng", 0.55), ("chuyển khoản", 0.45)), "abbrev", keep_in_casual=False),
    "vk": TeencodeEntry((("vợ", 0.96),), "abbrev", keep_in_casual=True),
    "cf": TeencodeEntry((("cà phê", 0.96),), "abbrev", keep_in_casual=True),
    "ts": TeencodeEntry((("trà sữa", 0.65), ("tại sao", 0.35)), "abbrev", keep_in_casual=False),
    "tks": TeencodeEntry((("cảm ơn", 0.95),), "abbrev", keep_in_casual=True),
    "thanks": TeencodeEntry((("cảm ơn", 0.95),), "slang_keep", keep_in_casual=True),

    # Casual pronouns (preserved in casual mode, normalized in formal mode)
    "t": TeencodeEntry((("tôi", 0.60), ("tao", 0.35), ("thứ", 0.05)), "pronoun", keep_in_casual=True),
    "m": TeencodeEntry((("mày", 0.72), ("mình", 0.20), ("mà", 0.08)), "pronoun", keep_in_casual=True),
    "mk": TeencodeEntry((("mình", 0.96),), "pronoun", keep_in_casual=False),
    "mik": TeencodeEntry((("mình", 0.98),), "phonetic", keep_in_casual=False),
    "mjk": TeencodeEntry((("mình", 0.98),), "phonetic", keep_in_casual=False),
    "bn": TeencodeEntry((("bạn", 0.85), ("bao nhiêu", 0.15)), "pronoun", keep_in_casual=False),
    "b": TeencodeEntry((("bạn", 0.90),), "pronoun", keep_in_casual=True),
    "ae": TeencodeEntry((("anh em", 0.98),), "pronoun", keep_in_casual=True),
    "ace": TeencodeEntry((("anh chị em", 0.98),), "pronoun", keep_in_casual=True),
    "ad": TeencodeEntry((("quản trị viên", 0.90),), "slang_keep", keep_in_casual=True),
    "e": TeencodeEntry((("em", 0.95),), "pronoun", keep_in_casual=True),
    "a": TeencodeEntry((("anh", 0.95),), "pronoun", keep_in_casual=True),
    "c": TeencodeEntry((("chị", 0.90),), "pronoun", keep_in_casual=True),

    # Phonetic / Gen-Z teencode spellings
    "zui": TeencodeEntry((("vui", 0.98),), "phonetic", keep_in_casual=False),
    "wa": TeencodeEntry((("quá", 0.96),), "phonetic", keep_in_casual=False),
    "wá": TeencodeEntry((("quá", 0.98),), "phonetic", keep_in_casual=False),
    "quáa": TeencodeEntry((("quá", 0.98),), "phonetic", keep_in_casual=False),
    "iu": TeencodeEntry((("yêu", 0.98),), "phonetic", keep_in_casual=False),
    "iêu": TeencodeEntry((("yêu", 0.98),), "phonetic", keep_in_casual=False),
    "đep": TeencodeEntry((("đẹp", 0.98),), "phonetic", keep_in_casual=False),
    "nhìu": TeencodeEntry((("nhiều", 0.98),), "phonetic", keep_in_casual=False),
    "nhiu": TeencodeEntry((("nhiều", 0.65), ("nhiêu", 0.35)), "phonetic", keep_in_casual=False),
    "thui": TeencodeEntry((("thôi", 0.96),), "phonetic", keep_in_casual=True),
    "lun": TeencodeEntry((("luôn", 0.98),), "phonetic", keep_in_casual=False),
    "lunn": TeencodeEntry((("luôn", 0.98),), "phonetic", keep_in_casual=False),
    "bik": TeencodeEntry((("biết", 0.98),), "phonetic", keep_in_casual=False),
    "chiện": TeencodeEntry((("chuyện", 0.98),), "phonetic", keep_in_casual=False),
    "mún": TeencodeEntry((("muốn", 0.98),), "phonetic", keep_in_casual=False),
    "pải": TeencodeEntry((("phải", 0.98),), "phonetic", keep_in_casual=False),
    "hỉu": TeencodeEntry((("hiểu", 0.98),), "phonetic", keep_in_casual=False),
    "bùn": TeencodeEntry((("buồn", 0.98),), "phonetic", keep_in_casual=False),
    "ngủm": TeencodeEntry((("ngủ", 0.90),), "phonetic", keep_in_casual=True),
    "đừg": TeencodeEntry((("đừng", 0.98),), "abbrev", keep_in_casual=False),
    "trog": TeencodeEntry((("trong", 0.98),), "abbrev", keep_in_casual=False),
    "cũg": TeencodeEntry((("cũng", 0.98),), "abbrev", keep_in_casual=False),
    "khôg": TeencodeEntry((("không", 0.98),), "abbrev", keep_in_casual=False),
    "nhữg": TeencodeEntry((("những", 0.98),), "abbrev", keep_in_casual=False),
    "côg": TeencodeEntry((("công", 0.98),), "abbrev", keep_in_casual=False),
    "tưởg": TeencodeEntry((("tưởng", 0.98),), "abbrev", keep_in_casual=False),
    "p": TeencodeEntry((("phải", 0.70), ("phút", 0.30)), "abbrev", keep_in_casual=False),
    "trc": TeencodeEntry((("trước", 0.98),), "abbrev", keep_in_casual=False),
    "sau": TeencodeEntry((("sau", 1.0),), "slang_keep", keep_in_casual=True),
    "tks": TeencodeEntry((("cảm ơn", 0.95),), "abbrev", keep_in_casual=True),
    "oke": TeencodeEntry((("được", 0.50), ("ổn", 0.50)), "slang_keep", keep_in_casual=True),
    "ok": TeencodeEntry((("được", 0.50), ("ổn", 0.50)), "slang_keep", keep_in_casual=True),
    "okela": TeencodeEntry((("được rồi", 0.95),), "slang_keep", keep_in_casual=True),
}

# Common English tech/office/chat code-switching tokens that MUST NOT be over-corrected!
PROTECTED_CODE_SWITCH_WORDS: Set[str] = {
    "ok", "oke", "okay", "okie", "okela", "bye", "hi", "hello", "sorry", "thanks", "pls", "please",
    "code", "coding", "bug", "fix", "push", "pull", "commit", "merge", "branch", "pr", "git", "github",
    "review", "deploy", "build", "run", "test", "debug", "log", "error", "api", "json", "sql", "html",
    "css", "python", "java", "react", "node", "docker", "linux", "windows", "server", "client", "cloud",
    "model", "train", "fine-tune", "finetune", "dataset", "benchmark", "latency", "token", "prompt",
    "slm", "llm", "bert", "phobert", "bamibert", "vit5", "bartpho", "qwen", "gemma", "lora", "onnx",
    "gpu", "cpu", "ram", "vram", "cuda", "ai", "ml", "nlp", "ocr", "tts", "asr",
    "deadline", "meeting", "slide", "report", "file", "folder", "link", "url", "app", "web", "page",
    "mail", "email", "inbox", "ib", "rep", "reply", "check", "update", "feedback", "note", "plan",
    "task", "team", "lead", "leader", "boss", "hr", "kpi", "cv", "intern", "freelance", "remote",
    "pdf", "word", "excel", "ppt", "docs", "drive", "zoom", "meet", "slack", "zalo", "facebook", "fb",
    "tiktok", "youtube", "yt", "insta", "ig", "chat", "mess", "comment", "cmt", "like", "share", "post",
    "story", "reel", "live", "stream", "game", "rank", "solo", "combo", "skin", "vip", "pro", "auto",
    "chill", "flex", "vibe", "stress", "overthinking", "crush", "idol", "bestie", "bro", "sis", "drama",
    "sale", "order", "ship", "freeship", "free", "full", "pass", "fail", "bonus", "voucher", "deal",
    "wifi", "sim", "pin", "sạc", "lag", "grammarly", "telex", "qwerty", "teencode",
}

# Master set of intentional Vietnamese teencode / chat shorthand tokens that MUST BE PRESERVED
# in `preserve` (default chat) mode: e.g. 't' -> 't', 'm' -> 'm', 'ko' -> 'ko', 'dc' -> 'dc', 'mn' -> 'mn'.
PRESERVED_TEENCODE_TOKENS: Set[str] = {
    "t", "m", "mk", "mik", "mjk", "bn", "b", "ae", "ace", "e", "a", "c", "ad",
    "ko", "k", "kh", "khg", "khum", "hok", "hk", "dc", "đc", "đk", "dk",
    "đag", "đg", "vs", "v", "z", "zậy", "j", "ji", "zì", "r", "rùi", "ròi",
    "chx", "chs", "cx", "cg", "nhg", "nhma", "nma", "nhw", "ns", "ng", "ngta", "nta",
    "mn", "mng", "ntn", "s", "bh", "bjo", "bgio", "h", "hnay", "hqua", "hm", "trg", "lm", "đ",
    "bt", "bít", "bik", "bit", "bth", "bthg", "btvn", "sd", "xl", "nv", "cty", "sv", "gv",
    "đh", "đt", "dt", "nt", "kb", "kbt", "koc", "tg", "tgian", "gd", "gđ", "sn",
    "ny", "ck", "vk", "cf", "ts", "tks", "thanks", "oke", "ok", "okela", "okie",
    "zui", "wa", "wá", "quáa", "iu", "iêu", "nhìu", "nhiu", "thui", "lun", "lunn",
    "chiện", "mún", "pải", "hỉu", "bùn", "đừg", "trog", "cũg", "khôg", "nhữg", "côg", "tưởg",
    "p", "trc", "ib", "rep", "cmt", "fb", "yt", "ig", "zalo", "mess", "nx",
}

# Reverse lookup for synthetic data generation: canonical word/phrase -> teencode variants
CANONICAL_TO_TEENCODE: Dict[str, List[str]] = {}
for _tc, _entry in TEENCODE_LEXICON.items():
    if _entry.category == "slang_keep":
        continue
    for _canon, _prob in _entry.expansions:
        if _prob >= 0.35:
            CANONICAL_TO_TEENCODE.setdefault(_canon, []).append(_tc)
