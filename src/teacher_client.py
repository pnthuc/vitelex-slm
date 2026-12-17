"""Production-safe Multi-Key OpenAI-Compatible Client for FIT-AI (Qwen-27B) & ChatGPT.

Strictly follows FIT-AI LLM Services guidelines (https://www.fit.hcmus.edu.vn/llm-services/):
1. Custom `User-Agent` header on every request to avoid campus WAF / Reverse Proxy blocks.
2. Per-key concurrency semaphore (default <= 3 concurrent reqs/key, safely below K2 SV limit of 4).
3. Exponential backoff with jitter on `429 Rate limit exceeded` (never tight-loops retries).
4. Immediate key rotation & retirement on `429 Budget has been exceeded` or `422 Key over 5h budget`.
5. Fixed static system prompt + few-shot prefix to maximize FIT-AI server-side Prefix Caching.
6. Zero external dependencies (Python standard library only); loads secrets exclusively from `.env` / env vars.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def load_dotenv_file(env_path: Path = Path(".env")) -> Dict[str, str]:
    """Minimal zero-dependency `.env` loader (does not overwrite existing OS env vars)."""
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            loaded[k] = v
            os.environ.setdefault(k, v)
    return loaded


@dataclass
class KeySlot:
    key_id: str
    api_key: str
    max_concurrent: int
    semaphore: threading.Semaphore = field(init=False)
    cooldown_until: float = 0.0
    exhausted_reason: Optional[str] = None
    requests_ok: int = 0
    rate_limit_hits: int = 0

    def __post_init__(self) -> None:
        self.semaphore = threading.Semaphore(max(1, self.max_concurrent))

    @property
    def is_available(self) -> bool:
        return self.exhausted_reason is None


class AllKeysExhaustedError(RuntimeError):
    """Raised when every configured API key has hit its daily or 5-hour budget."""


class MultiKeyLLMClient:
    """Thread-safe round-robin OpenAI-compatible client with per-key rate-limit & budget protection."""

    def __init__(
        self,
        api_keys: Sequence[str],
        base_url: str = "https://api-fit.hcmus.edu.vn/v1",
        model: str = "Qwen-27B",
        user_agent: str = "ViTelex-SLM-Research/1.0",
        max_concurrent_per_key: int = 3,
        timeout_sec: float = 90.0,
        max_retries: int = 5,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any], float], Tuple[int, str]]] = None,
    ) -> None:
        clean_keys = [k.strip() for k in api_keys if k and k.strip() and not k.strip().startswith("sk-key")]
        if not clean_keys:
            raise ValueError(
                "Không tìm thấy API key hợp lệ. Hãy sao chép `.env.example` thành `.env` và điền key thật."
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._transport = transport_fn or self._default_http_post

        self.slots: List[KeySlot] = [
            KeySlot(key_id=f"key_{i+1}", api_key=k, max_concurrent=max_concurrent_per_key)
            for i, k in enumerate(clean_keys)
        ]
        self._rr_lock = threading.Lock()
        self._rr_idx = 0

    @classmethod
    def from_env(
        cls,
        provider: str = "fit_ai",
        env_path: Path = Path(".env"),
    ) -> "MultiKeyLLMClient":
        load_dotenv_file(env_path)
        if provider == "openai":
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            return cls(
                api_keys=[key] if key else [],
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                user_agent="ViTelex-SLM-Research/1.0",
                max_concurrent_per_key=4,
            )

        raw_keys = os.environ.get("FIT_AI_API_KEYS", "")
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        return cls(
            api_keys=keys,
            base_url=os.environ.get("FIT_AI_BASE_URL", "https://api-fit.hcmus.edu.vn/v1"),
            model=os.environ.get("FIT_AI_MODEL", "Qwen-27B"),
            user_agent=os.environ.get("FIT_AI_USER_AGENT", "ViTelex-SLM-Research/1.0"),
            max_concurrent_per_key=int(os.environ.get("FIT_AI_MAX_CONCURRENT_PER_KEY", "3")),
        )

    @staticmethod
    def _default_http_post(
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Tuple[int, str]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace") if err.fp else str(err)
            return int(err.code), err_body

    def _pick_slot(self) -> KeySlot:
        """Select next non-exhausted key slot, honoring any active backoff cooldown."""
        while True:
            now = time.monotonic()
            with self._rr_lock:
                available = [s for s in self.slots if s.is_available]
                if not available:
                    reasons = {s.key_id: s.exhausted_reason for s in self.slots}
                    raise AllKeysExhaustedError(f"Tất cả API key đều đã hết hạn mức: {reasons}")

                n = len(self.slots)
                chosen: Optional[KeySlot] = None
                soonest_ready = float("inf")
                for offset in range(n):
                    cand = self.slots[(self._rr_idx + offset) % n]
                    if not cand.is_available:
                        continue
                    if cand.cooldown_until <= now:
                        chosen = cand
                        self._rr_idx = (self._rr_idx + offset + 1) % n
                        break
                    soonest_ready = min(soonest_ready, cand.cooldown_until)

            if chosen is not None:
                return chosen
            sleep_s = max(0.2, min(30.0, soonest_ready - time.monotonic()))
            time.sleep(sleep_s)

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = 0.0,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> Tuple[str, float, Dict[str, Any]]:
        """Execute `/chat/completions` with automatic key rotation and FIT-AI-compliant backoff.

        Returns `(content_text, latency_ms, usage_dict)`.
        """
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        last_err = ""
        for attempt in range(self.max_retries + 1):
            slot = self._pick_slot()
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {slot.api_key}",
                "User-Agent": self.user_agent,
            }

            with slot.semaphore:
                t0 = time.perf_counter()
                try:
                    status, body_text = self._transport(url, headers, payload, self.timeout_sec)
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    backoff = min(30.0, (2.0 ** attempt) + random.uniform(0.2, 1.0))
                    slot.cooldown_until = time.monotonic() + backoff
                    time.sleep(backoff)
                    continue
                latency_ms = (time.perf_counter() - t0) * 1000.0

            if status == 200:
                data = json.loads(body_text)
                content = str(data["choices"][0]["message"]["content"]).strip()
                usage = data.get("usage") or {}
                slot.requests_ok += 1
                return content, latency_ms, usage

            low_body = body_text.lower()
            last_err = f"HTTP {status} ({slot.key_id}): {body_text[:240]}"

            # FIT-AI budget exhaustion -> retire this key immediately, rotate to next key without retrying it
            if status == 429 and "budget has been exceeded" in low_body:
                slot.exhausted_reason = "daily_or_weekly_budget_exceeded"
                continue
            if status == 422 and ("over 5h budget" in low_body or "budget" in low_body):
                slot.exhausted_reason = "5h_window_budget_exceeded"
                continue
            if status in (401, 403):
                slot.exhausted_reason = f"auth_error_{status}"
                continue

            # Transient rate limit (429) or server error (5xx) -> mandatory Exponential Backoff
            if status == 429 or status >= 500:
                slot.rate_limit_hits += 1
                backoff = min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.5, 1.5))
                slot.cooldown_until = time.monotonic() + backoff
                time.sleep(backoff)
                continue

            # Non-retryable client error (e.g. 400 context length / bad request)
            raise RuntimeError(last_err)

        raise RuntimeError(f"Gọi API thất bại sau {self.max_retries} lần thử lại: {last_err}")

    def stats(self) -> List[Dict[str, Any]]:
        return [
            {
                "key_id": s.key_id,
                "available": s.is_available,
                "exhausted_reason": s.exhausted_reason,
                "requests_ok": s.requests_ok,
                "rate_limit_hits": s.rate_limit_hits,
            }
            for s in self.slots
        ]


# ------------------------------------------------------------------------------
# Prefix-Cached System Prompts for Teacher Distillation & Evaluation
# Keep these strings 100% static at message index 0 to maximize FIT-AI Prefix Caching!
# ------------------------------------------------------------------------------
DISTILL_SYSTEM_PROMPT = """Bạn là chuyên gia ngôn ngữ học tiếng Việt phục vụ xây dựng tập dữ liệu nghiên cứu chuẩn hóa văn bản mạng xã hội.
Nhiệm vụ: Với mỗi câu đầu vào trong mảng JSON, hãy tạo đồng thời HAI phiên bản chuẩn:
1. "casual": Khôi phục đúng dấu tiếng Việt và sửa lỗi chính tả/lỗi gõ phím Telex (như bod->bò, dduowck->được, tieengd->tiếng), NHƯNG GIỮ NGUYÊN teencode/viết tắt cố ý phổ biến (t, m, ko, k, dc, đc, mn, mng, bt, ntn, vs, cx, hnay, hqua, r, nha, nhé, ạ, oke...) và GIỮ NGUYÊN 100% từ tiếng Anh kỹ thuật/code-switching (push, code, review, PR, bug, deadline, deploy, model, GPU...), tên riêng, URL, số.
2. "formal": Chuẩn hóa hoàn toàn sang tiếng Việt chuẩn mực (mở rộng cả teencode/viết tắt theo đúng ngữ cảnh: ko->không, dc->được, mn->mọi người, bt->biết/bình thường/bài tập, hok->không/học...), NHƯNG VẪN GIỮ NGUYÊN từ tiếng Anh code-switching, tên riêng, URL, số.

Quy tắc nghiêm ngặt:
- KHÔNG tự thêm, bớt ý hay diễn giải lại câu.
- Nếu gặp từ viết tắt/tiếng lóng không chắc chắn 100% nghĩa (hoặc từ cảm thán/tục tĩu, tên riêng viết tắt): GIỮ NGUYÊN tuyệt đối, KHÔNG tự bịa ra cụm từ khác nghĩa.
- Chuẩn hóa đúng chính tả tiếng Việt chuẩn ở trường "formal" (ví dụ: uk/ừk -> ừ, ko -> không, dc -> được).
- KHÔNG từ chối hay giải thích gì thêm.
- Chỉ trả về DUY NHẤT một mảng JSON hợp lệ có cùng số phần tử và đúng trường "id", "casual", "formal".

Ví dụ đầu vào:
[{"id": 0, "text": "hnay t di an phor bod vs mn"}, {"id": 1, "text": "m co bi ngu ko ma push code loi v"}, {"id": 2, "text": "Chau oi bn la con cua cô ha, a cung hay gui qua cho e do"}]
Ví dụ đầu ra:
[{"id": 0, "casual": "hnay t đi ăn phở bò vs mn", "formal": "hôm nay tôi đi ăn phở bò với mọi người"}, {"id": 1, "casual": "m có bị ngu ko mà push code lỗi v", "formal": "mày có bị ngu không mà push code lỗi vậy"}, {"id": 2, "casual": "Cháu ơi bn là con của cô hả, a cũng hay gửi quà cho e đó", "formal": "Cháu ơi bạn là con của cô hả, anh cũng hay gửi quà cho em đó"}]"""


EVAL_SYSTEM_PROMPT_FORMAL = """Bạn là hệ thống chuẩn hóa và sửa lỗi chính tả văn bản tiếng Việt chính xác cao.
Nhiệm vụ: Chuẩn hóa câu tiếng Việt đầu vào sang tiếng Việt chuẩn có dấu, sửa lỗi chính tả/gõ phím Telex và mở rộng teencode theo đúng ngữ cảnh.
Quy tắc: Giữ nguyên từ tiếng Anh chuyên ngành, tên riêng, số và URL. Không giải thích, chỉ trả về DUY NHẤT câu đã chuẩn hóa."""

EVAL_SYSTEM_PROMPT_CASUAL = """Bạn là hệ thống khôi phục dấu và sửa lỗi gõ phím Telex cho tin nhắn tiếng Việt.
Nhiệm vụ: Khôi phục dấu tiếng Việt và sửa lỗi trượt phím Telex (như bod->bò, dduowck->được), NHƯNG GIỮ NGUYÊN teencode/viết tắt cố ý (t, m, ko, dc, mn, vs, cx, hnay, nha...) và từ tiếng Anh.
Quy tắc: Không giải thích, chỉ trả về DUY NHẤT câu đã khôi phục."""


def parse_json_array_response(raw_text: str) -> List[Dict[str, Any]]:
    """Extract a JSON array robustly even if the model wraps it in markdown fences."""
    s = raw_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Không tìm thấy mảng JSON trong phản hồi: {raw_text[:160]}")
    parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("Phản hồi JSON không phải dạng mảng.")
    return parsed
