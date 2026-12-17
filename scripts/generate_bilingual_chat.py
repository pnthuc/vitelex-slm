"""Domain 4 Generator: Diverse Vietnamese-English Code-Switching & Everyday Chat Dataset via Qwen-27B.

Generates natural accented chat pairs `{"casual", "formal"}` across 20 varied topics
(IT/dev, university/thesis, office/business, e-commerce, food/cafe, transport/parking, gaming,
design/media, finance/banking, travel, smartphones, gym/health, etc.), strictly enforces
Vietnamese diacritic validity on BOTH `casual` and `formal`, and synthesizes realistic
Telex/QWERTY/missing-diacritic `raw` inputs via `corrupt_for_telex_training`.

Usage:
    python scripts/generate_bilingual_chat.py --target-sentences 2500 --per-call 15 --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_teacher_dataset import (
    _diacritic_word_ratio,
    corrupt_for_telex_training,
    filter_eval_leakage,
    is_valid_teacher_pair,
    load_excluded_eval_sentences,
)
from src.teacher_client import AllKeysExhaustedError, MultiKeyLLMClient, parse_json_array_response
from src.vietnamese_phonology import normalize_nfc

TOPICS: List[Tuple[str, str]] = [
    ("lap_trinh_git", "Lập trình, Git, PR, debug, deploy, server, database, API, frontend/backend"),
    ("ai_nckh", "Học máy, train model, GPU, dataset, benchmark, viết báo cáo NCKH, nộp bài hội nghị"),
    ("dai_hoc_hoc_tap", "Đăng ký tín chỉ, thi cuối kỳ, làm bài tập nhóm, thuyết trình, xin deadline, đồ án"),
    ("van_phong_cong_so", "Họp online, gửi email, file PDF/Excel, review tài liệu, KPI, sprint, report sếp"),
    ("an_uong_cafe", "Rủ nhau đi ăn phở bò, bún bò, uống trà sữa, cà phê, order đồ ăn, đặt bàn, review quán"),
    ("giao_thong_xe_co", "Đỗ xe, gửi xe, đổ xăng, kẹt xe, book Grab, đi xe buýt/metro, sửa xe máy"),
    ("mua_sam_tmdt", "Săn sale Shopee/Lazada, chốt đơn, voucher, freeship, ship COD, hoàn hàng, đánh giá"),
    ("tai_chinh_ngan_hang", "Chuyển khoản, chia tiền ăn, QR code, ví điện tử, đóng tiền trọ, điện nước"),
    ("thiet_ke_media", "Edit video, Figma, UI/UX, banner, Photoshop, render, export file, đăng story/reel"),
    ("game_giai_tri", "Rủ chơi game, leo rank, lag ping, voice chat, xem phim rạp, vé concert, nghe nhạc"),
    ("du_lich_di_choi", "Đặt vé máy bay, book khách sạn, check-in, lịch trình đi Đà Lạt/Vũng Tàu/Hà Nội"),
    ("dien_thoai_laptop", "Mua laptop, RAM, SSD, pin chai, sạc nhanh, màn hình, cài Windows/Linux, WiFi lỗi"),
    ("suc_khoe_the_thao", "Đi gym, đá banh, cầu lông, chạy bộ, ngủ sớm, bị cảm, đi khám, mua thuốc"),
    ("gia_dinh_nha_tro", "Thuê phòng trọ, tìm bạn ở ghép, dọn phòng, nấu ăn, đi siêu thị, đặt hàng online"),
    ("tuyen_dung_thuc_tap", "Viết CV, phỏng vấn intern/fresher, test thuật toán, offer lương, onboarding công ty"),
    ("marketing_content", "Chạy ads, content Facebook/TikTok, SEO, livestream, seeding, booking KOL, analytics"),
    ("tu_van_mua_hang", "Hỏi giá sản phẩm, check size/màu, inbox tư vấn, bảo hành, giao hàng hỏa tốc"),
    ("hen_ho_ban_be", "Chốt kèo cuối tuần, hỏi lịch rảnh, xin lỗi tới trễ, chúc mừng sinh nhật, hỏi thăm"),
    ("tieng_anh_hoc_thuat", "Học IELTS, ôn TOEIC, từ vựng, speaking/writing, dịch tài liệu chuyên ngành"),
    ("ho_tro_ky_thuat", "Lỗi đăng nhập, reset password, cài driver, backup dữ liệu, lỗi mạng, update app"),
]

GEN_SYSTEM_PROMPT = """Bạn là chuyên gia xây dựng dữ liệu NLP tiếng Việt đời thực.
Nhiệm vụ: Sinh các câu tin nhắn tiếng Việt ĐẦY ĐỦ DẤU, TỰ NHIÊN, ĐA DẠNG (dài 7–22 từ) theo chủ đề được yêu cầu, có pha trộn tự nhiên từ tiếng Anh đời thường/chuyên ngành (code-switching) và teencode chat phổ biến của người Việt.

Mỗi phần tử trong mảng JSON đầu ra gồm ĐÚNG 2 trường:
- "casual": Câu chat thân mật ĐẦY ĐỦ DẤU TIẾNG VIỆT (KHÔNG ĐƯỢC viết không dấu!), dùng teencode tự nhiên (t, m, ko, dc, mn, hnay, vs, cx, bt, nha, nhé...) và GIỮ NGUYÊN từ tiếng Anh.
- "formal": Câu tiếng Việt chuẩn mực ĐẦY ĐỦ DẤU (mở rộng toàn bộ teencode sang từ đầy đủ), NHƯNG VẪN GIỮ NGUYÊN 100% các từ tiếng Anh chuyên ngành/code-switching (KHÔNG dịch từ tiếng Anh sang tiếng Việt).

Ví dụ chuẩn:
[
  {"casual": "hnay t mới push code lên github, m rảnh thì review PR giúp t nha", "formal": "Hôm nay tôi mới push code lên GitHub, mày rảnh thì review PR giúp tôi nhé"},
  {"casual": "mn ơi quán phở bò này order qua app có dc freeship ko z", "formal": "Mọi người ơi quán phở bò này order qua app có được freeship không vậy"},
  {"casual": "t bận fix bug server quá ko đi ăn bún bò vs m dc, hẹn hôm khác nhé", "formal": "Tôi bận fix bug server quá không đi ăn bún bò với bạn được, hẹn hôm khác nhé"}
]

Quy tắc bắt buộc:
- Cả "casual" và "formal" BẮT BUỘC phải viết đúng chính tả có dấu tiếng Việt đầy đủ (trừ các từ viết tắt teencode như ko/dc/hnay/mn/vs/cx và từ tiếng Anh).
- Mỗi câu phải khác nhau rõ rệt về nội dung, cấu trúc và tình huống.
- Chỉ trả về DUY NHẤT một mảng JSON hợp lệ, không giải thích."""


def generate_batch(client: MultiKeyLLMClient, topic_key: str, topic_desc: str, batch_idx: int, per_call: int, seed: int) -> List[Dict[str, str]]:
    user_msg = (
        f"Chủ đề: {topic_desc}.\n"
        f"Hãy sinh đúng {per_call} câu tin nhắn hoàn toàn mới, ĐẦY ĐỦ DẤU TIẾNG VIỆT ở cả `casual` và `formal` "
        f"(đợt #{batch_idx + 1}, xen kẽ câu hỏi, nhờ vả, báo tiến độ, than thở, thảo luận nhóm). Chỉ trả về mảng JSON."
    )
    content, _lat, _u = client.chat_completion(
        [{"role": "system", "content": GEN_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        temperature=0.75,
        max_tokens=3000,
    )
    arr = parse_json_array_response(content)
    rng = random.Random(seed + batch_idx * 9973 + hash(topic_key) % 10007)
    out: List[Dict[str, str]] = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        casual = normalize_nfc(str(item.get("casual", "")).strip())
        formal = normalize_nfc(str(item.get("formal", "")).strip())
        if len(casual.split()) < 6 or len(formal.split()) < 6:
            continue
        # Hard diacritic guard: reject any unaccented `casual` or `formal`
        if _diacritic_word_ratio(casual) < 0.30 or _diacritic_word_ratio(formal) < 0.35:
            continue
        raw, _cmode = corrupt_for_telex_training(casual, rng)
        if is_valid_teacher_pair(raw, casual, formal):
            sid = hashlib.md5(f"{casual.lower()}||{formal.lower()}".encode("utf-8")).hexdigest()[:12]
            out.append({"id": f"bi_{sid}", "topic": topic_key, "raw": raw, "casual": casual, "formal": formal})
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Generate diverse Vietnamese-English code-switching chat dataset")
    parser.add_argument("--out", type=Path, default=Path("data/distilled/bilingual_chat.jsonl"))
    parser.add_argument("--target-sentences", type=int, default=2500)
    parser.add_argument("--per-call", type=int, default=15)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", choices=["fit_ai", "openai"], default="fit_ai")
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: Set[str] = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen_ids.add(json.loads(line)["id"])
    print(f"[Bilingual Gen] Hiện có {len(seen_ids):,} / mục tiêu {args.target_sentences:,} câu trong {args.out}", flush=True)
    if len(seen_ids) >= args.target_sentences:
        return

    excluded = load_excluded_eval_sentences(args.exclude_eval)
    client = MultiKeyLLMClient.from_env(provider=args.provider)
    max_workers = min(args.workers, sum(s.max_concurrent for s in client.slots))

    needed = args.target_sentences - len(seen_ids)
    num_calls = max(1, (needed + args.per_call - 1) // args.per_call + 4)
    tasks = [(TOPICS[i % len(TOPICS)][0], TOPICS[i % len(TOPICS)][1], i // len(TOPICS)) for i in range(num_calls)]

    added = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex, args.out.open("a", encoding="utf-8") as f:
        futs = [ex.submit(generate_batch, client, tk, td, bi, args.per_call, args.seed) for tk, td, bi in tasks]
        for fut in as_completed(futs):
            try:
                rows = fut.result()
            except AllKeysExhaustedError as e:
                print(f"[Dừng an toàn] {e}", flush=True)
                for pf in futs:
                    pf.cancel()
                break
            except Exception as err:
                print(f"  [Bỏ qua batch lỗi] {err}", flush=True)
                continue

            raw_texts = [r["formal"] for r in rows]
            kept_set = set(filter_eval_leakage(raw_texts, excluded)[0])
            for r in rows:
                if r["id"] not in seen_ids and r["formal"] in kept_set:
                    seen_ids.add(r["id"])
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    added += 1
                    if len(seen_ids) >= args.target_sentences:
                        break
            f.flush()
            if added % 150 < args.per_call:
                print(f"  [Tiến độ] Tổng {len(seen_ids):,}/{args.target_sentences:,} câu | {client.stats()}", flush=True)
            if len(seen_ids) >= args.target_sentences:
                for pf in futs:
                    pf.cancel()
                break

    print(f"[Hoàn tất] Đã sinh thêm {added:,} câu (tổng {len(seen_ids):,}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
