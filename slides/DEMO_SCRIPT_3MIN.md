# Kịch bản Live Demo 3 Phút — ViTelex-SLM v2 (Bảo vệ Đồ án / Hội nghị)

## Chuẩn bị trước khi bước lên bục (60 giây)
1. Mở terminal tại thư mục dự án và khởi chạy server cục bộ (100% offline, tắt Wi-Fi vẫn chạy bình thường!):
   ```powershell
   python demo/server.py --port 8787
   ```
2. Mở sẵn 2 tab Chrome:
   - **Tab 1:** Bộ slide thuyết trình `slides/vitelex_defense.html` (nhấn `F11` toàn màn hình, điều khiển bằng phím `←` / `→`).
   - **Tab 2:** Web Studio cục bộ `http://127.0.0.1:8787` (mặc định đã chọn `BamiBERT v2 + ViT5-base LoRA v2`).
   - **Tab 3 (tùy chọn):** Một trang web thật (Google / GitHub Issue / Gmail Compose) đã gắn Chrome Extension `ViTelex-SLM v2.0.2`.
3. Gõ 1 câu ấm máy trên Tab 2 trước khi thuyết trình để Stage 2 `ViT5 v2` nạp sẵn vào RAM (tránh 2 giây cold-start trước mặt Hội đồng!).

---

## Luồng demo trực tiếp 3 phút (khi đến Slide 9)

### Phút 0:00 – 0:45 · Fast Path 15 ms & Bảo vệ Code-Switching (`Casual`)
- Chuyển sang Tab 2 (`http://127.0.0.1:8787`), bấm chế độ **`Casual`**.
- Dán câu:
  ```text
  hôm nay tui code Python fix bug xog đi an bún bò ko b ơi
  ```
- **Điểm nhấn cần chỉ vào màn hình:**
  - Chú ý lề phải: **`Tầng 1 · Fast Path` (~15–25 ms thuần CPU)**, không cần gọi Tầng 2!
  - Toàn bộ từ tiếng Anh (`code`, `Python`, `fix bug`) và teencode (`tui`, `ko`, `b`) được **giữ nguyên 100%**, chỉ hiệu đính đúng lỗi chính tả (`xog → xong`, `an → ăn`).

### Phút 0:45 – 1:30 · Chứng minh Control Token (`Casual` → `Formal`)
- Dán câu:
  ```text
  e gui a file report_final.pdf qua https://example.com nha, tks a nhiu
  ```
- Chuyển trực tiếp từ **`Casual`** sang **`Formal`** ngay trên thanh đầu trang:
  - Ở `Casual`: chỉ khôi phục dấu `gui → gửi`, giữ `e`, `a`, `tks`, `nhiu`.
  - Bấm `Formal`: lập tức mở rộng sang **`em gửi anh ... cảm ơn anh nhiều`** trong khi **Span Guard** bảo vệ tuyệt đối `report_final.pdf` và `https://example.com`.

### Phút 1:30 – 2:20 · Kích hoạt Tầng 2 Slow Path (UniKey ăn tiếng Anh + Dính/Tách từ)
- Để ở chế độ **`Formal`**, dán câu chứa 3 nhóm lỗi mà mọi mô hình 1-to-1 bó tay:
  ```text
  Mình mới fĩ bug trên ưeb và đẩy côde lên GitHub, hcoj sinh v iên xem lại Hiếnpháp nha.
  ```
- **Điểm nhấn cần chỉ vào màn hình:**
  - Lề phải tự động chuyển sang **`Tầng 2 · ViT5-base LoRA v2`** (hoặc đổi sang `Qwen3-0.6B LoRA v2` trong mục *Mô hình & Bộ lọc test*).
  - Chỉ vào bản hiệu đính đỏ/xanh (`Lora` serif): sửa sạch **`fĩ → fix`**, **`ưeb → web`**, **`côde → code`**, **`hcoj → học`**, **`v iên → viên`**, **`Hiếnpháp → Hiến pháp`** mà vẫn giữ nguyên `GitHub`!

### Phút 2:20 – 3:00 · Test mù Stress14 & Chrome Extension trực tiếp trên web thật
- Bấm nút **`Thử ngẫu nhiên`** 1–2 lần (lấy ngẫu nhiên từ 700 câu độc lập chưa từng thấy khi train) → chỉ vào dòng **`Đáp án chuẩn · Khớp chuẩn 100%`** bên dưới.
- Chuyển nhanh sang Tab 3 (Gmail / GitHub / Google), gõ `cais nayf lamf dduowcj ko` rồi bấm **`Alt + Q`** (hoặc chuột phải → **`ViTelex: Hiệu đính ô đang gõ`**) → chữ tự sửa ngay tại chỗ + hiện toast thời gian thực.

---

## 3 Câu hỏi Hội đồng hay hỏi nhất & Câu trả lời ngắn gọn
1. **Hỏi: Sao không dùng thẳng GPT / Qwen-27B API cho khỏe?**
   - *Trả lời:* Thực nghiệm mù chứng minh `Qwen-27B` chỉ đạt `69,03%` F0.5 trên VSEC (1.867 ms, Over-Corr 1,85%) và `42,61%` trên ViLexNorm vì hay sửa quá tay; `ViTelex-SLM` đạt **`81,62%` VSEC** và **`79,97%` ở mức `48,8 ms`** (nhanh hơn 38×, chạy 100% offline, không tốn phí API và không rò rỉ dữ liệu người dùng).
2. **Hỏi: Tập dữ liệu tổng hợp có bị học thuộc lòng tập test (data leakage) không?**
   - *Trả lời:* Tuyệt đối không — mọi câu train đều đi qua bộ lọc 3 tầng (khớp chính xác, khớp không dấu, trùng 4-gram Jaccard ≥ 0,50) loại trừ toàn bộ 11.436 câu `ViLexNorm Dev/Test` & `VSEC Test`, ngưỡng `tau = 0,90` chọn thuần trên Dev.
3. **Hỏi: Tại sao cần cả Tầng 1 và Tầng 2 thay vì chạy mỗi Tầng 2?**
   - *Trả lời:* Tầng 1 giải quyết 55,7% câu VSEC chỉ trong `~34 ms` trên CPU, giúp độ trễ trung vị của Cascade giảm **18,8×** (`916 ms → 48,8 ms`) mà vẫn giữ gần trọn F0.5 (`79,97%`) và thậm chí giảm Over-Correction xuống còn `0,09%–0,12%`.
