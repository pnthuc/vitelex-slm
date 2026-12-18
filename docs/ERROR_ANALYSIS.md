# ViTelex-SLM — Phân tích Định tính & Phân loại Lỗi (Error Analysis cho Bài báo)

Tài liệu này trích dẫn **100% ví dụ thực chạy** từ hai tập kiểm thử mù chính thức (`ViLexNorm Test` và `VSEC Test`) cùng các câu thử song ngữ/Telex thực tế, phục vụ trực tiếp mục **Qualitative Analysis & Error Taxonomy** trong bài báo khoa học.

---

## 1. Tại sao ViTelex-SLM vượt xa LLM 27B & Frontier LLM về F0.5 và Over-Correction?

### 1.1. Bảo toàn ngữ cảnh mạng xã hội & từ tiếng Anh code-switching (`ViLexNorm Test`)

| Đầu vào gốc (Blind Test) | Nhãn chuẩn (Gold) | **ViTelex-SLM (ONNX INT8 CPU)** | `Qwen-27B` (Zero-shot API) | `gpt-6-luna` (Codex API) |
| :--- | :--- | :--- | :--- | :--- |
| `các founder có nhận fb ko` | `các founder có nhận fb không` | **`các founder có nhận fb không`** ✅ *(28 ms)* | `Các founder có nhận Facebook không?` ❌ *(sửa hoa, mở rộng `fb`, thêm `?`)* | `Các founder có nhận feedback không?` ❌ *(bịa nghĩa `fb → feedback`)* |
| `Sv đh gia đình chưa cho đi làm:))` | `Sinh viên đại học gia đình chưa cho đi làm:))` | **`Sinh viên đại học gia đình chưa cho đi làm:))`** ✅ | `Sinh viên đại học, gia đình chưa cho đi làm:))` ❌ *(chèn dấu phẩy)* | `Sinh viên đại học, gia đình chưa cho đi làm :))` ❌ *(chèn phẩy + tách `:))`)* |
| `K ngờ workreform vẫn còn sống sau cái vụ antiwork mod và adm phá, cố ý ban sub này sau drama đó thì antiwork đáng bị ban hơn.` | `Không ngờ workreform vẫn còn sống sau cái vụ antiwork mod và adm phá, cố ý ban sub này sau drama đó thì antiwork đáng bị ban hơn.` | **`Soft-Masked ViSoBERT`: Khớp 100%** ✅ *(giữ nguyên `ban`, `sub`, `drama`, `antiwork`)* | Bỏ sót `K → Không` ❌ | Đảo trật tự từ, viết hoa `WorkReform`, sửa `sub → subreddit` ❌ |
| `dang o tieu vuong quoc ma an noi kieu day ha` | `đang ở tiểu vương quốc mà ăn nói kiểu đấy hả` | **`Soft-Masked ViSoBERT`: Khớp 100%** ✅ | Thêm dấu `?` + viết hoa ❌ | Đổi nghĩa `đấy → này` ❌ |

> **Phát hiện chuyên biệt miền (`ViSoBERT` vs `BamiBERT`):** Trên câu Reddit song ngữ chứa từ `ban` (cấm), `Soft-Masked BamiBERT` (pretrain đa miền web/báo chí) có xu hướng sửa `ban → bán/bận`, trong khi `Soft-Masked ViSoBERT` (pretrain mạng xã hội) bảo toàn 100% từ tiếng Anh `ban`, `sub`, `drama`. Ngược lại, trên văn bản chính thống (`VSEC`), `BamiBERT` dẫn trước `+18.22% F0.5`.

### 1.2. Sửa lỗi chính xác từng token (Zero Collateral Edits) trên văn bản chính thống (`VSEC Test`)

| Đầu vào gốc (`VSEC Test`) | Nhãn chuẩn (Gold) | **`Soft-Masked BamiBERT` (ONNX INT8)** | `Qwen-27B` (Zero-shot API) |
| :--- | :--- | :--- | :--- |
| `...cần chú trọng đến yếu tố này để là thỏa mãn, hài lòng các nhóm đối tượng này.` | `...để làm thỏa mãn, hài lòng...` | **Khớp 100%** (`là → làm`, giữ nguyên phần còn lại) ✅ | `...để thỏa mãn, làm hài lòng...` ❌ *(xóa `là`, dịch chuyển sai mệnh đề)* |
| `Từ sơ đồ phản ứng, sản phẩm chính phụ tố chức cho HS nhận xét... quy tắc Mac-côp-nhi-côp.` | `...chính phụ tổ chức cho HS... Mac-côp-nhi-côp.` | **Khớp 100%** (`tố → tổ`, giữ nguyên `HS` và tên riêng `Mac-côp-nhi-côp`) ✅ | Chèn thêm 3 dấu phẩy không yêu cầu ❌ |
| `Khai quát về hệ thống gạt nước rửa kính cho ô tô.` | `Khái quát về hệ thống gạt nước rửa kính cho ô tô.` | **Khớp 100%** (`Khai → Khái`) ✅ | Giữ nguyên `Khai quát` (bỏ sót lỗi) ❌ |
| `Để chứng minh hai cạnh trên vuông góc ta cần chúng minh góc giữa chúng bằng 90 độ.` | `...ta cần chứng minh...` | **Khớp 100%** (`chúng → chứng`) ✅ | Tự ý thêm dấu phẩy sau `vuông góc` ❌ |

---

## 2. Phân loại lỗi (Error Taxonomy) & Chứng minh vai trò của Cascade Router (`tau = 0.90, min_tau = 0.65`)

Phân tích các mẫu mà Stage 1 (Fast Path 1-to-1) chưa khớp nhãn chuẩn cho thấy **4 nhóm lỗi điển hình**, trong đó **3 nhóm đầu được bộ định tuyến độ tự tin (`min_conf < 0.65`) bắt chính xác để đẩy sang Stage 2 Slow Path**:

1. **Nhóm 1 — Teencode biến âm cực đoan & viết tắt đa âm tiết (Out-of-Lexicon Slang):**
   - *Ví dụ (`ViLexNorm Test`):* `Bộ học sjnk dỏi thì phải lun thân thiện còn học sjnk truq bìk thì xấu xa à?`
   - *Gold:* `Bộ học sinh giỏi thì phải luôn thân thiện còn học sinh trung bình thì xấu xa à?`
   - *Chẩn đoán:* `Soft-Masked BamiBERT` trả về `min_conf = 0.1903` (< `0.65`) → **tự động chuyển sang Stage 2 (`Qwen3-0.6B LoRA`)** xử lý sinh chuỗi tự do.
2. **Nhóm 2 — Nhập nhằng đại từ & viết tắt phụ thuộc diễn ngôn (`t`, `m`, `sn`):**
   - *Ví dụ A:* `giống khẩu phần hồi covid của t ha m ha` (`min_conf = 0.551 < 0.65` → chuyển Stage 2). Từ điển tĩnh ưu tiên `t → tôi`, nhưng do đồng xuất hiện với `m (mày)` nên ngữ cảnh yêu cầu `tao ... mày`.
   - *Ví dụ B:* `...tự lấy phần nạc cho m rồi, m cũng k ăn đồ mỡ nè` — tại đây `m` mang nghĩa ngôi thứ nhất (`mình`), không phải `mày`.
3. **Nhóm 3 — Lỗi từ thực phụ thuộc ngữ nghĩa dài & lỗi dính/tách từ (`VSEC Test`):**
   - *Ví dụ A (Real-word collocation):* `Giữ được chỉ số này không giam mà còn tăng thêm cũng được xem là một bức thành công của Ngân hàng.` (`min_conf = 0.3648` → chuyển Stage 2). Gold: `không giảm ... một bước`. Stage 1 chọn cụm phổ biến cục bộ `không gian` và bỏ sót `bức → bước`.
   - *Ví dụ B (Word-boundary / glued tokens):* `aNăng lực rút gọn quá trình lập luận toán học vàahệ thống các phép tính.` (`min_conf = 0.5193` → chuyển Stage 2). Lỗi dính từ (`vàahệ → và hệ`) vượt ngoài phạm vi gán nhãn 1-1 của Stage 1 nhưng được giải mã sinh chuỗi ở Stage 2 (`ViT5-base` / `Qwen3-0.6B`) khôi phục trọn vẹn.
4. **Nhóm 4 — Nhiễu gán nhãn trong tập Benchmark công khai (Upper-bound Ceiling):**
   - *Ví dụ (`ViLexNorm Test`):* Đầu vào `Chăc e nay sn 2005` có nhãn Gold ghi nhầm số năm thành `Chắc em nay sinh năm 2006`; hoặc cùng một câu `...phòng ks 371 ... zị ad`, nhãn Gold mở rộng `ks → khách sạn` nhưng giữ nguyên `ad`. Đây là trần khách quan của đánh giá Exact/F0.5 trên dữ liệu mạng xã hội.

---

## 3. Minh họa điều khiển chế độ `<casual>` vs `<formal>` & bảo vệ Code-Switching thực tế

Kiểm chứng trực tiếp trên `Soft-Masked BamiBERT (ONNX INT8)` cục bộ:

| Đầu vào người dùng gõ | Chế độ `casual` (giữ teencode, sửa phím/dấu) | Chế độ `formal` (chuẩn hóa toàn diện) |
| :--- | :--- | :--- |
| `hôm nay tui code Python fix bug xog đi an bún bò ko b ơi` | `hôm nay tui code Python fix bug xog đi ăn bún bò ko b ơi` | `hôm nay tui code Python fix bug xog đi ăn bún bò không bạn ơi` |
| `cais app nayf chayj muowtj vc, khong bi lag ti nao luon` | `cái app này chạy mượt vc, không bị lag tí nào luôn` | `cái app này chạy mượt vc, không bị lag tí nào luôn` |
| `e gui a file report_final.pdf qua https://example.com nha, tks a nhiu` | `e gửi a file report_final.pdf qua https://example.com nha, tks a nhiu` | `em gửi anh file report_final.pdf qua https://example.com nha, cảm ơn anh nhiều` |
| `chương trình học rất bổ ích, giảng viên giảng dạy nhiệt tình và dễ hiểu.` | *(giữ nguyên 100%, 0 chỉnh sửa)* | *(giữ nguyên 100%, 0 chỉnh sửa)* |

---

## 4. Phân tích v2 trên 14 nhóm lỗi (`Stress14`) & Bổ trợ kiến trúc (`ViT5` vs `Qwen3`)

Đánh giá định tính 14 nhóm lỗi trên tập `Stress14` (`N = 700`) chỉ ra 3 phát hiện thực nghiệm nổi bật giải thích sự chênh lệch giữa kiến trúc Encoder-Decoder chuyên Việt (`ViT5-base v2`) và Causal SLM đa ngôn ngữ (`Qwen3-0.6B / 1.7B v2`):

1. **Lỗi UniKey ăn nhầm tiếng Anh (`06_ime_english`) & Bảo toàn thuật ngữ:**
   - *Ví dụ:* `Bạn rảnh thì giúp tôi prôfread phần methôd trong draft báo cáo` và `Bạn gửi link Figma... xem lại flơ của app để làm video demô`.
   - `ViT5-base v2` (chỉ pretrain tiếng Việt) đạt `70,62%` F0.5 và dễ trượt ở từ tiếng Anh hiếm (`prôfread → push`), trong khi `Qwen3-0.6B v2` đạt **`95,95%`** và **`Qwen3-1.7B Ep2` đạt tuyệt đối `100,00%` (50/50 câu khớp chuẩn, `0,00%` Over-Correction)** nhờ vốn tiền huấn luyện đa ngôn ngữ rộng.
2. **Lỗi ranh giới từ (`11_word_glue`, `12_word_split`) & Kẹt phím (`05_key_insertion`):**
   - *Ví dụ:* `Căn cứ Hiếnpháp... Nghị quyết số 51/2001/QH10;`, `cho sinh v iên nói`, `thuộcc... tuyệệệệt đối`.
   - Stage 1 1-to-1 (`BamiBERT v2`) bất lực trước các phép biến đổi khác số lượng token (`N→N±1`), nhưng khi đẩy sang Stage 2 v2 (`ViT5 v2`, `Qwen3-0.6B v2`, `Qwen3-1.7B v2`), cả 3 đều khôi phục chính xác `Hiến pháp`, `sinh viên`, `thuộc ... tuyệt đối` mà vẫn giữ nguyên vẹn mã văn bản pháp luật `51/2001/QH10;`.
3. **2 lỗi biên vẫn còn khó (hướng mở v3):**
   - *Câu viết hoa từng từ (Title Case) mất dấu toàn bộ (`07_missing_diacritics`):* `Nhat Ban Co Nhieu Cong TY Tap Doan Lon...` dễ kích hoạt cơ chế bảo vệ tên riêng trên cả Stage 1 lẫn `ViT5`, khiến độ chính xác nhóm `#07` thấp nhất trong 14 nhóm (`75,4%–75,6%`).
   - *Ký tự ngoặc kép cong (`“...”`, `…`) trên `ViT5`:* Tokenizer SentencePiece Unigram của `VietAI/vit5-base` ánh xạ ngoặc cong về `<unk>`, đã được khắc phục hoàn toàn ở tầng suy luận `Stage2SLM` bằng bước chuẩn hóa dấu ngoặc cho nhánh `seq2seq`.
