# ViTelex-SLM — Báo Cáo Tổng Hợp Thực Nghiệm (Phase 1: Research-First Clean Pipeline)

Tài liệu này tổng hợp toàn bộ số liệu thực nghiệm **thực chạy 100%, 0% rò rỉ dữ liệu, 0% bigram đánh giá viết tay**, sẵn sàng trích dẫn trực tiếp vào bài báo hội nghị (`VLSP`, `KSE`, `RIVF`, `SOICT`, `PACLIC`, `W-NUT`).

---

## 1. Bộ dữ liệu huấn luyện 4 miền & Kiểm soát 0% rò rỉ (PP 5 + PP 6)

Mọi câu huấn luyện đều đã qua bộ lọc 3 tầng (khớp chính xác, khớp không dấu, và trùng 4-gram $\ge 50\%$) loại trừ hoàn toàn các tập đánh giá mù (`ViLexNorm Dev` 1.050, `ViLexNorm Test` 1.045, `VSEC Test` 9.341 — tổng 11.436 câu benchmark).

| Miền dữ liệu | Nguồn | Câu gốc sạch | Vai trò |
| :--- | :--- | :---: | :--- |
| **1A. Mạng xã hội chuẩn vàng** | `ViLexNorm train` (người gán nhãn) | 8.259 | Chỉ đưa vào `<formal>` cho Stage 2 (không làm nhiễm `<casual>`) |
| **1B. Mạng xã hội chưng cất** | `ViCTSD` + `ViHSD` (lọc sạch toxic) → `Qwen-27B` | 4.223 | Chưng cất song chế độ `<casual>` + `<formal>` |
| **2. Giáo dục / Đại học** | `UIT-VSFC` (`train` + `valid`) | 11.201 | Nhận xét sinh viên thực tế (giữ nguyên `test` ở ngoài) |
| **3. Web / Báo chí chính thống** | `FineWeb-2 (vie_Latn)` | 24.929 | Đa chủ đề, giàu tên riêng & chính tả chuẩn (tối ưu cho `VSEC`) |
| **4. Chat song ngữ Việt–Anh** | `Qwen-27B` (20 chủ đề, lọc ép dấu $\ge 30\%$) | 2.441 | Bảo vệ 100% từ tiếng Anh code-switching + nhiễu Telex/QWERTY |
| **Tổng cộng** | **4 miền cân bằng (0% overlap eval)** | **51.053** | **Stage 1:** 51.051 train / 2.120 dev · **Stage 2:** 104.419 train / 4.351 dev |

---

## 2. Bảng 1 — Main Results trên 2 tập Blind Test chính thức

### 2.1. Tập mù `ViLexNorm Test` (`N = 1.045`, `mode = formal`)

| Nhóm | Hệ thống | Kích thước / Nền tảng | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50 / P95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Trivial* | Leave-As-Is | — | 100,00% | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% | 0% | 0,0 / 0,0 |
| *Public SLM* | `bmd1905/vietnamese-correction-v2` | 400M BARTpho (GPU) | 10,18% | 12,84% | 10,62% | -42,09% | 0,38% | 12,99% | 100% | 261,4 / 619,8 |
| *Public SLM* | `nrl-ai/vn-spell-correction-small` | 140M BARTpho (GPU) | 22,19% | 22,64% | 22,27% | -12,31% | 9,19% | 7,98% | 100% | 127,6 / 323,9 |
| *Zero-Shot LLM* | `gpt-6-luna` (Codex) | Frontier LLM (API) | 36,44% | 51,35% | 38,68% | 12,31% | 9,76% | 12,85% | 100% | 5.152 / 8.852 |
| *Zero-Shot LLM* | `Qwen-27B` *(Teacher LLM)* | 27B (API) | 42,03% | 45,10% | 42,61% | 20,69% | 26,12% | 7,05% | 100% | 907 / 2.315 |
| *Non-Neural* | `Stage1-Stat` (Corpus Bigram, 74K) | Statistical (CPU) | 60,73% | 51,63% | 58,66% | 44,43% | 34,45% | 2,24% | 0% | 7,4 / 28,3 |
| *Ours — Stage 1* | `Dual-Head BamiBERT` (PP 3) | 158 MB ONNX INT8 (CPU) | 76,03% | 56,08% | 70,98% | 55,44% | 42,97% | 0,57% | 0% | 12,0 / 132,8 |
| *Ours — Stage 1* | `Soft-Masked BamiBERT` (PP 2) | 168 MB ONNX INT8 (CPU) | 76,60% | 56,59% | 71,54% | 55,53% | 43,16% | 0,59% | 0% | **15,8 / 34,1** |
| *Ours — Stage 1* | **`Soft-Masked ViSoBERT` (PP 2)** | **148 MB ONNX INT8 (CPU)** | **78,97%** | 58,78% | **73,90%** | 58,07% | 45,26% | **0,52%** | **0%** | **15,3 / 33,4** |
| *Ours — Stage 2* | `ViT5-base LoRA (+PLD)` (PP 5+6) | 220M + 13,5M (GPU) | 59,63% | 56,48% | 58,97% | 47,06% | 38,09% | 2,03% | 100% | 257,5 / 699,9 |
| *Ours — Stage 2* | `Qwen3-0.6B LoRA (No PLD)` | 0,6B + 38,5M (GPU) | 75,28% | **68,75%** | 73,87% | **63,75%** | **54,16%** | 1,46% | 100% | 644,7 / 1.761,0 |
| *Ours — Stage 2* | `Qwen3-0.6B LoRA (+PLD)` (PP 4+6) | 0,6B + 38,5M (GPU) | 75,03% | 68,52% | 73,63% | 63,58% | 53,88% | 1,46% | 100% | 373,6 / 730,0 |
| *Ours — Cascade* | **`Full Cascade`: BamiBERT + Qwen3-0.6B (`tau=0,90`)** | **168M ONNX + 0,6B LoRA** | 76,29% | 65,60% | **73,88%** | 61,45% | 50,53% | 1,23% | 63,7% | 316,8 / 739,8 |
| *Ours — Cascade* | `Full Cascade`: ViSoBERT + Qwen3-0.6B (`tau=0,85`) | 148M ONNX + 0,6B LoRA | 76,52% | 63,85% | 73,60% | 61,41% | 48,52% | 0,93% | 53,9% | 269,1 / 731,1 |

### 2.2. Tập mù `VSEC Test` (`N = 9.341`, `mode = formal`)

| Nhóm | Hệ thống | Kích thước / Nền tảng | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50 / P95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Public SLM* | `nrl-ai/vn-spell-correction-small` | 140M BARTpho (GPU) | 71,33% | 60,24% | 68,80% | 42,24% | 49,47% | 0,81% | 100% | 314,8 / 529,5 |
| *Zero-Shot LLM* | `Qwen-27B` *(Teacher LLM)* | 27B (API) | 65,91% | **85,16%** | 69,03% | 46,52% | **63,41%** | 1,85% | 100% | 1.867 / 3.214 |
| *Ours — Stage 1* | `Soft-Masked ViSoBERT` | 148 MB ONNX INT8 (CPU) | 70,53% | 25,94% | 52,48% | 21,64% | 22,81% | 0,20% | 0% | 23,6 / 385,2 |
| *Ours — Stage 1* | `Dual-Head BamiBERT` (PP 3) | 158 MB ONNX INT8 (CPU) | 81,73% | 36,91% | 65,76% | 34,36% | 33,02% | 0,15% | 0% | **16,8 / 33,3** |
| *Ours — Stage 1* | `Soft-Masked BamiBERT` (PP 2) | 168 MB ONNX INT8 (CPU) | 84,27% | 43,00% | 70,70% | 40,43% | 38,97% | 0,15% | 0% | 21,6 / 268,9 |
| *Ours — Stage 2* | `Qwen3-0.6B LoRA (+PLD)` | 0,6B + 38,5M (GPU) | 83,33% | 46,03% | 71,71% | 44,32% | 42,48% | 0,12% | 100% | 570,2 / 866,8 |
| *Ours — Stage 2* | `ViT5-base LoRA (+PLD)` | 220M + 13,5M (GPU) | 80,20% | 59,02% | 74,83% | **53,68%** | 53,35% | 0,30% | 100% | 675,0 / 1.159,9 |
| *Ours — Cascade* | **`Full Cascade`: BamiBERT + Qwen3-0.6B (`tau=0,90`)** | **168M ONNX + 0,6B LoRA** | **86,89%** | 45,75% | **73,64%** | 44,07% | 42,30% | **0,11%** | **31,0%** | **42,2 / 852,2** |
| *Ours — Cascade* | **`Full Cascade`: BamiBERT + ViT5-base (`tau=0,90`)** | **168M ONNX + 220M LoRA** | 84,63% | 50,92% | **74,74%** | 47,85% | 46,49% | 0,18% | **31,0%** | **43,3 / 1.126,3** |
| *Ours — Cascade* | **`Full Cascade`: BamiBERT + ViT5-base (`tau=0,96`)** | **168M ONNX + 220M LoRA** | 80,36% | 58,86% | **74,89%** | 53,65% | 53,24% | 0,30% | 98,6% | 748,9 / 1.270,5 |

---

## 3. Bảng 2 — Ablation Study & Định lượng từng phương pháp

### 3.1. Kiến trúc Stage 1: PP 2 (`Soft-Masked`) vs PP 3 (`Dual-Head`) & Backbone (`BamiBERT` vs `ViSoBERT`)
- Trên cùng `BamiBERT`, **`Soft-Masked`** vượt **`Dual-Head`** trên cả 3 tập (`dev_stage1`: `72,30%` vs `72,07%`; `ViLexNorm Test`: `71,54%` vs `70,98%`; **`VSEC Test`: `70,70%` vs `65,76%` (+4,94% F0.5 / +6,07% ERR)**).
- **Chuyên biệt miền theo backbone:** `ViSoBERT` (pretrain mạng xã hội) thắng trên `ViLexNorm Test` (**`73,90%`** tại `15,3 ms` P50), còn `BamiBERT` (pretrain 129 GB đa miền) vượt **+18,22% F0.5** trên `VSEC Test` (`70,70%` vs `52,48%`) và dẫn đầu trung bình đa miền.

### 3.2. Tắt từng thành phần Stage 1 (`Soft-Masked BamiBERT ONNX INT8`)

| Biến thể | `dev_stage1` (2.120) F0.5 / ERR / Over-Corr | `ViLexNorm Test` (1.045) F0.5 / ERR / Over-Corr |
| :--- | :---: | :---: |
| Full Stage 1 (Soft-Masked BamiBERT + Telex/QWERTY + Gate) | 72,54% / 86,10% / **1,00%** | 71,54% / 55,53% / **0,59%** |
| `w/o Confidence Gate` | 73,58% / 86,65% / 1,26% *(+26% Over-Corr)* | **68,17%** *(-3,37%)* / 55,07% / 0,94% *(+59% Over-Corr)* |
| `w/o QWERTY 2D Weights` | 72,43% / 86,10% / 1,01% | 71,42% / 55,53% / 0,59% *(và -4,26% trên Stage1-Stat)* |
| `w/o Reverse-Telex Rescue` *(thuần neural đã train `--dynamic-noise`)* | **77,45%** / **88,51%** / 1,02% | **72,10%** / **56,36%** / 0,59% |

> **Phát hiện khoa học trung thực:** Khi `Soft-Masked BamiBERT` đã được huấn luyện trực tiếp với `--dynamic-noise` Telex/QWERTY suốt 5 epoch (PP 5), mô hình đã nội hóa tốt vật lý bàn phím Telex nên tắt lớp ghi đè hậu xử lý OOV còn tăng thêm +4,91% F0.5 trên `dev_stage1`; ngược lại, **Confidence Gate** đóng vai trò sống còn (**+3,37% F0.5** và giảm 37% lỗi sửa quá tay trên `ViLexNorm Test`), còn **QWERTY 2D Weights** đặc biệt phát huy mạnh trong chế độ phi-neural (`+4,26% F0.5`).

### 3.3. Bảng 3 — Chứng minh định lượng Control Token `<casual>` vs `<formal>` (PP 6)
Đánh giá `Qwen3-0.6B LoRA` trên tập `dev_stage2` miền mạng xã hội & song ngữ (`N = 400` câu/chế độ):

| Chế độ Control Token | P | R | **F0.5** | **ERR** | **Tỷ lệ giữ nguyên Teencode** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`<casual>`** *(giữ teencode, chỉ sửa lỗi phím/dấu)* | 63,61% | 62,48% | **63,38%** | **70,36%** | **95,7%** (`247 / 258`) |
| **`<formal>`** *(mở rộng chuẩn hóa toàn diện)* | 56,54% | 55,02% | **56,23%** | **65,40%** | **5,1%** (`22 / 435`, tức mở rộng **94,9%**) |

→ **Chỉ bằng 1 Control Token đầu vào trên duy nhất 1 mô hình 0,6B**, độ chênh kiểm soát phong cách đạt **90,6 điểm phần trăm** (`95,7%` vs `5,1%`).

### 3.4. Bảng 4 — Hiệu quả tăng tốc Prompt Lookup Decoding (PP 4) & Quét ngưỡng `tau` trên Dev
- **PLD trên `Qwen3-0.6B LoRA` (`ViLexNorm Test`, `N = 1.045`):**
  - `No PLD`: `F0.5 = 73,87%`, `Lat P50 / P95 = 644,7 / 1.761,0 ms`.
  - `+ PLD (n=5)`: `F0.5 = 73,63%`, `Lat P50 / P95 = 373,6 / 730,0 ms` → **tăng tốc thực tế 1,73× (P50) và 2,41× (P95)** với độ lệch F0.5 chỉ 0,24%. *(Trên kiến trúc Encoder-Decoder `ViT5`, PLD gần như không tăng tốc do cơ chế cross-attention tách rời — phát hiện thực nghiệm hữu ích cho phần thảo luận kiến trúc.)*
- **Quét ngưỡng `tau` trên `ViLexNorm Dev` (`N = 1.050`, chọn hoàn toàn trên Dev):** Đạt đỉnh chữ U ngược sạch đẹp tại **`tau = 0,90, min_tau = 0,65` (`Dev F0.5 = 71,84%`)**, vượt cả mức quá lỏng `tau = 0,75` (`71,27%`) lẫn mức chạy chậm 99,9% `tau = 0,98` (`71,15%`).

---

## 4. Checkpoint & Artefact đã lưu cục bộ
- **Stage 1 ONNX INT8 + PyTorch:** `outputs/kaggle_stage1/{ckpt_bamibert_softmasked, ckpt_bamibert_dualhead, ckpt_visobert_softmasked}/`
- **Stage 2 LoRA Adapters:** `outputs/kaggle_stage2/{ckpt_qwen3_06b_lora, ckpt_vit5_lora}/`
- **Raw Benchmark Logs:**
  - `outputs/qwen27b_vilexnorm_test.jsonl`, `outputs/codex_vilexnorm_test.jsonl`, `outputs/qwen27b_vsec_test.jsonl`
  - `outputs/stage1_final_benchmarks.md`, `outputs/kaggle_stage2/stage2_results.md`, `outputs/kaggle_cascade/final_paper_tables.md`
