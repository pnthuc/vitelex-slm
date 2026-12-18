# ViTelex-SLM v2 — Báo Cáo Tổng Hợp Thực Nghiệm (14-Error Coverage & Scaling)

Tài liệu này tổng hợp toàn bộ số liệu thực nghiệm **v1 & v2 thực chạy 100%, 0% rò rỉ dữ liệu, 0% bigram đánh giá viết tay**, sẵn sàng trích dẫn trực tiếp vào bài báo hội nghị (`VLSP`, `KSE`, `RIVF`, `SOICT`, `PACLIC`, `W-NUT`).

---

## 1. Bộ dữ liệu huấn luyện 4 miền + Tăng cường 14 nhóm lỗi v2 (PP 5 + PP 6)

Mọi câu huấn luyện đều đã qua bộ lọc 3 tầng (khớp chính xác, khớp không dấu, và trùng 4-gram $\ge 50\%$) loại trừ hoàn toàn các tập đánh giá mù (`ViLexNorm Dev` 1.050, `ViLexNorm Test` 1.045, `VSEC Test` 9.341 — tổng 11.436 câu benchmark).

| Miền dữ liệu | Nguồn | Câu gốc sạch | Vai trò |
| :--- | :--- | :---: | :--- |
| **1A. Mạng xã hội chuẩn vàng** | `ViLexNorm train` (người gán nhãn) | 8.259 | Chỉ đưa vào `<formal>` cho Stage 2 (không làm nhiễm `<casual>`) |
| **1B. Mạng xã hội chưng cất** | `ViCTSD` + `ViHSD` (lọc sạch toxic) → `Qwen-27B` | 4.223 | Chưng cất song chế độ `<casual>` + `<formal>` |
| **2. Giáo dục / Đại học** | `UIT-VSFC` (`train` + `valid`) | 11.201 | Nhận xét sinh viên thực tế (giữ nguyên `test` ở ngoài) |
| **3. Web / Báo chí chính thống** | `FineWeb-2 (vie_Latn)` | 24.929 | Đa chủ đề, giàu tên riêng & chính tả chuẩn (tối ưu cho `VSEC`) |
| **4. Chat song ngữ Việt–Anh** | `Qwen-27B` (20 chủ đề, lọc ép dấu $\ge 30\%$) | 2.441 | Bảo vệ 100% từ tiếng Anh code-switching + nhiễu Telex/QWERTY |
| **v1 Tổng cộng** | **4 miền cân bằng (0% overlap eval)** | **51.053** | **Stage 1:** 51.051 train / 2.120 dev · **Stage 2 v1:** 104.419 train / 4.351 dev |
| **v2 Mở rộng 14 nhóm lỗi** | `scripts/build_stage2_v2_data.py` (+5 nhóm lỗi mới: kẹt phím `#05`, UniKey ăn tiếng Anh `#06`, nhầm vần/âm cuối `#10`, dính từ `#11`, tách từ `#12`, teencode lai `#13`) | +37.227 cặp | **Stage 2 v2:** **141.646 train / 5.893 dev** + tập chẩn đoán độc lập **`Stress14` (`N = 700`, 50 câu × 14 nhóm)** từ mục tiêu `dev_stage2` không trùng tập train |

---

## 2. Bảng 1 — Main Results trên 2 tập Blind Test chính thức (v2)

### 2.1. Tập mù `ViLexNorm Test` (`N = 1.045`, `mode = formal`)

| Nhóm | Hệ thống | Nền tảng | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50 / P95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Trivial* | Leave-As-Is | — | 100,00% | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% | 0% | 0,0 / 0,0 |
| *Public SLM* | `bmd1905/vietnamese-correction-v2` | 400M BARTpho (T4) | 10,18% | 12,84% | 10,62% | -42,09% | 0,38% | 12,99% | 100% | 261,4 / 619,8 |
| *Public SLM* | `nrl-ai/vn-spell-correction-small` | 140M BARTpho (T4) | 22,19% | 22,64% | 22,27% | -12,31% | 9,19% | 7,98% | 100% | 127,6 / 323,9 |
| *Zero-Shot LLM* | `gpt-6-luna` (Codex) | Frontier LLM (API) | 36,44% | 51,35% | 38,68% | 12,31% | 9,76% | 12,85% | 100% | 5.152 / 8.852 |
| *Zero-Shot LLM* | `Qwen-27B` *(Teacher LLM)* | 27B (API) | 42,03% | 45,10% | 42,61% | 20,69% | 26,12% | 7,05% | 100% | 907 / 2.315 |
| *Non-Neural* | `Stage1-Stat` (74K Corpus Bigram) | Statistical (CPU) | 60,73% | 51,63% | 58,66% | 44,43% | 34,45% | 2,24% | 0% | 7,4 / 28,3 |
| *Ours — Stage 1 v1* | `Dual-Head BamiBERT` (PP 3) | 158 MB ONNX INT8 (CPU) | 76,03% | 56,08% | 70,98% | 55,44% | 42,97% | **0,57%** | 0% | 12,0 / 132,8 |
| *Ours — Stage 1 v2* | `Soft-Masked BamiBERT v2` (PP 2) | 168 MB ONNX INT8 (CPU) | 76,52% | 58,16% | 71,98% | 56,65% | 44,11% | 0,66% | 0% | 16,4 / 37,1 |
| *Ours — Stage 1 v2* | **`Soft-Masked ViSoBERT v2` (PP 2)** | **148 MB ONNX INT8 (CPU)** | **79,01%** | 61,88% | **74,86%** | 60,49% | 47,85% | 0,62% | **0%** | **15,3 / 34,4** |
| *Ours — Stage 2 v2* | `ViT5-base LoRA v2` (4 ep, full LoRA) | 220M + 13M (T4) | 78,67% | **79,11%** | 78,76% | 73,17% | 62,87% | 1,71% | 100% | 263,4 / 704,7 |
| *Ours — Stage 2 v2* | `Qwen3-0.6B LoRA v2 (No PLD)` | 0,6B + 20M (T4) | 79,18% | 77,53% | **78,85%** | 72,17% | 62,49% | 1,82% | 100% | 668,5 / 1.785,5 |
| *Ours — Stage 2 v2* | `Qwen3-0.6B LoRA v2 (+PLD, n=5)` | 0,6B + 20M (T4) | 79,18% | 77,53% | **78,85%** | 72,09% | 62,49% | 1,82% | 100% | 391,7 / 788,1 |
| *Ours — Stage 2 v2* | **`Qwen3-1.7B LoRA v2 (Ep2, +PLD)`** | **1,7B + 17M (T4)** | **79,23%** | 77,31% | **78,84%** | **73,63%** | **65,36%** | **1,45%** | 100% | 554,2 / 1.171,7 |
| *Ours — Cascade v2* | **`ViSoBERT v2 + ViT5-base v2` (`tau=0,90`)** | **148M ONNX + 220M LoRA** | **79,60%** | 74,49% | **78,53%** | **70,13%** | 57,80% | 1,41% | **60,4%** | **208,5 / 673,0** |
| *Ours — Cascade v2* | `BamiBERT v2 + ViT5-base v2` (`tau=0,90`) | 168M ONNX + 220M LoRA | 79,28% | 74,77% | 78,34% | 69,71% | **58,37%** | 1,42% | 66,5% | 229,5 / 695,6 |
| *Ours — Cascade v2* | `BamiBERT v2 + Qwen3-0.6B v2` (`tau=0,90`) | 168M ONNX + 0,6B LoRA | 79,30% | 73,14% | 77,99% | 68,34% | 57,13% | 1,60% | 66,5% | 343,8 / 788,1 |
| *Ours — Cascade v2* | `BamiBERT v2 + Qwen3-1.7B Ep2` (`tau=0,90`) | 168M ONNX + 1,7B LoRA | 78,98% | 72,58% | 77,61% | 69,25% | **59,62%** | **1,29%** | 66,5% | 470,2 / 1.146,4 |
| *Ours — Cascade v2* | `ViSoBERT v2 + Qwen3-1.7B Ep2` (`tau=0,90`) | 148M ONNX + 1,7B LoRA | 79,25% | 72,24% | 77,74% | 68,92% | 58,95% | 1,30% | **60,4%** | 443,6 / 1.151,1 |

> **Bước nhảy v1 → v2 trên `ViLexNorm Test`:** `ViT5-base` tăng **+19,79% F0.5** (`58,97% → 78,76%`), `Qwen3-0.6B` tăng **+5,22%** (`73,63% → 78,85%`), `Full Cascade` tăng **+4,65%** (`73,88% → 78,53%`), còn `Qwen3-1.7B Ep2` thiết lập kỷ lục **Exact Match `65,36%`** (+39,24% so với Teacher `Qwen-27B`).

### 2.2. Tập mù `VSEC Test` (`N = 9.341`, `mode = formal`)

| Nhóm | Hệ thống | Nền tảng | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50 / P95 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Public SLM* | `nrl-ai/vn-spell-correction-small` | 140M BARTpho (T4) | 71,33% | 60,24% | 68,80% | 42,24% | 49,47% | 0,81% | 100% | 314,8 / 529,5 |
| *Zero-Shot LLM* | `Qwen-27B` *(Teacher LLM)* | 27B (API) | 65,91% | **85,16%** | 69,03% | 46,52% | **63,41%** | 1,85% | 100% | 1.867 / 3.214 |
| *Ours — Stage 1 v2* | `Soft-Masked ViSoBERT v2` | 148 MB ONNX INT8 (CPU) | 66,25% | 27,85% | 51,93% | 21,22% | 23,94% | 0,29% | 0% | 34,4 / 55,7 |
| *Ours — Stage 1 v1* | `Dual-Head BamiBERT` (PP 3) | 158 MB ONNX INT8 (CPU) | 81,73% | 36,91% | 65,76% | 34,36% | 33,02% | 0,15% | 0% | **16,8 / 33,3** |
| *Ours — Stage 1 v2* | `Soft-Masked BamiBERT v2` (PP 2) | 168 MB ONNX INT8 (CPU) | 82,61% | 47,11% | **71,79%** | 43,17% | 42,27% | 0,21% | 0% | 34,2 / 55,2 |
| *Ours — Stage 2 v2* | `Qwen3-0.6B LoRA v2 (+PLD)` | 0,6B + 20M (T4) | 83,91% | 54,48% | 75,72% | 51,35% | 50,16% | 0,20% | 100% | 571,2 / 872,0 |
| *Ours — Stage 2 v2* | `ViT5-base LoRA v2` | 220M + 13M (T4) | 84,59% | 62,80% | 79,10% | 58,27% | 57,16% | 0,25% | 100% | 682,2 / 1.172,8 |
| *Ours — Stage 2 v2* | **`Qwen3-1.7B LoRA v2 (Ep2, +PLD)`** | **1,7B + 17M (T4)** | **87,87%** | **63,54%** | **81,62%** | **61,89%** | **59,42%** | **0,13%** | 100% | 916,2 / 1.539,6 |
| *Ours — Cascade v2* | `BamiBERT v2 + Qwen3-0.6B v2` (`tau=0,90`) | 168M ONNX + 0,6B LoRA | 85,71% | 51,86% | 75,81% | 49,02% | 47,53% | 0,16% | **44,3%** | **47,9 / 888,8** |
| *Ours — Cascade v2* | `BamiBERT v2 + ViT5-base v2` (`tau=0,90`) | 168M ONNX + 220M LoRA | 86,48% | 56,89% | 78,33% | 53,65% | 51,91% | 0,18% | **44,3%** | 48,7 / 1.134,5 |
| *Ours — Cascade v2* | `BamiBERT v2 + Qwen3-1.7B Ep1` (`tau=0,90`) | 168M ONNX + 1,7B LoRA | **90,19%** | 55,10% | **80,00%** | 54,07% | 51,08% | **0,09%** | **44,3%** | **48,7 / 1.491,8** |
| *Ours — Cascade v2* | **`BamiBERT v2 + Qwen3-1.7B Ep2` (`tau=0,90`)** | **168M ONNX + 1,7B LoRA** | 88,99% | **56,88%** | **79,97%** | **55,21%** | **52,46%** | 0,12% | **44,3%** | **48,8 / 1.486,9** |

> **Phát hiện nổi bật trên `VSEC Test` (`N = 9.341`):** `Qwen3-1.7B LoRA v2 (Ep2, +PLD)` thiết lập đỉnh toàn bài báo **`81,62%` F0.5 · `61,89%` ERR · `59,42%` Exact · `0,13%` Over-Correction** (+12,59% F0.5 so với Teacher `Qwen-27B`!). Khi chạy trong kiến trúc 2 tầng `BamiBERT v2 + Qwen3-1.7B Ep2` (`tau=0,90`), 55,7% câu giải quyết ngay trên CPU giúp đạt **`79,97%` F0.5** (Ep1 `80,00%`) tại độ trễ trung vị chỉ **`48,8 ms`** — **nhanh hơn 18,8× so với Standalone Stage 2 và 38,3× so với `Qwen-27B`**!

---

## 3. Bảng 2 — Chẩn đoán toàn diện 14 nhóm lỗi (`Stress14`, `N = 700`)

Đánh giá hoàn toàn độc lập (50 câu × 14 nhóm lỗi sinh từ các câu mục tiêu `dev_stage2` chưa từng thấy khi train):

| Nhóm lỗi (`Stress14`, 50 câu/nhóm) | `ViT5-base v2` (220M) | `Qwen3-0.6B v2` (+PLD) | `Qwen3-1.7B Ep1` (+PLD) | **`Qwen3-1.7B Ep2` (+PLD)** |
| :--- | :---: | :---: | :---: | :---: |
| `01_raw_telex` *(Quên bật bộ gõ)* | 85,67% | **89,68%** | 83,19% | 84,31% |
| `02_qwerty_sub` *(Trượt phím QWERTY)* | 82,99% | **84,01%** | 81,91% | 81,22% |
| `03_transposition` *(Đảo 2 phím)* | 85,50% | 93,33% | **95,02%** | 91,93% |
| `04_drop_char_mod` *(Rớt phím dấu / chữ cuối)* | 81,78% | 73,39% | 79,76% | **82,21%** |
| `05_key_insertion` *(Kẹt phím / dư chữ)* | 86,42% | 87,14% | **92,55%** | 92,27% |
| `06_ime_english` *(UniKey ăn nhầm tiếng Anh)* | 70,62% | 95,95% | 96,99% | **100,00%** *(50/50 Exact!)* |
| `07_missing_diacritics` *(Mất dấu toàn bộ/một phần)* | **75,62%** | 72,94% | 70,77% | 75,41% |
| `08_tone_confusion` *(Nhầm thanh điệu hỏi/ngã)* | 87,18% | 83,33% | 84,25% | **87,94%** |
| `09_regional_onset` *(Phụ âm vùng miền s/x, tr/ch, l/n)* | **83,53%** | 78,89% | 75,45% | 76,57% |
| `10_rhyme_coda` *(Nhầm vần / âm cuối n/ng, t/c)* | 80,68% | **84,23%** | 80,46% | 83,89% |
| `11_word_glue` *(Dính từ / thiếu dấu cách)* | 80,65% | 80,00% | 80,39% | **81,75%** *(80% Exact)* |
| `12_word_split` *(Tách nhầm 1 từ làm 2)* | 79,79% | 82,71% | **89,69%** | 87,04% *(90% Exact)* |
| `13_teencode_hybrid` *(Teencode & Telex ghép lai)* | 90,19% | 90,00% | **98,59%** | 97,60% *(94% Exact)* |
| `14_clean_codeswitch` *(Câu sạch & Code-switching)* | **100,00%** | **100,00%** | **100,00%** | **100,00%** *(0% Over-Corr)* |
| **TỔNG 14 NHÓM (`N = 700`) — F0.5 / ERR / Exact / OC↓** | 82,06% / 81,07% / 71,86% / 1,04% | 83,48% / 82,91% / 73,14% / 0,87% | 83,81% / 81,79% / 72,29% / **0,54%** | 🏆**85,13% / 84,02% / 76,29% / 0,67%** |

*Tham chiếu nhanh:* `Stage 1 BamiBERT v2` (1-pass CPU, `23,3 ms`) đạt **`73,80%`** F0.5 (`0,50%` OC); `Cascade BamiBERT v2 + Qwen3-0.6B v2` đạt **`80,92%`** tại `33,9 ms`; **`Cascade BamiBERT v2 + Qwen3-1.7B Ep2`** đạt **`82,47%` F0.5 · `0,57%` OC** tại độ trễ P50 chỉ **`33,1 ms`** (vượt `ViT5 v2` standalone `82,06%` trong khi nhanh hơn **11,8×**!).

---

## 4. Ablation Study, Control Tokens (PP 6) & PLD (PP 4)

### 4.1. Kiến trúc Stage 1 & Thành phần PP 1–PP 3
- Trên cùng `BamiBERT`, **`Soft-Masked` (PP 2)** vượt **`Dual-Head` (PP 3)** trên cả 3 tập (`dev_stage1`: `72,30%` vs `72,07%`; `ViLexNorm`: `71,54%` vs `70,98%`; **`VSEC`: `70,70%` vs `65,76%`, +4,94% F0.5**).
- **Chuyên biệt miền theo backbone:** `ViSoBERT v2` (pretrain mạng xã hội) dẫn đầu `ViLexNorm` (**`74,86%`** tại `15,3 ms` P50), còn `BamiBERT v2` (129 GB đa miền) vượt **+19,86% F0.5** trên `VSEC` (`71,79%` vs `51,93%`).
- **Tắt từng thành phần (`Soft-Masked BamiBERT ONNX INT8`):** Bỏ **Confidence Gate** làm tụt **-3,37% F0.5** và tăng **+59% Over-Correction** trên `ViLexNorm Test` (`0,59% → 0,94%`); bỏ **QWERTY 2D Weights** làm giảm **-4,26% F0.5** ở chế độ phi-neural (`Stage1-Stat`).

### 4.2. Chứng minh định lượng Control Token `<casual>` vs `<formal>` (PP 6) trên v2

| Mô hình Stage 2 v2 | `<casual>` F0.5 / ERR / **Giữ Teencode** | `<formal>` F0.5 / ERR / **Giữ Teencode** | **Độ chênh kiểm soát** |
| :--- | :---: | :---: | :---: |
| `ViT5-base LoRA v2` (220M) | 71,62% / 78,49% / **95,3%** (`246/258`) | 67,39% / 74,71% / **2,3%** (`10/435`, mở rộng 97,7%) | **93,0 điểm %** |
| `Qwen3-0.6B LoRA v2` (0,6B) | 69,64% / 75,93% / **93,0%** (`240/258`) | 66,08% / 73,73% / **3,4%** (`15/435`, mở rộng 96,6%) | 89,6 điểm % |
| **`Qwen3-1.7B LoRA v2 (Ep2)`** | 🏆**73,07% / 78,81% / 95,0%** (`245/258`) | 🏆**68,74% / 75,27% / 3,7%** (`16/435`, mở rộng 96,3%) | **91,3 điểm %** |

### 4.3. Prompt Lookup Decoding (PP 4) & Quét ngưỡng `tau` trên Dev
- **PLD không suy hao trên `Qwen3-0.6B LoRA v2` (`ViLexNorm Test`, `N = 1.045`):**
  - `No PLD`: `F0.5 = 78,85%`, `Exact = 62,49%`, `Lat P50 / P95 = 668,5 / 1.785,5 ms`.
  - `+ PLD (n=5)`: **`F0.5 = 78,85%` (suy hao đúng 0,00%!)**, `Exact = 62,49%`, `Lat P50 / P95 = 391,7 / 788,1 ms` → **tăng tốc thực tế 1,71× (P50) và 2,27× (P95)**!
- **Quét ngưỡng `tau` trên `ViLexNorm Dev` (`N = 1.050`, chọn hoàn toàn trên Dev):** Cả hai tổ hợp v2 đều đạt đỉnh tối ưu chữ U ngược sạch đẹp tại cùng một điểm **`tau = 0,90, min_tau = 0,65`**:
  - `BamiBERT v2 + ViT5 v2`: `0,80 → 75,95%` · `0,85 → 75,99%` · **`0,90 → 76,34%`** · `0,94 → 76,17%`.
  - `BamiBERT v2 + Qwen3-0.6B v2`: `0,85 → 77,65%` · **`0,90 → 78,31%`** · `0,94 → 78,28%`.

---

## 5. Checkpoint & Artefact v2 đã lưu cục bộ
- **Stage 1 v2 ONNX INT8:** `outputs/kaggle_stage1_v2/{ckpt_bamibert_softmasked_v2, ckpt_visobert_softmasked_v2}/`
- **Stage 2 v2 LoRA Adapters:** `outputs/kaggle_stage2_v2_vit5/ckpt_vit5_lora_v2/` (`49,5 MB`), `outputs/kaggle_stage2_v2_qwen/ckpt_qwen3_06b_lora_v2/` (`80,8 MB`), `outputs/kaggle_stage2_v2_qwen17b_ep2/ckpt_qwen3_17b_lora_v2/` (`69,8 MB`)
- **Raw Benchmark Logs:** `outputs/kaggle_cascade_v2/final_paper_tables_v2.md`, `outputs/kaggle_qwen17b_ep2_vsec/qwen17b_ep2_vsec_cascade.md`, `outputs/kaggle_stage2_v2_vit5/stage2_vit5_v2_results.md`, `outputs/kaggle_stage2_v2_qwen/stage2_qwen_v2_results.md`, `outputs/kaggle_stage2_v2_qwen17b_ep2/stage2_qwen17b_v2_ep2_results.md`
