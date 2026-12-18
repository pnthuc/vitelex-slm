# ViTelex-SLM — Two-Stage Context-Aware Vietnamese Text Restoration (v2)

Hệ thống **khôi phục & chuẩn hóa văn bản tiếng Việt theo ngữ cảnh chạy thời gian thực** phủ đầy đủ **14 nhóm lỗi gõ thực tế** (Raw Telex, trượt phím QWERTY, đảo phím, rớt ký tự, kẹt phím, UniKey ăn nhầm tiếng Anh, mất dấu, nhầm thanh điệu, phụ âm/vần vùng miền, dính/tách từ, teencode lai, và bảo vệ 100% code-switching) theo kiến trúc lai **2 tầng (Fast Path + Slow Path)** kết hợp đầy đủ 6 phương pháp:

1. **PP 1 — Reverse-Telex + 2D QWERTY Noisy Channel** (`src/telex_engine.py`, `src/qwerty_noise.py`, `src/candidate_generator.py`)
2. **PP 2 — Soft-Masked BERT** thật: BiGRU Detector + Soft-Masking Layer + Encoder Corrector (`src/soft_masked_restorer.py`)
3. **PP 3 — Seq2Edit / Dual-Head 1-Pass + ONNX INT8** (`src/soft_masked_restorer.py`, `scripts/train_stage1.py`)
4. **PP 4 — Slow-Path SLM + Prompt Lookup Decoding (PLD)** (`src/stage2_slm.py`, `src/cascade.py`)
5. **PP 5 — Knowledge Distillation từ `Qwen-27B` + Synthetic 14-Error Noise** (`src/teacher_client.py`, `scripts/build_teacher_dataset.py`, `scripts/build_stage2_v2_data.py`)
6. **PP 6 — Control Tokens `<casual>` / `<formal>`** (`scripts/train_stage2_lora.py`, `src/cascade.py`)

Cổng gọi thống nhất: `ViTelexCascade.normalize(text, mode="casual" | "formal")`.

---

## 1. Kết quả thực nghiệm chính v2 (0% rò rỉ dữ liệu eval)

Chi tiết đầy đủ xem tại [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md), 6 bảng LaTeX sẵn sàng ghép bài báo tại [docs/PAPER_TABLES.tex](docs/PAPER_TABLES.tex), và phân tích lỗi định tính 14 nhóm tại [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

| Tập Blind Test | Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Lat P50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ViLexNorm Test` (`1.045`) | `Qwen-27B` (Zero-shot API) | 42.03% | 45.10% | 42.61% | 20.69% | 26.12% | 7.05% | 907.0 |
| `ViLexNorm Test` (`1.045`) | **`Soft-Masked ViSoBERT v2` (ONNX INT8 CPU)** | 79.01% | 61.88% | **74.86%** | 60.49% | 47.85% | **0.62%** | **15.3** |
| `ViLexNorm Test` (`1.045`) | **`Full Cascade`: ViSoBERT v2 + ViT5 v2 (`tau=0.90`)** | **79.60%** | 74.49% | **78.53%** | 70.13% | 57.80% | 1.41% | **208.5** |
| `ViLexNorm Test` (`1.045`) | **`Stage 2`: Qwen3-0.6B LoRA v2 (+PLD)** | 79.18% | 77.53% | **78.85%** | 72.09% | 62.49% | 1.82% | 391.7 |
| `ViLexNorm Test` (`1.045`) | **`Stage 2`: Qwen3-1.7B LoRA v2 (Ep2, +PLD)** | 79.23% | 77.31% | **78.84%** | **73.63%** | **65.36%** | 1.45% | 554.2 |
| `VSEC Test` (`9.341`) | `nrl-ai/vn-spell-small` (140M GPU) | 71.33% | 60.24% | 68.80% | 42.24% | 49.47% | 0.81% | 314.8 |
| `VSEC Test` (`9.341`) | `Qwen-27B` (Zero-shot API) | 65.91% | 85.16% | 69.03% | 46.52% | 63.41% | 1.85% | 1,867.0 |
| `VSEC Test` (`9.341`) | **`Full Cascade`: BamiBERT v2 + ViT5 v2 (`tau=0.90`)** | 86.48% | 56.89% | **78.33%** | 53.65% | 51.91% | 0.18% | **48.7** |
| `VSEC Test` (`9.341`) | **`Stage 2`: ViT5-base LoRA v2** | 84.59% | 62.80% | **79.10%** | 58.27% | 57.16% | 0.25% | 682.2 |
| `VSEC Test` (`9.341`) | **`Full Cascade`: BamiBERT v2 + Qwen3-1.7B Ep2 (`tau=0.90`)** | **88.99%** | 56.88% | **79.97%** | 55.21% | 52.46% | **0.12%** | **48.8** |
| `VSEC Test` (`9.341`) | **`Stage 2`: Qwen3-1.7B LoRA v2 (Ep2, +PLD)** | 87.87% | **63.54%** | **81.62%** | **61.89%** | **59.42%** | 0.13% | 916.2 |
| `Stress14` (`700`, 14 nhóm) | **`Full Cascade`: BamiBERT v2 + Qwen3-1.7B Ep2 (`tau=0.90`)** | 84.93% | 73.93% | **82.47%** | 75.84% | 64.00% | **0.57%** | **33.1** |
| `Stress14` (`700`, 14 nhóm) | **`Stage 2`: Qwen3-1.7B LoRA v2 (Ep2, +PLD)`** | **85.38%** | **84.13%** | **85.13%** | **84.02%** | **76.29%** | 0.67% | 678.3 |

- **14 nhóm lỗi (`Stress14`):** `Qwen3-1.7B v2 (Ep2)` đạt **100.00% Exact (50/50)** ở lỗi UniKey ăn nhầm tiếng Anh (`06_ime_english`) và **100.00% Exact (50/50)** bảo vệ câu sạch code-switching (`14_clean_codeswitch`), dẫn đầu tổng thể **85.13% F0.5**.
- **Control Tokens (PP 6):** Trên 1 mô hình duy nhất, `<casual>` giữ **95.0%–95.3%** teencode còn `<formal>` mở rộng **96.3%–97.7%** (độ chênh kiểm soát **91.3–93.0 điểm phần trăm**).
- **Prompt Lookup Decoding (PP 4):** Tăng tốc thực tế **1.71× (P50)** và **2.27× (P95)** trên `Qwen3-0.6B LoRA v2` với **0.00% suy hao F0.5** (`78.85% → 78.85%`).

---

## 2. Chạy thử ngay (Phase 2: Web Studio & Chrome Extension)

### 2.0. Tải sẵn trọng số v2 đã huấn luyện (GitHub Release [`v2.0.0`](https://github.com/pnthuc/vitelex-slm/releases/tag/v2.0.0))
Giải nén thẳng vào thư mục gốc của repo (tự tạo đúng cấu trúc `outputs/kaggle_stage1_v2/` và `outputs/kaggle_stage2_v2_*/`):
```powershell
gh release download v2.0.0 -R pnthuc/vitelex-slm -D .
Expand-Archive stage1-v2-bamibert-softmasked-onnx-int8.zip -DestinationPath . -Force
Expand-Archive stage1-v2-visobert-softmasked-onnx-int8.zip -DestinationPath . -Force
Expand-Archive stage2-v2-vit5-lora.zip -DestinationPath . -Force
Expand-Archive stage2-v2-qwen3-06b-lora.zip -DestinationPath . -Force
Expand-Archive stage2-v2-qwen3-17b-lora.zip -DestinationPath . -Force
```

### 2.1. Chạy Web Studio cục bộ (`http://127.0.0.1:8787`)
```powershell
pip install -r requirements.txt fastapi uvicorn peft
python demo/server.py --port 8787
```
* Tự động ưu tiên nạp toàn bộ trọng số **v2** (`BamiBERT v2`, `ViSoBERT v2` ONNX INT8 CPU + 3 adapter Stage 2 cục bộ `ViT5-base LoRA v2`, `Qwen3-0.6B LoRA v2 +PLD`, `Qwen3-1.7B LoRA v2 +PLD`) — **100% offline, không cần API key**, tự fallback sang v1 hoặc `Stage1-Stat` nếu chưa tải weights.
* Tích hợp bộ **Sinh câu kiểm thử ngẫu nhiên 14 loại lỗi** (`Stress14`, 700 câu độc lập) kèm đối chiếu đáp án chuẩn và công tắc **Chạy thẳng Tầng 2**.

### 2.2. Cài Chrome Extension (sửa trực tiếp trong mọi ô nhập liệu)
1. Giữ `python demo/server.py --port 8787` đang chạy cục bộ.
2. Mở Chrome → `chrome://extensions` → bật **Developer mode** → bấm **Load unpacked** → chọn thư mục `extension/`.
3. Đặt con trỏ vào bất kỳ ô chat/email/textarea nào (Facebook, Gmail, Notion, GitHub...):
   - Nhấn `Alt + Shift + V` để khôi phục theo chế độ đang chọn trong popup (`Casual` hoặc `Formal`).
   - Nhấn `Alt + Shift + F` để chuẩn hóa ngay sang `Formal`.

---

## 3. Kiểm thử & Tái lập quy trình huấn luyện (Phase 1 & v2)

### Kiểm thử đơn vị
```powershell
python -m unittest discover -s tests -v
```

### Cấu hình API Key an toàn (không bao giờ commit `.env`)
```powershell
Copy-Item .env.example .env
```
Điền `FIT_AI_API_KEYS` (hoặc `OPENAI_API_KEY`) vào `.env`.

### Tái lập dữ liệu & huấn luyện v2
1. **Chuẩn bị benchmark & dữ liệu 4 miền + 14 nhóm lỗi (0% rò rỉ eval):** `scripts/prepare_official_benchmarks.py`, `scripts/assemble_multidomain_data.py`, `scripts/build_stage2_v2_data.py`.
2. **Huấn luyện Stage 1 v2 (ONNX INT8):** `scripts/train_stage1.py`, `kaggle/run_stage1_v2_kaggle.py`.
3. **Huấn luyện Stage 2 v2 (`ViT5-base`, `Qwen3-0.6B`, `Qwen3-1.7B`):** `scripts/train_stage2_lora.py`, `kaggle/run_stage2_*_v2*_kaggle.py`.
4. **Đánh giá Full Cascade v2 & `Stress14`:** `scripts/eval_stress14.py`, `scripts/benchmark_cascade.py`, `kaggle/run_cascade_eval_v2_kaggle.py`.
