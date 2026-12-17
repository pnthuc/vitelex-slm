# ViTelex-SLM — Two-Stage Context-Aware Vietnamese Text Restoration

Hệ thống **khôi phục & chuẩn hóa văn bản tiếng Việt theo ngữ cảnh chạy thời gian thực** (Telex/QWERTY typo, mất dấu, teencode mạng xã hội, giữ an toàn từ tiếng Anh code-switching) theo kiến trúc lai **2 tầng (Fast Path + Slow Path)** kết hợp đầy đủ 6 phương pháp:

1. **PP 1 — Reverse-Telex + 2D QWERTY Noisy Channel** (`src/telex_engine.py`, `src/qwerty_noise.py`, `src/candidate_generator.py`)
2. **PP 2 — Soft-Masked BERT** thật: BiGRU Detector + Soft-Masking Layer + Encoder Corrector (`src/soft_masked_restorer.py`)
3. **PP 3 — Seq2Edit / Dual-Head 1-Pass + ONNX INT8** (`src/soft_masked_restorer.py`, `scripts/train_stage1.py`)
4. **PP 4 — Slow-Path SLM + Prompt Lookup Decoding (PLD)** (`src/stage2_slm.py`, `src/cascade.py`)
5. **PP 5 — Knowledge Distillation từ `Qwen-27B` + Synthetic Telex Noise** (`src/teacher_client.py`, `scripts/build_teacher_dataset.py`, `scripts/assemble_multidomain_data.py`)
6. **PP 6 — Control Tokens `<casual>` / `<formal>`** (`scripts/train_stage2_lora.py`, `src/cascade.py`)

Cổng gọi thống nhất: `ViTelexCascade.normalize(text, mode="casual" | "formal")`.

---

## 1. Kết quả thực nghiệm chính (0% rò rỉ dữ liệu eval)

Chi tiết đầy đủ xem tại [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md), bảng LaTeX sẵn sàng ghép bài báo tại [docs/PAPER_TABLES.tex](docs/PAPER_TABLES.tex), và phân tích lỗi định tính tại [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

| Tập Blind Test | Hệ thống | P | R | **F0.5** | **ERR** | Over-Corr ↓ | Lat P50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ViLexNorm Test` (`N=1,045`) | `Qwen-27B` (Zero-shot API) | 42.03% | 45.10% | 42.61% | 20.69% | 7.05% | 907.0 |
| `ViLexNorm Test` (`N=1,045`) | **`Soft-Masked ViSoBERT` (ONNX INT8 CPU)** | **78.97%** | 58.78% | **73.90%** | 58.07% | **0.52%** | **15.3** |
| `ViLexNorm Test` (`N=1,045`) | **`Full Cascade`: BamiBERT + Qwen3-0.6B (+PLD)** | 76.29% | 65.60% | **73.88%** | **61.45%** | 1.23% | 316.8 |
| `VSEC Test` (`N=9,341`) | `nrl-ai/vn-spell-small` (140M GPU) | 71.33% | 60.24% | 68.80% | 42.24% | 0.81% | 314.8 |
| `VSEC Test` (`N=9,341`) | `Qwen-27B` (Zero-shot API) | 65.91% | 85.16% | 69.03% | 46.52% | 1.85% | 1,867.0 |
| `VSEC Test` (`N=9,341`) | **`Full Cascade`: BamiBERT + Qwen3-0.6B (`tau=0.90`)** | **86.89%** | 45.75% | **73.64%** | 44.07% | **0.11%** | **42.2** |
| `VSEC Test` (`N=9,341`) | **`Full Cascade`: BamiBERT + ViT5-base (`tau=0.90`)** | 84.63% | 50.92% | **74.74%** | 47.85% | 0.18% | **43.3** |
| `VSEC Test` (`N=9,341`) | **`Full Cascade`: BamiBERT + ViT5-base (`tau=0.96`)** | 80.36% | 58.86% | **74.89%** | 53.65% | 0.30% | 748.9 |

- **Control Tokens (PP 6):** Trên cùng 1 mô hình `Qwen3-0.6B LoRA`, `<casual>` giữ nguyên **95.7%** teencode còn `<formal>` chỉ giữ **5.1%** (mở rộng **94.9%** — chênh lệch kiểm soát **90.6 điểm phần trăm**).
- **Prompt Lookup Decoding (PP 4):** Tăng tốc thực tế **1.73× (P50)** và **2.41× (P95)** trên `Qwen3-0.6B LoRA`.

---

## 2. Chạy thử ngay (Phase 2: Web Studio & Chrome Extension)

### 2.0. Tải sẵn trọng số đã huấn luyện (GitHub Release [`v1.0.0`](https://github.com/pnthuc/vitelex-slm/releases/tag/v1.0.0))
Giải nén thẳng vào thư mục gốc của repo (tự tạo đúng `outputs/kaggle_stage1/` và `outputs/kaggle_stage2/`):
```powershell
gh release download v1.0.0 -R pnthuc/vitelex-slm -D .
Expand-Archive stage1-bamibert-softmasked-onnx-int8.zip -DestinationPath . -Force
Expand-Archive stage1-visobert-softmasked-onnx-int8.zip -DestinationPath . -Force
Expand-Archive stage2-lora-adapters.zip -DestinationPath . -Force
```

### 2.1. Chạy Web Studio cục bộ (`http://127.0.0.1:8787`)
```powershell
pip install -r requirements.txt fastapi uvicorn
python demo/server.py --port 8787
```
* Tự động nạp các checkpoint ONNX INT8 trong `outputs/kaggle_stage1/` (~25–50 ms thuần CPU) và hỗ trợ bật trực tiếp Stage 2 LoRA cục bộ (`Qwen3-0.6B LoRA +PLD` / `ViT5-base LoRA` trong `outputs/kaggle_stage2/`) — **100% offline, không cần API key**. Nếu chưa tải weights, server tự fallback sang `Stage1-Stat`.
* Mở `http://127.0.0.1:8787` để gõ thử trực tiếp, chuyển đổi `Casual` / `Formal`, bật/tắt Stage 2 Slow Path cục bộ, soi từng token sửa và xác suất phát hiện lỗi `Detector p_err`.

### 2.2. Cài Chrome Extension (sửa trực tiếp trong mọi ô nhập liệu)
1. Giữ `python demo/server.py` đang chạy cục bộ.
2. Mở Chrome → `chrome://extensions` → bật **Developer mode** → bấm **Load unpacked** → chọn thư mục `extension/`.
3. Đặt con trỏ vào bất kỳ ô chat/email/textarea nào (Facebook, Gmail, Notion, GitHub...):
   - Nhấn `Alt + Shift + V` để khôi phục theo chế độ đang chọn trong popup (`Casual` hoặc `Formal`).
   - Nhấn `Alt + Shift + F` để chuẩn hóa ngay sang `Formal`.

---

## 3. Kiểm thử & Tái lập quy trình huấn luyện (Phase 1)

### Kiểm thử đơn vị
```powershell
python -m unittest discover -s tests -v
```

### Cấu hình API Key an toàn (không bao giờ commit `.env`)
```powershell
Copy-Item .env.example .env
```
Điền `FIT_AI_API_KEYS` (hoặc `OPENAI_API_KEY`) vào `.env`.

### Tái lập dữ liệu & huấn luyện
1. **Chuẩn bị benchmark & dữ liệu 4 miền (0% rò rỉ eval):** `scripts/prepare_official_benchmarks.py`, `scripts/fetch_extra_domains.py`, `scripts/generate_bilingual_chat.py`, `scripts/build_teacher_dataset.py`, `scripts/assemble_multidomain_data.py`.
2. **Huấn luyện Stage 1 (Fast Path ONNX INT8) trên Kaggle GPU:** `scripts/train_stage1.py`, `kaggle/run_stage1_kaggle.py`.
3. **Huấn luyện Stage 2 (LoRA `<casual>`/`<formal>` + PLD) trên Kaggle GPU:** `scripts/train_stage2_lora.py`, `kaggle/run_stage2_kaggle.py`.
4. **Đánh giá Full Cascade, Control Token & Ablation:** `scripts/benchmark_cascade.py`, `kaggle/run_cascade_eval_kaggle.py`.
