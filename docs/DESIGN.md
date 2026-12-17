# ViTelex-SLM — Bản Thiết Kế Nghiên Cứu (Giai đoạn 1: Research-First Clean Pipeline)

## 1. Mục tiêu & Phạm vi
Xây dựng hệ thống **khôi phục & chuẩn hóa văn bản tiếng Việt theo ngữ cảnh chạy thời gian thực** bằng Mô hình Ngôn ngữ Nhỏ (SLM), cài đặt đầy đủ **6 phương pháp cốt lõi** trên kiến trúc 2 tầng gọn sạch, không overfit vào từ điển viết tay, sẵn sàng xuất bảng thực nghiệm cho hội nghị (`VLSP`, `KSE`, `RIVF`, `SOICT`, `PACLIC`) và dễ cắm sang Giai đoạn 2 (Extension/Demo).

* **Goals:**
  * Triển khai đầy đủ và đo kiểm định lượng cả 6 phương pháp: (1) Reverse-Telex + QWERTY 2D Noisy Channel, (2) Soft-Masked BERT (BiGRU Detector + Soft-Masking Layer + Encoder Corrector), (3) Seq2Edit 1-pass Dual-Head + ONNX INT8, (4) Slow-Path SLM + Prompt Lookup Decoding (`PLD`), (5) Knowledge Distillation từ Teacher `Qwen-27B` + Synthetic Telex Noise, (6) Control Token `<casual>` / `<formal>`.
  * Đánh giá công bằng, không rò rỉ dữ liệu trên benchmark chuẩn (**ViLexNorm test**, **VSEC**) và tập chat/Telex thực tế độc lập.
  * Cung cấp 1 cổng API thống nhất `ViTelexCascade.normalize(text, mode) -> NormalizationResult` để Giai đoạn 2 (Extension/Overlay) cắm trực tiếp không cần sửa lõi.
* **Non-goals (Giai đoạn 1):** Không mang theo Chrome Extension, Windows Overlay, hay 700+ dòng rule vá tay của v2 vào repo này.
* **Anti-goals:** Tuyệt đối không dùng bảng bigram viết tay để đánh giá bài báo; không dùng LLM Teacher gán nhãn cho tập Test; không lưu API key vào Git/notebook.

## 2. Phương án đã chọn
* **Phương án A (Đã chốt):** Dựng mới sạch hoàn toàn, chỉ kế thừa 6 module nền đã kiểm chứng từ repo tham khảo (`vietnamese_phonology.py`, `telex_engine.py`, `qwerty_noise.py`, `teencode_lexicon.py`, `candidate_generator.py`, `evaluate.py`), dồn toàn bộ tài nguyên (3 key FIT-AI `Qwen-27B` × \$3/ngày + 2 tài khoản Kaggle GPU) vào dữ liệu chưng cất, huấn luyện và bảng thực nghiệm chuẩn.
* **Lý do không chọn dọn repo cũ hay làm ngay Phương án B:** Repo cũ (~14K dòng) chồng chéo v1/v2 và quá nhiều heuristic; Phương án B bắt buộc phải xong lõi AI thật của Phương án A trước.

## 3. Ánh xạ 6 Phương pháp → Mã nguồn (1-to-1)

| Phương pháp | Module cài đặt | Vai trò trong kiến trúc |
| :--- | :--- | :--- |
| **PP 1:** Reverse-Telex + QWERTY 2D + Noisy Channel | `src/telex_engine.py`, `src/qwerty_noise.py`, `src/candidate_generator.py` | Sinh tập ứng viên $\mathcal{C}(x_i)$ kích thước nhỏ (`< 1 ms`) trong không gian phím Telex. |
| **PP 2:** Soft-Masked BERT (Zhang et al., ACL 2020) | `src/soft_masked_restorer.py` (`architecture="soft_masked"`) | BiGRU Detector dự đoán $p_i \in [0, 1]$ → lớp `SoftMasking` trộn $p_i e_{\text{[MASK]}} + (1-p_i) e_i$ → `BamiBERT`/`ViSoBERT` Corrector. |
| **PP 3:** Seq2Edit 1-pass + Constrained Masking + ONNX | `src/soft_masked_restorer.py` (`architecture="dual_head"`), `scripts/train_stage1.py` | Baseline nội bộ so sánh trực tiếp với Soft-Masked BERT; 1 forward pass + nén ONNX INT8. |
| **PP 4:** Slow-Path SLM + Prompt Lookup Decoding | `src/stage2_slm.py`, `src/cascade.py` | Chỉ kích hoạt khi độ tự tin Tầng 1 `< tau`; bật thật `prompt_lookup_num_tokens` đo tốc độ thực tế. |
| **PP 5:** Knowledge Distillation + Synthetic Telex Noise | `src/teacher_client.py`, `scripts/build_teacher_dataset.py` | Dùng 3 key `Qwen-27B` (xoay vòng, prefix caching, max 3 req song song/key, backoff, custom `User-Agent`) tạo cặp `<casual>` & `<formal>` từ bình luận mạng xã hội thật, lọc trùng 0% với tập Test. |
| **PP 6:** Control Token `<casual>` vs `<formal>` | `scripts/build_teacher_dataset.py`, `scripts/train_stage2_lora.py`, `src/cascade.py` | Điều khiển thống nhất 2 phong cách giữ teencode (`casual`) và chuẩn hóa đầy đủ (`formal`). |

## 4. Phân bổ tài nguyên thực thi (3 key Qwen-27B + 2 tài khoản Kaggle)
1. **Local / CPU + 3 key Qwen-27B (\$9/ngày):**
   * Chạy `scripts/build_teacher_dataset.py` sinh ~40.000–60.000 cặp câu đa chế độ từ bình luận thật (`ViHSD`, `ViCTSD`, `UIT-VSFC`, `ViLexNorm train`) đã lọc sạch rò rỉ với `ViLexNorm test` & `VSEC`.
   * Chạy `scripts/eval_llm_baseline.py` lấy điểm baseline `Qwen-27B` (và tùy chọn `ChatGPT`) trên `ViLexNorm test` & `VSEC`.
2. **Kaggle Account #1 (Tầng 1 — Fast Path + ONNX INT8):**
   * Train & so sánh `Soft-Masked BamiBERT`, `Dual-Head BamiBERT`, `Soft-Masked ViSoBERT`, `PhoBERT-v2` với `--dynamic-noise`, chọn checkpoint theo **Val F0.5** + early stopping, xuất ONNX INT8.
3. **Kaggle Account #2 (Tầng 2 — Slow Path LoRA + PLD + Cascade Benchmark):**
   * Fine-tune LoRA `VietAI/vit5-base` (mở, không gated) và `Qwen/Qwen3-0.6B` trên dữ liệu chưng cất `<casual>`/`<formal>`, đối chiếu thêm 2 baseline mở (`nrl-ai/vn-spell-correction-small`, `bmd1905/vietnamese-correction-v2`).
   * Đo tốc độ `PLD=True` vs `PLD=False`, quét ngưỡng `tau` Cascade trên tập Dev, xuất đủ bảng **Main Results + Ablation Study + Latency P50/P95** trên `ViLexNorm test`, `VSEC` và tập Telex người thật gõ.
