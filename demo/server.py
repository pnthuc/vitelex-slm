"""ViTelex-SLM Phase 2 Local Server: 100% Offline Web Studio + Chrome Extension API.

Run:
    python demo/server.py --port 8787
Open:
    http://127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_generator import VietnameseCandidateGenerator
from src.cascade import CorpusBigramScorer, ViTelexCascade
from src.soft_masked_restorer import ConstrainedStage1Scorer
from src.stage2_slm import Stage2Output, Stage2SLM

# (id, base_label, v2_dir, v1_dir) — auto-prefers v2 checkpoints with seamless v1 fallback
MODEL_SPECS = [
    (
        "bamibert_softmasked",
        "Soft-Masked BamiBERT",
        ROOT / "outputs/kaggle_stage1_v2/ckpt_bamibert_softmasked_v2",
        ROOT / "outputs/kaggle_stage1/ckpt_bamibert_softmasked",
    ),
    (
        "visobert_softmasked",
        "Soft-Masked ViSoBERT",
        ROOT / "outputs/kaggle_stage1_v2/ckpt_visobert_softmasked_v2",
        ROOT / "outputs/kaggle_stage1/ckpt_visobert_softmasked",
    ),
    (
        "bamibert_dualhead",
        "Dual-Head BamiBERT",
        None,
        ROOT / "outputs/kaggle_stage1/ckpt_bamibert_dualhead",
    ),
]

# (id, base_label, hf_base_id, arch, v2_dir, v1_dir) — ViT5 first (3x faster on CPU, #1 VSEC)
STAGE2_SPECS = [
    (
        "vit5_base_lora",
        "ViT5-base LoRA",
        "VietAI/vit5-base",
        "seq2seq",
        ROOT / "outputs/kaggle_stage2_v2_vit5/ckpt_vit5_lora_v2",
        ROOT / "outputs/kaggle_stage2/ckpt_vit5_lora",
    ),
    (
        "qwen3_06b_lora",
        "Qwen3-0.6B LoRA (+PLD)",
        "Qwen/Qwen3-0.6B",
        "causal",
        ROOT / "outputs/kaggle_stage2_v2_qwen/ckpt_qwen3_06b_lora_v2",
        ROOT / "outputs/kaggle_stage2/ckpt_qwen3_06b_lora",
    ),
    (
        "qwen3_17b_lora",
        "Qwen3-1.7B LoRA (+PLD)",
        "Qwen/Qwen3-1.7B",
        "causal",
        ROOT / "outputs/kaggle_stage2_v2_qwen17b_ep2/ckpt_qwen3_17b_lora_v2",
        ROOT / "outputs/kaggle_stage2_v2_qwen17b/ckpt_qwen3_17b_lora_v2/_trainer_tmp/checkpoint-2214",
    ),
]

STRESS14_LABELS: Dict[str, str] = {
    "01_raw_telex": "01. Quên bật bộ gõ (Raw Telex)",
    "02_qwerty_sub": "02. Trượt phím kế bên (QWERTY)",
    "03_transposition": "03. Đảo thứ tự 2 phím",
    "04_drop_char_mod": "04. Rớt phím dấu / rớt chữ cuối",
    "05_key_insertion": "05. Kẹt phím / gõ dư chữ",
    "06_ime_english": "06. Bộ gõ ăn nhầm tiếng Anh",
    "07_missing_diacritics": "07. Mất dấu toàn bộ / một phần",
    "08_tone_confusion": "08. Nhầm thanh điệu (hỏi/ngã)",
    "09_regional_onset": "09. Phụ âm vùng miền (s/x, tr/ch, l/n)",
    "10_rhyme_coda": "10. Nhầm vần / âm cuối (n/ng, t/c)",
    "11_word_glue": "11. Dính từ / thiếu dấu cách",
    "12_word_split": "12. Tách nhầm 1 từ làm 2",
    "13_teencode_hybrid": "13. Teencode & Telex ghép lai",
    "14_clean_codeswitch": "14. Câu sạch & Code-switching (bẫy Over-Corr)",
}

_FALLBACK_SAMPLES: List[Dict[str, str]] = [
    {"id": "fb_01", "error_type": "01_raw_telex", "mode": "formal", "input": "Cais nayf lamf dduowcj khong banj", "target": "Cái này làm được không bạn"},
    {"id": "fb_06", "error_type": "06_ime_english", "mode": "formal", "input": "Mình mới fĩ bug trên ưeb và đẩy côde lên GitHub", "target": "Mình mới fix bug trên web và đẩy code lên GitHub"},
    {"id": "fb_11", "error_type": "11_word_glue", "mode": "formal", "input": "Hôm nay sinhviên đihọc đầy đủ rất đúng giờ.", "target": "Hôm nay sinh viên đi học đầy đủ rất đúng giờ."},
    {"id": "fb_12", "error_type": "12_word_split", "mode": "formal", "input": "Dự án này đã đ ược hoàn thành xuất sắc.", "target": "Dự án này đã được hoàn thành xuất sắc."},
    {"id": "fb_13", "error_type": "13_teencode_hybrid", "mode": "formal", "input": "sv đh năm cuối ko bít kq thi ntn nữa", "target": "sinh viên đại học năm cuối không biết kết quả thi như thế nào nữa"},
    {"id": "fb_14", "error_type": "14_clean_codeswitch", "mode": "casual", "input": "Tối nay push code lên GitHub rồi review PR giúp mình nhé.", "target": "Tối nay push code lên GitHub rồi review PR giúp mình nhé."},
]


def _load_stress14_pool() -> Dict[str, List[Dict[str, str]]]:
    pool: Dict[str, List[Dict[str, str]]] = {}
    p = ROOT / "data/benchmarks/stress14_test.jsonl"
    rows = []
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        rows = list(_FALLBACK_SAMPLES)
    for r in rows:
        cat = str(r.get("error_type", ""))
        if cat:
            pool.setdefault(cat, []).append(r)
    return pool


class _LazyStage2Proxy:
    """Delays loading local Stage 2 LoRA weights until Stage 1 actually escalates a hard sentence."""

    def __init__(self, registry: "ModelRegistry", stage2_id: str) -> None:
        self.registry = registry
        self.stage2_id = stage2_id
        self.last_output: Optional[Stage2Output] = None

    def correct(self, text: str, mode: str = "casual") -> Stage2Output:
        slm = self.registry.get_stage2(self.stage2_id)
        out = slm.correct(text, mode=mode)
        self.last_output = out
        return out


class NormalizeRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    mode: Literal["casual", "formal"] = "casual"
    model: str = "bamibert_softmasked"
    stage2_model: str = "off"
    enable_slow_path: bool = False
    force_stage2: bool = False
    tau: float = Field(0.90, ge=0.50, le=0.99)
    min_tau: float = Field(0.65, ge=0.20, le=0.95)


class ModelRegistry:
    def __init__(self, load_onnx: bool = True, enable_local_stage2: bool = True) -> None:
        self.generator = VietnameseCandidateGenerator()
        self.scorers: Dict[str, object] = {}
        self.labels: Dict[str, str] = {}
        self.stage2_configs: Dict[str, Tuple[str, str, str, Path]] = {}
        self._stage2_cache: Dict[str, Stage2SLM] = {}
        self._stage2_lock = threading.Lock()
        self.stress14_pool = _load_stress14_pool()

        if load_onnx:
            for key, base_label, v2_dir, v1_dir in MODEL_SPECS:
                chosen_dir: Optional[Path] = None
                ver = ""
                for cand_dir, tag in ((v2_dir, " v2"), (v1_dir, "")):
                    if cand_dir is not None and (
                        (cand_dir / "model_int8.onnx").exists() or (cand_dir / "model_fp32.onnx").exists()
                    ):
                        chosen_dir, ver = cand_dir, tag
                        break
                if chosen_dir is not None:
                    self.scorers[key] = ConstrainedStage1Scorer(chosen_dir, backend="onnx")
                    self.labels[key] = f"{base_label}{ver} (ONNX INT8)"

        # Always provide a zero-checkpoint statistical fallback so fresh clones still work
        corpus_path = ROOT / "data/final/clean_train_corpus.txt"
        if corpus_path.exists():
            sents = corpus_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:25000]
            self.scorers["stage1_stat"] = CorpusBigramScorer.from_corpus(sents, lexicon=self.generator.lexicon)
        else:
            self.scorers["stage1_stat"] = CorpusBigramScorer(lexicon=self.generator.lexicon)
        self.labels["stage1_stat"] = "Stage1-Stat (Corpus Bigram, no weights)"

        if enable_local_stage2 and importlib.util.find_spec("peft") is not None:
            for key, base_label, base_id, arch, v2_dir, v1_dir in STAGE2_SPECS:
                chosen_dir = None
                ver = ""
                for cand_dir, tag in ((v2_dir, " v2"), (v1_dir, " v1")):
                    if cand_dir is not None and (cand_dir / "adapter_model.safetensors").exists():
                        chosen_dir, ver = cand_dir, tag
                        break
                if chosen_dir is not None:
                    self.stage2_configs[key] = (
                        f"Slow Path: {base_label}{ver} (Offline)",
                        base_id,
                        arch,
                        chosen_dir,
                    )

    def get_stage2(self, stage2_id: str) -> Stage2SLM:
        with self._stage2_lock:
            if stage2_id not in self._stage2_cache:
                _, base_id, arch, adapter_dir = self.stage2_configs[stage2_id]
                self._stage2_cache[stage2_id] = Stage2SLM(
                    model_id_or_dir=base_id,
                    arch=arch,
                    lora_adapter_dir=adapter_dir,
                    use_pld=(arch == "causal"),
                    pld_num_tokens=5,
                    use_control_token=True,
                )
            return self._stage2_cache[stage2_id]

    @property
    def default_model(self) -> str:
        return next(iter(self.scorers.keys()))


def create_app(load_onnx: bool = True, enable_local_stage2: bool = True) -> FastAPI:
    app = FastAPI(title="ViTelex-SLM Local Studio", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    registry = ModelRegistry(load_onnx=load_onnx, enable_local_stage2=enable_local_stage2)
    index_html = Path(__file__).resolve().parent / "index.html"

    @app.get("/")
    def serve_ui():
        return FileResponse(index_html, headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "default_model": registry.default_model,
            "models": [{"id": k, "label": registry.labels[k]} for k in registry.scorers],
            "stage2_models": [
                {"id": k, "label": cfg[0], "loaded": k in registry._stage2_cache}
                for k, cfg in registry.stage2_configs.items()
            ],
            "slow_path_available": bool(registry.stage2_configs),
            "stress14_categories": [
                {"id": k, "label": STRESS14_LABELS.get(k, k), "count": len(registry.stress14_pool[k])}
                for k in sorted(registry.stress14_pool.keys())
            ],
        }

    @app.get("/api/random-test")
    def random_test(category: str = "all"):
        if not registry.stress14_pool:
            raise HTTPException(status_code=404, detail="No test samples available")
        if category != "all" and category in registry.stress14_pool:
            cat = category
        else:
            cat = random.choice(sorted(registry.stress14_pool.keys()))
        row = random.choice(registry.stress14_pool[cat])
        return {
            "id": row.get("id", ""),
            "category": cat,
            "category_label": STRESS14_LABELS.get(cat, cat),
            "mode": row.get("mode", "formal"),
            "input": row["input"],
            "target": row["target"],
        }

    @app.post("/api/normalize")
    def normalize(req: NormalizeRequest):
        model_id = req.model if req.model in registry.scorers else registry.default_model
        if not req.text.strip():
            return {
                "original": req.text,
                "normalized": req.text,
                "mode": req.mode,
                "model": model_id,
                "stage2_model": "off",
                "used_slow_path": False,
                "used_pld": False,
                "latency_ms": 0.0,
                "mean_confidence": 1.0,
                "min_confidence": 1.0,
                "edits": [],
            }

        stage2_id = req.stage2_model
        if stage2_id == "off" and req.enable_slow_path and registry.stage2_configs:
            stage2_id = next(iter(registry.stage2_configs.keys()))
        stage2_proxy = (
            _LazyStage2Proxy(registry, stage2_id)
            if stage2_id in registry.stage2_configs
            else None
        )

        if req.force_stage2 and stage2_proxy is not None:
            try:
                s2_out = stage2_proxy.correct(req.text, mode=req.mode)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Stage 2 normalization failed: {exc}") from exc
            return {
                "original": req.text,
                "normalized": s2_out.text,
                "mode": req.mode,
                "model": model_id,
                "stage2_model": stage2_id,
                "used_slow_path": True,
                "used_pld": bool(s2_out.used_pld),
                "reverted_by_guard": bool(s2_out.reverted_by_guard),
                "latency_ms": round(float(s2_out.latency_ms), 3),
                "mean_confidence": 1.0,
                "min_confidence": 1.0,
                "edits": [],
            }

        cascade = ViTelexCascade(
            candidate_generator=registry.generator,
            stage1_scorer=registry.scorers[model_id],
            stage2_slm=stage2_proxy,
            cascade_tau=req.tau,
            cascade_min_tau=req.min_tau,
        )
        try:
            res = cascade.normalize(req.text, mode=req.mode)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Normalization failed: {exc}") from exc

        s2_out = stage2_proxy.last_output if stage2_proxy is not None else None
        return {
            "original": res.original,
            "normalized": res.normalized,
            "mode": res.mode,
            "model": model_id,
            "stage2_model": stage2_id if stage2_proxy is not None else "off",
            "used_slow_path": res.used_slow_path,
            "used_pld": bool(s2_out.used_pld) if s2_out is not None else False,
            "reverted_by_guard": bool(s2_out.reverted_by_guard) if s2_out is not None else False,
            "latency_ms": res.latency_ms,
            "mean_confidence": res.mean_confidence,
            "min_confidence": res.min_confidence,
            "edits": [asdict(e) for e in res.edits],
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ViTelex-SLM 100% Offline Demo & Extension Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    import uvicorn

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
