"""ViTelex-SLM Phase 2 Local Server: 100% Offline Web Studio + Chrome Extension API.

Run:
    python demo/server.py --port 8787
Open:
    http://127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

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

MODEL_SPECS = [
    ("bamibert_softmasked", "Soft-Masked BamiBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_bamibert_softmasked"),
    ("visobert_softmasked", "Soft-Masked ViSoBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_visobert_softmasked"),
    ("bamibert_dualhead", "Dual-Head BamiBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_bamibert_dualhead"),
]

STAGE2_SPECS = [
    (
        "qwen3_06b_lora",
        "Slow Path: Qwen3-0.6B LoRA (+PLD, Offline)",
        "Qwen/Qwen3-0.6B",
        "causal",
        ROOT / "outputs/kaggle_stage2/ckpt_qwen3_06b_lora",
    ),
    (
        "vit5_base_lora",
        "Slow Path: ViT5-base LoRA (Offline)",
        "VietAI/vit5-base",
        "seq2seq",
        ROOT / "outputs/kaggle_stage2/ckpt_vit5_lora",
    ),
]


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

        if load_onnx:
            for key, label, ckpt_dir in MODEL_SPECS:
                if (ckpt_dir / "model_int8.onnx").exists() or (ckpt_dir / "model_fp32.onnx").exists():
                    self.scorers[key] = ConstrainedStage1Scorer(ckpt_dir, backend="onnx")
                    self.labels[key] = label

        # Always provide a zero-checkpoint statistical fallback so fresh clones still work
        corpus_path = ROOT / "data/final/clean_train_corpus.txt"
        if corpus_path.exists():
            sents = corpus_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:25000]
            self.scorers["stage1_stat"] = CorpusBigramScorer.from_corpus(sents, lexicon=self.generator.lexicon)
        else:
            self.scorers["stage1_stat"] = CorpusBigramScorer(lexicon=self.generator.lexicon)
        self.labels["stage1_stat"] = "Stage1-Stat (Corpus Bigram, no weights)"

        if enable_local_stage2 and importlib.util.find_spec("peft") is not None:
            # ViT5 legacy SentencePiece Unigram tokenizer requires transformers < 5.0
            tf_major = 4
            try:
                import importlib.metadata

                tf_major = int(importlib.metadata.version("transformers").split(".")[0])
            except Exception:
                pass
            for key, label, base_id, arch, adapter_dir in STAGE2_SPECS:
                if key == "vit5_base_lora" and tf_major >= 5:
                    continue
                if (adapter_dir / "adapter_model.safetensors").exists():
                    self.stage2_configs[key] = (label, base_id, arch, adapter_dir)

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
    app = FastAPI(title="ViTelex-SLM Local Studio", version="1.1.0")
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
