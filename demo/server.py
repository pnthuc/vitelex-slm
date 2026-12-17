"""ViTelex-SLM Phase 2 Local Server: Web Studio + Chrome Extension API.

Run:
    python demo/server.py --port 8787
Open:
    http://127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional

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
from src.stage2_slm import Stage2Output, is_plausible_stage2_rewrite
from src.teacher_client import (
    EVAL_SYSTEM_PROMPT_CASUAL,
    EVAL_SYSTEM_PROMPT_FORMAL,
    MultiKeyLLMClient,
)

MODEL_SPECS = [
    ("bamibert_softmasked", "Soft-Masked BamiBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_bamibert_softmasked"),
    ("visobert_softmasked", "Soft-Masked ViSoBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_visobert_softmasked"),
    ("bamibert_dualhead", "Dual-Head BamiBERT (ONNX INT8)", ROOT / "outputs/kaggle_stage1/ckpt_bamibert_dualhead"),
]


class TeacherStage2Bridge:
    """Optional API Slow-Path fallback (only invoked when user enables Slow Path & Stage 1 is uncertain)."""

    def __init__(self, client: MultiKeyLLMClient) -> None:
        self.client = client

    def correct(self, text: str, mode: str = "casual") -> Stage2Output:
        t0 = time.perf_counter()
        sys_prompt = EVAL_SYSTEM_PROMPT_FORMAL if mode == "formal" else EVAL_SYSTEM_PROMPT_CASUAL
        pred, _, _ = self.client.chat_completion(
            messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}],
            temperature=0.0,
            max_tokens=256,
        )
        pred = pred.strip().splitlines()[0].strip() if pred.strip() else text
        reverted = False
        if not is_plausible_stage2_rewrite(text, pred, mode=mode):
            pred = text
            reverted = True
        return Stage2Output(
            text=pred,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            used_pld=False,
            reverted_by_guard=reverted,
        )


class NormalizeRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    mode: Literal["casual", "formal"] = "casual"
    model: str = "bamibert_softmasked"
    enable_slow_path: bool = False
    tau: float = Field(0.90, ge=0.50, le=0.99)
    min_tau: float = Field(0.65, ge=0.20, le=0.95)


class ModelRegistry:
    def __init__(self, load_onnx: bool = True) -> None:
        self.generator = VietnameseCandidateGenerator()
        self.scorers: Dict[str, object] = {}
        self.labels: Dict[str, str] = {}
        self.stage2_bridge: Optional[TeacherStage2Bridge] = None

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

        try:
            client = MultiKeyLLMClient.from_env("fit_ai", env_path=ROOT / ".env")
            self.stage2_bridge = TeacherStage2Bridge(client)
        except Exception:
            self.stage2_bridge = None

    @property
    def default_model(self) -> str:
        return next(iter(self.scorers.keys()))


def create_app(load_onnx: bool = True) -> FastAPI:
    app = FastAPI(title="ViTelex-SLM Local Studio", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    registry = ModelRegistry(load_onnx=load_onnx)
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
            "slow_path_available": registry.stage2_bridge is not None,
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
                "used_slow_path": False,
                "latency_ms": 0.0,
                "mean_confidence": 1.0,
                "min_confidence": 1.0,
                "edits": [],
            }

        cascade = ViTelexCascade(
            candidate_generator=registry.generator,
            stage1_scorer=registry.scorers[model_id],
            stage2_slm=registry.stage2_bridge if req.enable_slow_path else None,
            cascade_tau=req.tau,
            cascade_min_tau=req.min_tau,
        )
        try:
            res = cascade.normalize(req.text, mode=req.mode)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Normalization failed: {exc}") from exc

        return {
            "original": res.original,
            "normalized": res.normalized,
            "mode": res.mode,
            "model": model_id,
            "used_slow_path": res.used_slow_path,
            "latency_ms": res.latency_ms,
            "mean_confidence": res.mean_confidence,
            "min_confidence": res.min_confidence,
            "edits": [asdict(e) for e in res.edits],
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ViTelex-SLM Local Demo & Extension Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    import uvicorn

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
