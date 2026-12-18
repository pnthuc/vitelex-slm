"""Kaggle Account #2 GPU Runner: Final VSEC (9,341) & Cascade Evaluation for Qwen3-1.7B LoRA v2 (Epoch 2).

Mounts:
  - `nguynlminhqun/vitelex-slm-stage1-v2` (Soft-Masked BamiBERT v2 & ViSoBERT v2 ONNX INT8)
  - `nguynlminhqun/vitelex-slm-qwen17b-ep2-eval` (code, benchmarks, and Ep2 `ckpt_qwen3_17b_lora_v2`, ~67 MB)

Writes `/kaggle/working/qwen17b_ep2_vsec_cascade.md` incrementally:
  1. Full Cascade `BamiBERT v2` & `ViSoBERT v2` + `Qwen3-1.7B Ep2` on BLIND `ViLexNorm Test` (1,045)
  2. Full Cascade `BamiBERT v2 + Qwen3-1.7B Ep2` on `Stress14` (700)
  3. Full Cascade `BamiBERT v2 + Qwen3-1.7B Ep2` (`tau=0.90`) on BLIND `VSEC Test` (9,341)
  4. Standalone `Stage2 Only: Qwen3-1.7B Ep2 (+PLD)` on BLIND `VSEC Test` (9,341)
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")


def find_dir_containing(marker_file: str, name_hint: str) -> Path:
    inp = Path("/kaggle/input")
    for p in inp.rglob(marker_file):
        if name_hint in str(p.parent):
            return p.parent
    ext = Path("/tmp/qwen17b_ep2_eval_bundle")
    if not ext.exists():
        for zname in ("src.zip", "scripts.zip", "data.zip", "adapters.zip"):
            hits = list(inp.rglob(zname))
            if hits:
                sub = zname.replace(".zip", "")
                with zipfile.ZipFile(hits[0]) as zf:
                    top = {Path(n).parts[0] for n in zf.namelist() if Path(n).parts}
                    tgt = ext if top == {sub} else (ext / sub)
                    tgt.mkdir(parents=True, exist_ok=True)
                    zf.extractall(tgt)
    for p in ext.rglob(marker_file):
        if name_hint in str(p.parent):
            return p.parent
    raise FileNotFoundError(f"Could not locate `{marker_file}` matching `{name_hint}`")


def main() -> None:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers==4.57.6", "huggingface-hub==0.36.2", "tokenizers==0.22.2",
            "peft==0.18.1", "accelerate>=1.0.0", "sentencepiece", "onnxruntime>=1.19.0",
        ],
        check=True,
    )

    code_root = find_dir_containing("cascade.py", "src").parent
    s1_bami = find_dir_containing("model_int8.onnx", "bamibert_softmasked_v2")
    s1_viso = find_dir_containing("model_int8.onnx", "visobert_softmasked_v2")
    s2_q17 = find_dir_containing("adapter_model.safetensors", "qwen3_17b_lora_v2")
    print(f"[Assets]\n  code={code_root}\n  s1_bami={s1_bami}\n  s1_viso={s1_viso}\n  s2_q17_ep2={s2_q17}", flush=True)

    sys.path.insert(0, str(code_root))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import json
    from scripts.benchmark_cascade import load_eval_rows, run_eval
    from src.candidate_generator import VietnameseCandidateGenerator
    from src.cascade import ViTelexCascade
    from src.evaluate import compute_metrics
    from src.soft_masked_restorer import ConstrainedStage1Scorer
    from src.stage2_slm import Stage2SLM

    report = WORK / "qwen17b_ep2_vsec_cascade.md"
    report.write_text("# Qwen3-1.7B LoRA v2 (Epoch 2, eval_loss=0.1473) — Full Cascade & VSEC (9,341) Results\n\n", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with report.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def fmt_row(name: str, m, slow_rate: float) -> str:
        return (
            f"| {name} | {m.precision*100:.2f}% | {m.recall*100:.2f}% | "
            f"**{m.f05*100:.2f}%** | **{m.err*100:.2f}%** | {m.exact_match*100:.2f}% | "
            f"{m.over_correction_rate*100:.2f}% | {slow_rate*100:.1f}% | "
            f"{m.latency_p50_ms:.1f} / {m.latency_p95_ms:.1f} |"
        )

    vln_test = load_eval_rows(code_root / "data/benchmarks/vilexnorm_test.jsonl", "formal")
    vsec_test = load_eval_rows(code_root / "data/benchmarks/vsec_test.jsonl", "formal")
    stress14_rows = [
        json.loads(line)
        for line in (code_root / "data/benchmarks/stress14_test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    gen = VietnameseCandidateGenerator()
    s1_bami_sc = ConstrainedStage1Scorer(s1_bami, backend="onnx")
    s1_viso_sc = ConstrainedStage1Scorer(s1_viso, backend="onnx")
    q17_slm = Stage2SLM("Qwen/Qwen3-1.7B", arch="causal", lora_adapter_dir=s2_q17, use_pld=True)
    q17_slm.correct("hnay t di an pho bo ko", mode="formal")

    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for s1_name, s1_sc in (("BamiBERT v2", s1_bami_sc), ("ViSoBERT v2", s1_viso_sc)):
        cas = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_sc, stage2_slm=q17_slm, cascade_tau=0.90, cascade_min_tau=0.65)
        m, sl = run_eval(vln_test, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"ViLexNorm Test: Full Cascade {s1_name} + Qwen3-1.7B Ep2 (tau=0.90)", m, sl))

    cas_st = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q17_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    ins, tgs, prs, lats = [], [], [], []
    slow_n = 0
    for r in stress14_rows:
        res = cas_st.normalize(r["input"], mode=r.get("mode", "formal"))
        ins.append(r["input"]); tgs.append(r["target"]); prs.append(res.normalized); lats.append(res.latency_ms)
        slow_n += int(res.used_slow_path)
    m_st = compute_metrics(ins, tgs, prs, lats)
    log(fmt_row("Stress14 (700): Full Cascade BamiBERT v2 + Qwen3-1.7B Ep2 (tau=0.90)", m_st, slow_n / max(len(stress14_rows), 1)))

    cas_vsec = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q17_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    m_vc, sl_vc = run_eval(vsec_test, lambda t, c=cas_vsec: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
    log(fmt_row("VSEC Test (9,341): Full Cascade BamiBERT v2 + Qwen3-1.7B Ep2 (tau=0.90)", m_vc, sl_vc))

    m_vs, _ = run_eval(vsec_test, lambda t: (lambda r: (r.text, r.latency_ms, True))(q17_slm.correct(t, mode="formal")))
    log(fmt_row("VSEC Test (9,341): Stage2 Only Qwen3-1.7B Ep2 (+PLD)", m_vs, 1.0))

    log("\n[DONE] Qwen3-1.7B Ep2 VSEC & Cascade results saved.")


if __name__ == "__main__":
    main()
