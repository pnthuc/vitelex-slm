"""Kaggle Account #2 GPU Runner: Full Two-Stage Cascade Evaluation v2 (Paper-Ready Tables).

Combines:
  - Stage 1 v2 ONNX INT8 checkpoints mounted from `nguynlminhqun/vitelex-slm-stage1-v2`
  - Stage 2 v2 LoRA adapters (`ckpt_vit5_lora_v2`, `ckpt_qwen3_06b_lora_v2`, `ckpt_qwen3_17b_ep1`)
    + `src/`, `scripts/`, `data/benchmarks/` from `nguynlminhqun/vitelex-slm-cascade-v2-bundle`

Outputs `/kaggle/working/final_paper_tables_v2.md`:
  1. Stage 1 v2 ONNX INT8 Standalone (Full ViLexNorm 1,045 + Full VSEC 9,341 + Stress14 700)
  2. Dev Tau Sweep on `ViLexNorm Dev` (1,050) for BamiBERT v2 + {ViT5 v2, Qwen3-0.6B v2}
  3. Full Two-Stage Cascade v2 on BLIND `ViLexNorm Test` (1,045)
  4. Full Two-Stage Cascade v2 on `Stress14` (700)
  5. Full Two-Stage Cascade v2 on BLIND `VSEC Test` (9,341)
  6. Qwen3-1.7B LoRA v2 (Ep1, eval_loss=0.1590) Standalone & Cascade on Stress14, ViLexNorm, and VSEC
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")


def _extract_if_zip(zip_name: str, target_dir: Path) -> Path | None:
    hits = list(Path("/kaggle/input").rglob(zip_name))
    if not hits:
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(hits[0]) as zf:
        zf.extractall(target_dir)
    return target_dir


def find_dir_containing(marker_file: str, name_hint: str) -> Path:
    inp = Path("/kaggle/input")
    for p in inp.rglob(marker_file):
        if name_hint in str(p.parent):
            return p.parent
    # Fallback: extract zipped bundle if Kaggle kept zips compressed
    ext = Path("/tmp/cascade_v2_bundle")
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
    raise FileNotFoundError(f"Could not find `{marker_file}` matching `{name_hint}` under /kaggle/input or {ext}")


def main() -> None:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers==4.57.6", "huggingface-hub==0.36.2", "tokenizers==0.22.2",
            "peft==0.18.1", "accelerate>=1.0.0", "sentencepiece", "onnxruntime>=1.19.0",
        ],
        check=True,
    )

    code_src = find_dir_containing("cascade.py", "src")
    code_root = code_src.parent
    s1_bami = find_dir_containing("model_int8.onnx", "bamibert_softmasked_v2")
    s1_viso = find_dir_containing("model_int8.onnx", "visobert_softmasked_v2")
    s2_vit5 = find_dir_containing("adapter_model.safetensors", "vit5_lora_v2")
    s2_q06 = find_dir_containing("adapter_model.safetensors", "qwen3_06b_lora_v2")
    s2_q17 = find_dir_containing("adapter_model.safetensors", "qwen3_17b_ep1")

    print(
        f"[Assets]\n  code={code_root}\n  s1_bami={s1_bami}\n  s1_viso={s1_viso}\n"
        f"  s2_vit5={s2_vit5}\n  s2_q06={s2_q06}\n  s2_q17_ep1={s2_q17}",
        flush=True,
    )

    sys.path.insert(0, str(code_root))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import json
    import torch
    from scripts.benchmark_cascade import load_eval_rows, run_eval
    from src.candidate_generator import VietnameseCandidateGenerator
    from src.cascade import ViTelexCascade
    from src.evaluate import compute_metrics
    from src.soft_masked_restorer import ConstrainedStage1Scorer
    from src.stage2_slm import Stage2SLM

    report = WORK / "final_paper_tables_v2.md"
    report.write_text("# ViTelex-SLM v2 — Full Two-Stage Cascade & 14-Error Benchmark Tables\n", encoding="utf-8")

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

    def eval_stress14_rows(rows: list[dict], fn):
        ins, tgs, prs, lats = [], [], [], []
        slow_n = 0
        by_cat: dict[str, list[tuple[str, str, str, float]]] = {}
        for r in rows:
            pred, lat, used_s = fn(r["input"], r.get("mode", "formal"))
            ins.append(r["input"])
            tgs.append(r["target"])
            prs.append(pred)
            lats.append(lat)
            slow_n += int(used_s)
            by_cat.setdefault(r["error_type"], []).append((r["input"], r["target"], pred, lat))
        overall = compute_metrics(ins, tgs, prs, lats)
        return overall, slow_n / max(len(rows), 1), by_cat

    vln_dev = load_eval_rows(code_root / "data/benchmarks/vilexnorm_dev.jsonl", "formal")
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

    # =========================================================================
    # 1. Stage 1 v2 Standalone (Full ViLexNorm 1,045 + Full VSEC 9,341 + Stress14 700)
    # =========================================================================
    log("\n## 1. Stage 1 v2 ONNX INT8 Standalone (Full Blind Tests + Stress14)\n")
    log("| Mô hình Stage 1 v2 | Dataset | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for s1_name, s1_sc in (("Soft-Masked BamiBERT v2", s1_bami_sc), ("Soft-Masked ViSoBERT v2", s1_viso_sc)):
        cas_s1 = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_sc)
        for dname, drows in (("ViLexNorm Test (1,045)", vln_test), ("VSEC Test (9,341)", vsec_test)):
            m, sl = run_eval(drows, lambda t, c=cas_s1: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
            log(f"| {s1_name} | {dname} | {m.precision*100:.2f}% | {m.recall*100:.2f}% | **{m.f05*100:.2f}%** | **{m.err*100:.2f}%** | {m.exact_match*100:.2f}% | {m.over_correction_rate*100:.2f}% | 0.0% | {m.latency_p50_ms:.1f} / {m.latency_p95_ms:.1f} |")
        m_st, sl_st, _ = eval_stress14_rows(stress14_rows, lambda t, md, c=cas_s1: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode=md)))
        log(f"| {s1_name} | Stress14 (700) | {m_st.precision*100:.2f}% | {m_st.recall*100:.2f}% | **{m_st.f05*100:.2f}%** | **{m_st.err*100:.2f}%** | {m_st.exact_match*100:.2f}% | {m_st.over_correction_rate*100:.2f}% | 0.0% | {m_st.latency_p50_ms:.1f} / {m_st.latency_p95_ms:.1f} |")

    # =========================================================================
    # 2. Full Cascade v2 with ViT5-base LoRA v2
    # =========================================================================
    log("\n## 2. Full Two-Stage Cascade v2 — `Stage 1 v2 + ViT5-base LoRA v2`\n")
    vit5_slm = Stage2SLM("VietAI/vit5-base", arch="seq2seq", lora_adapter_dir=s2_vit5, use_pld=False)
    vit5_slm.correct("hnay t di an pho bo ko", mode="formal")

    log("### 2.1 Dev Tau Sweep (`ViLexNorm Dev`, N=1,050)\n")
    log("| Config (`BamiBERT v2 + ViT5 v2`) | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    best_vit5_tau, best_vit5_min, best_vit5_f05 = 0.90, 0.65, -1.0
    for tau, mtau in ((0.80, 0.50), (0.85, 0.55), (0.90, 0.65), (0.94, 0.72)):
        cas = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=vit5_slm, cascade_tau=tau, cascade_min_tau=mtau)
        m, sl = run_eval(vln_dev, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"tau={tau:.2f}, min_tau={mtau:.2f}", m, sl))
        if m.f05 > best_vit5_f05:
            best_vit5_f05, best_vit5_tau, best_vit5_min = m.f05, tau, mtau

    log(f"\n### 2.2 Blind Tests & Stress14 (`ViT5-base LoRA v2`, Dev-optimal `tau={best_vit5_tau:.2f}`)\n")
    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s1_name, s1_sc in (("BamiBERT v2", s1_bami_sc), ("ViSoBERT v2", s1_viso_sc)):
        cas = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_sc, stage2_slm=vit5_slm, cascade_tau=best_vit5_tau, cascade_min_tau=best_vit5_min)
        m, sl = run_eval(vln_test, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"ViLexNorm Test: {s1_name} + ViT5 v2 (tau={best_vit5_tau:.2f})", m, sl))
    cas_v_st = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=vit5_slm, cascade_tau=best_vit5_tau, cascade_min_tau=best_vit5_min)
    m_st, sl_st, _ = eval_stress14_rows(stress14_rows, lambda t, md, c=cas_v_st: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode=md)))
    log(fmt_row(f"Stress14 (700): BamiBERT v2 + ViT5 v2 (tau={best_vit5_tau:.2f})", m_st, sl_st))
    cas_v_vsec = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=vit5_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    m_vs, sl_vs = run_eval(vsec_test, lambda t, c=cas_v_vsec: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
    log(fmt_row("VSEC Test (9,341): BamiBERT v2 + ViT5 v2 (tau=0.90)", m_vs, sl_vs))

    del vit5_slm
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. Full Cascade v2 with Qwen3-0.6B LoRA v2 (+PLD)
    # =========================================================================
    log("\n## 3. Full Two-Stage Cascade v2 — `Stage 1 v2 + Qwen3-0.6B LoRA v2 (+PLD)`\n")
    q06_slm = Stage2SLM("Qwen/Qwen3-0.6B", arch="causal", lora_adapter_dir=s2_q06, use_pld=True)
    q06_slm.correct("hnay t di an pho bo ko", mode="formal")

    log("### 3.1 Dev Tau Sweep (`ViLexNorm Dev`, N=1,050)\n")
    log("| Config (`BamiBERT v2 + Qwen3-0.6B v2 +PLD`) | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    best_q06_tau, best_q06_min, best_q06_f05 = 0.90, 0.65, -1.0
    for tau, mtau in ((0.85, 0.55), (0.90, 0.65), (0.94, 0.72)):
        cas = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q06_slm, cascade_tau=tau, cascade_min_tau=mtau)
        m, sl = run_eval(vln_dev, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"tau={tau:.2f}, min_tau={mtau:.2f}", m, sl))
        if m.f05 > best_q06_f05:
            best_q06_f05, best_q06_tau, best_q06_min = m.f05, tau, mtau

    log(f"\n### 3.2 Blind Tests & Stress14 (`Qwen3-0.6B LoRA v2 +PLD`, Dev-optimal `tau={best_q06_tau:.2f}`)\n")
    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s1_name, s1_sc in (("BamiBERT v2", s1_bami_sc), ("ViSoBERT v2", s1_viso_sc)):
        cas = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_sc, stage2_slm=q06_slm, cascade_tau=best_q06_tau, cascade_min_tau=best_q06_min)
        m, sl = run_eval(vln_test, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"ViLexNorm Test: {s1_name} + Qwen3-0.6B v2 (+PLD, tau={best_q06_tau:.2f})", m, sl))
    cas_q_st = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q06_slm, cascade_tau=best_q06_tau, cascade_min_tau=best_q06_min)
    m_st, sl_st, _ = eval_stress14_rows(stress14_rows, lambda t, md, c=cas_q_st: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode=md)))
    log(fmt_row(f"Stress14 (700): BamiBERT v2 + Qwen3-0.6B v2 (+PLD, tau={best_q06_tau:.2f})", m_st, sl_st))
    cas_q_vsec = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q06_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    m_vs, sl_vs = run_eval(vsec_test, lambda t, c=cas_q_vsec: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
    log(fmt_row("VSEC Test (9,341): BamiBERT v2 + Qwen3-0.6B v2 (+PLD, tau=0.90)", m_vs, sl_vs))

    del q06_slm
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. Option B Scaling: Qwen3-1.7B LoRA v2 (Ep1, eval_loss=0.1590) Standalone + Cascade
    # =========================================================================
    log("\n## 4. Option B Scaling — `Qwen3-1.7B LoRA v2 (Ep1, eval_loss=0.1590, +PLD)`\n")
    q17_slm = Stage2SLM("Qwen/Qwen3-1.7B", arch="causal", lora_adapter_dir=s2_q17, use_pld=True)
    q17_slm.correct("hnay t di an pho bo ko", mode="formal")

    log("### 4.1 `Stress14` Per-Category Breakdown (`Qwen3-1.7B Ep1 +PLD`, N=700)\n")
    log("| Error Category | N | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Lat P50 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    m_17_st, _, by_cat17 = eval_stress14_rows(
        stress14_rows,
        lambda t, md: (lambda r: (r.text, r.latency_ms, True))(q17_slm.correct(t, mode=md)),
    )
    for cat in sorted(by_cat17.keys()):
        items = by_cat17[cat]
        mc = compute_metrics([x[0] for x in items], [x[1] for x in items], [x[2] for x in items], [x[3] for x in items])
        log(f"| `{cat}` | {len(items)} | {mc.precision*100:.2f}% | {mc.recall*100:.2f}% | **{mc.f05*100:.2f}%** | **{mc.err*100:.2f}%** | {mc.exact_match*100:.2f}% | {mc.over_correction_rate*100:.2f}% | {mc.latency_p50_ms:.1f} |")
    log(f"| **ALL 14 CATEGORIES** | **700** | {m_17_st.precision*100:.2f}% | {m_17_st.recall*100:.2f}% | **{m_17_st.f05*100:.2f}%** | **{m_17_st.err*100:.2f}%** | {m_17_st.exact_match*100:.2f}% | {m_17_st.over_correction_rate*100:.2f}% | {m_17_st.latency_p50_ms:.1f} |")

    log("\n### 4.2 Blind Tests (`Qwen3-1.7B Ep1 +PLD` Standalone & Full Cascade)\n")
    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    m_17_vln, _ = run_eval(vln_test, lambda t: (lambda r: (r.text, r.latency_ms, True))(q17_slm.correct(t, mode="formal")))
    log(fmt_row("ViLexNorm Test: Stage2 Only Qwen3-1.7B Ep1 (+PLD)", m_17_vln, 1.0))

    cas_17_vln = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q17_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    m_17_cvln, sl_17_cvln = run_eval(vln_test, lambda t, c=cas_17_vln: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
    log(fmt_row("ViLexNorm Test: Full Cascade BamiBERT v2 + Qwen3-1.7B Ep1 (tau=0.90)", m_17_cvln, sl_17_cvln))

    cas_17_vsec = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_bami_sc, stage2_slm=q17_slm, cascade_tau=0.90, cascade_min_tau=0.65)
    m_17_cvsec, sl_17_cvsec = run_eval(vsec_test, lambda t, c=cas_17_vsec: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
    log(fmt_row("VSEC Test (9,341): Full Cascade BamiBERT v2 + Qwen3-1.7B Ep1 (tau=0.90)", m_17_cvsec, sl_17_cvsec))

    log("\n[DONE] Complete v2 Two-Stage Cascade & Scaling Tables saved to /kaggle/working/final_paper_tables_v2.md")


if __name__ == "__main__":
    main()
