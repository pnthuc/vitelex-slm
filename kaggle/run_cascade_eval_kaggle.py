"""Kaggle Final Evaluation Runner: Full Two-Stage Cascade, Tau Tuning, Control Tokens (<casual>/<formal>), & Ablations.

Combines:
  - Stage 1 ONNX INT8 checkpoints from `<kaggle_user_1>/vitelex-slm-stage-1-fastpath`
  - Stage 2 LoRA adapters (`ckpt_qwen3_06b_lora`, `ckpt_vit5_lora`) + updated `src/` from `<kaggle_user_1>/vitelex-slm-cascade-bundle`

Produces publication-ready Markdown report at `/kaggle/working/final_paper_tables.md`:
  1. Dev Tau Sweep (`vilexnorm_dev.jsonl`, N=1,050) -> selects optimal Cascade routing threshold (0% test tuning!)
  2. Full Two-Stage Cascade on Blind `ViLexNorm Test` (N=1,045)
  3. Qwen3-0.6B LoRA (+PLD) & Full Two-Stage Cascade on Blind `VSEC Test` (N=9,341)
  4. Control Token (`<casual>` vs `<formal>`) Quantitative Proof on `dev_stage2.jsonl` (N=4,351)
  5. Component Ablation Table (Reverse-Telex, QWERTY 2D, Confidence Gate)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")


def find_file(name: str) -> Path:
    hits = list(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(f"Missing `{name}` under /kaggle/input! Tree: {list(Path('/kaggle/input').rglob('*'))[:40]}")
    return hits[0]


def locate_assets() -> tuple[Path, Path, Path, Path]:
    # Updated code & benchmarks live in `vitelex-slm-cascade-bundle`
    src_marker = find_file("cascade.py")
    code_root = src_marker.parents[1]
    s1_bami = find_file("ckpt_bamibert_softmasked")
    s1_viso = find_file("ckpt_visobert_softmasked")
    s2_qwen = find_file("ckpt_qwen3_06b_lora")
    s2_vit5 = find_file("ckpt_vit5_lora")
    print(f"[Assets] code={code_root}\n  s1_bami={s1_bami}\n  s1_viso={s1_viso}\n  s2_qwen={s2_qwen}\n  s2_vit5={s2_vit5}", flush=True)
    return code_root, s1_bami, s1_viso, s2_qwen, s2_vit5


def main() -> None:
    # Pin transformers 4.57.6 + peft 0.18.1 + onnxruntime (matches training environment 100%)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers==4.57.6", "huggingface-hub==0.36.2", "tokenizers==0.22.2",
            "peft==0.18.1", "accelerate>=1.0.0", "sentencepiece", "onnxruntime>=1.19.0",
        ],
        check=True,
    )

    code_root, s1_bami, s1_viso, s2_qwen, s2_vit5 = locate_assets()
    sys.path.insert(0, str(code_root))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import json
    from scripts.benchmark_cascade import load_eval_rows, run_eval
    from src.candidate_generator import VietnameseCandidateGenerator
    from src.cascade import ViTelexCascade
    from src.evaluate import compute_metrics
    from src.soft_masked_restorer import ConstrainedStage1Scorer
    from src.stage2_slm import Stage2SLM
    from src.teencode_lexicon import PRESERVED_TEENCODE_TOKENS

    report = WORK / "final_paper_tables.md"
    report.write_text("# ViTelex-SLM — Final Publication Tables (Two-Stage Cascade, Control Tokens & Ablations)\n", encoding="utf-8")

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

    vln_dev = load_eval_rows(code_root / "data/benchmarks/vilexnorm_dev.jsonl", "formal")
    vln_test = load_eval_rows(code_root / "data/benchmarks/vilexnorm_test.jsonl", "formal")
    vsec_test = load_eval_rows(code_root / "data/benchmarks/vsec_test.jsonl", "formal")
    dev_s1 = load_eval_rows(code_root / "data/final/dev_stage1.jsonl", "casual")

    gen = VietnameseCandidateGenerator()
    s1_bami_scorer = ConstrainedStage1Scorer(s1_bami, backend="onnx")
    s1_viso_scorer = ConstrainedStage1Scorer(s1_viso, backend="onnx")

    # =========================================================================
    # 1. Load Stage 2 Qwen3-0.6B LoRA (+PLD) & Sweep Cascade `tau` on ViLexNorm DEV (NEVER Test!)
    # =========================================================================
    log("\n## 1. Cascade Routing Threshold (`tau`) Sweep on `ViLexNorm Dev` (N=1,050, formal)\n")
    log("| Config (`Soft-Masked BamiBERT ONNX` + `Qwen3-0.6B LoRA +PLD`) | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    qwen_slm = Stage2SLM("Qwen/Qwen3-0.6B", arch="causal", lora_adapter_dir=s2_qwen, use_pld=True)
    # Warmup GPU
    qwen_slm.correct("hnay t di an pho bo ko", mode="formal")

    best_tau, best_min_tau, best_dev_f05 = 0.85, 0.55, -1.0
    for tau, min_tau in [(0.75, 0.45), (0.85, 0.55), (0.90, 0.65), (0.94, 0.72), (0.98, 0.85)]:
        cas = ViTelexCascade(
            candidate_generator=gen,
            stage1_scorer=s1_bami_scorer,
            stage2_slm=qwen_slm,
            cascade_tau=tau,
            cascade_min_tau=min_tau,
        )
        m, slow = run_eval(vln_dev, lambda t, c=cas: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"Cascade (tau={tau:.2f}, min_tau={min_tau:.2f})", m, slow))
        if m.f05 > best_dev_f05:
            best_dev_f05, best_tau, best_min_tau = m.f05, tau, min_tau

    log(f"\n> Selected optimal threshold on Dev: `tau={best_tau:.2f}`, `min_tau={best_min_tau:.2f}` (Dev F0.5={best_dev_f05*100:.2f}%)\n")

    # =========================================================================
    # 2. Full Two-Stage Cascade on BLIND `ViLexNorm Test` (N=1,045, formal)
    # =========================================================================
    log("\n## 2. Full Two-Stage Cascade on BLIND `ViLexNorm Test` (N=1,045, formal)\n")
    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for s1_name, s1_sc in (("Soft-Masked BamiBERT", s1_bami_scorer), ("Soft-Masked ViSoBERT", s1_viso_scorer)):
        # Fast Path Only
        cas_s1 = ViTelexCascade(candidate_generator=gen, stage1_scorer=s1_sc)
        m1, sl1 = run_eval(vln_test, lambda t, c=cas_s1: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"Stage1 Only: {s1_name} (ONNX INT8)", m1, sl1))

        # Full Cascade (optimal Dev tau)
        cas_full = ViTelexCascade(
            candidate_generator=gen,
            stage1_scorer=s1_sc,
            stage2_slm=qwen_slm,
            cascade_tau=best_tau,
            cascade_min_tau=best_min_tau,
        )
        mf, slf = run_eval(vln_test, lambda t, c=cas_full: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"Full Cascade: {s1_name} + Qwen3-0.6B (+PLD, tau={best_tau:.2f})", mf, slf))

        # Balanced Fast-Heavy Cascade (tau=0.85, min_tau=0.55) if different from best_tau
        if (best_tau, best_min_tau) != (0.85, 0.55):
            cas_bal = ViTelexCascade(
                candidate_generator=gen,
                stage1_scorer=s1_sc,
                stage2_slm=qwen_slm,
                cascade_tau=0.85,
                cascade_min_tau=0.55,
            )
            mb, slb = run_eval(vln_test, lambda t, c=cas_bal: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
            log(fmt_row(f"Full Cascade (Fast-Balanced): {s1_name} + Qwen3-0.6B (tau=0.85)", mb, slb))

    # =========================================================================
    # 3. Control Token (`<casual>` vs `<formal>`) Quantitative Proof (PP 6) on `dev_stage2.jsonl`
    # =========================================================================
    log("\n## 3. Control Token (`<casual>` vs `<formal>`) Quantitative Proof (PP 6) on `dev_stage2.jsonl`\n")
    dev_s2_rows = [json.loads(l) for l in (code_root / "data/final/dev_stage2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prioritize informal/social/bilingual rows so teencode preservation vs expansion is directly measured
    casual_rows = [r for r in dev_s2_rows if r["mode"] == "casual" and r.get("domain") in ("social_distill", "bilingual")][:400]
    formal_rows = [r for r in dev_s2_rows if r["mode"] == "formal" and r.get("domain") in ("social_distill", "bilingual", "vilexnorm")][:400]

    log("| Model & Mode (Social/Bilingual Dev, N=400/mode) | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Teencode Preserved % |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mode_name, subset in (("casual", casual_rows), ("formal", formal_rows)):
        ins, tgs, prs, lats = [], [], [], []
        tc_total = tc_kept = 0
        for r in subset:
            inp, tgt = r["input"], r["target"]
            out = qwen_slm.correct(inp, mode=mode_name)
            ins.append(inp); tgs.append(tgt); prs.append(out.text); lats.append(out.latency_ms)
            pred_lows = set(out.text.lower().split())
            for w in inp.lower().split():
                if w in PRESERVED_TEENCODE_TOKENS:
                    tc_total += 1
                    if w in pred_lows:
                        tc_kept += 1
        ms = compute_metrics(ins, tgs, prs, lats)
        tc_rate = (tc_kept / max(tc_total, 1)) * 100.0
        log(
            f"| Qwen3-0.6B LoRA (`<{mode_name}>`) | {ms.precision*100:.2f}% | {ms.recall*100:.2f}% | "
            f"**{ms.f05*100:.2f}%** | **{ms.err*100:.2f}%** | {ms.exact_match*100:.2f}% | "
            f"{ms.over_correction_rate*100:.2f}% | **{tc_rate:.1f}%** ({tc_kept}/{tc_total}) |"
        )

    # =========================================================================
    # 4. Component Ablation Study (Table 2) on `dev_stage1` (N=2,120) & `ViLexNorm Test` (N=1,045)
    # =========================================================================
    log("\n## 4. Component Ablation Study (`Soft-Masked BamiBERT ONNX INT8`)\n")
    for dlabel, dpairs, dmode in (
        ("dev_stage1 (N=2,120, casual)", dev_s1, "casual"),
        ("ViLexNorm Test (N=1,045, formal)", vln_test, "formal"),
    ):
        log(f"\n### Ablation on {dlabel}\n")
        log("| Variant | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
        log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        ab_configs = [
            ("Full Stage 1 (Soft-Masked BamiBERT + Telex/QWERTY + Gate)", ViTelexCascade(gen, s1_bami_scorer)),
            ("w/o Reverse-Telex Rescue", ViTelexCascade(VietnameseCandidateGenerator(enable_reverse_telex=False), s1_bami_scorer)),
            ("w/o QWERTY 2D Weights", ViTelexCascade(VietnameseCandidateGenerator(enable_qwerty_weights=False), s1_bami_scorer)),
            ("w/o Confidence Gate", ViTelexCascade(gen, s1_bami_scorer, enable_confidence_gate=False)),
        ]
        for aname, acas in ab_configs:
            ma, sla = run_eval(dpairs, lambda t, c=acas, md=dmode: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode=md)))
            log(fmt_row(aname, ma, sla))

    # =========================================================================
    # 5. Full Blind `VSEC Test` (N=9,341): Full Two-Stage Cascade (BamiBERT ONNX + Qwen3-0.6B / ViT5)
    # =========================================================================
    log("\n## 5. Full Two-Stage Cascade on BLIND `VSEC Test` (N=9,341, formal)\n")
    log("| Hệ thống | P | R | **F0.5** | **ERR** | Exact | Over-Corr ↓ | Slow % | Lat P50/P95 (ms) |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    # 5a. Full Cascade: Soft-Masked BamiBERT + Qwen3-0.6B (+PLD) at 2 operating points (fast ~15-20% slow vs accurate)
    for tag, tau, min_tau in (("Fast-Balanced", 0.90, 0.55), ("High-Accuracy", 0.96, 0.72)):
        cas_vsec_q = ViTelexCascade(
            candidate_generator=gen,
            stage1_scorer=s1_bami_scorer,
            stage2_slm=qwen_slm,
            cascade_tau=tau,
            cascade_min_tau=min_tau,
        )
        mvq, slvq = run_eval(vsec_test, lambda t, c=cas_vsec_q: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"Full Cascade ({tag}): BamiBERT + Qwen3-0.6B (+PLD, tau={tau:.2f})", mvq, slvq))

    # 5a-standalone: Qwen3-0.6B LoRA (+PLD) standalone on FULL VSEC Test (N=9,341) for complete Table 1 parity
    mvq_only, slvq_only = run_eval(vsec_test, lambda t: (lambda r: (r.text, r.latency_ms, True))(qwen_slm.correct(t, mode="formal")))
    log(fmt_row("Stage2 Only: Qwen3-0.6B LoRA (+PLD)", mvq_only, slvq_only))

    # Free Qwen3 GPU memory before loading ViT5
    del qwen_slm
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5b. Full Cascade: Soft-Masked BamiBERT + ViT5-base LoRA (+PLD) on FULL VSEC Test (N=9,341)
    vit5_slm = Stage2SLM("VietAI/vit5-base", arch="seq2seq", lora_adapter_dir=s2_vit5, use_pld=True)
    vit5_slm.correct("môi trường sanh sạch đẹp", mode="formal")
    for tag, tau, min_tau in (("Fast-Balanced", 0.90, 0.55), ("High-Accuracy", 0.96, 0.72)):
        cas_vsec_t5 = ViTelexCascade(
            candidate_generator=gen,
            stage1_scorer=s1_bami_scorer,
            stage2_slm=vit5_slm,
            cascade_tau=tau,
            cascade_min_tau=min_tau,
        )
        mvt, slvt = run_eval(vsec_test, lambda t, c=cas_vsec_t5: (lambda r: (r.normalized, r.latency_ms, r.used_slow_path))(c.normalize(t, mode="formal")))
        log(fmt_row(f"Full Cascade ({tag}): BamiBERT + ViT5-base (+PLD, tau={tau:.2f})", mvt, slvt))

    log(f"\n[DONE] All publication tables written to {report}")


if __name__ == "__main__":
    main()
