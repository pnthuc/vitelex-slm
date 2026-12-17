"""Kaggle Account #2 GPU Runner: Train Stage 2 LoRA (`<casual>`/`<formal>`) + PLD & Public Baselines.

Runs cleanly on Kaggle T4/P100 GPU with `vitelex-slm-bundle` attached (supports both
`/kaggle/input/<slug>` and `/kaggle/input/datasets/<user>/<slug>`, unpacked or `.zip`).
Uses 100% open/ungated HuggingFace models (`VietAI/vit5-base`, `Qwen/Qwen3-0.6B`,
`nrl-ai/vn-spell-correction-small`, `bmd1905/vietnamese-correction-v2`) — zero HF_TOKEN required!
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")


def locate_bundle() -> Path:
    inp = Path("/kaggle/input")
    if inp.exists():
        print("[Input scan]", [str(p) for p in list(inp.rglob("*"))[:25]], flush=True)
        for m in inp.rglob("stage2_slm.py"):
            cand = m.parents[1]
            if (cand / "scripts/train_stage2_lora.py").exists() and (cand / "data/final/train_stage2.jsonl").exists():
                return cand
        zips = list(inp.rglob("src.zip"))
        if zips:
            zdir = zips[0].parent
            out = Path("/tmp/vitelex_bundle")
            out.mkdir(parents=True, exist_ok=True)
            for name in ("src", "scripts", "data"):
                zp = zdir / f"{name}.zip"
                if zp.exists():
                    with zipfile.ZipFile(zp) as zf:
                        top = {Path(n).parts[0] for n in zf.namelist() if Path(n).parts}
                        target = out if top == {name} else (out / name)
                        target.mkdir(parents=True, exist_ok=True)
                        zf.extractall(target)
            if (out / "scripts/train_stage2_lora.py").exists():
                return out
    raise FileNotFoundError(f"Could not locate ViTelex bundle under /kaggle/input! Found: {list(inp.rglob('*'))[:30] if inp.exists() else []}")


BUNDLE = locate_bundle()
print(f"[Bundle] Using {BUNDLE}", flush=True)
os.environ["PYTHONPATH"] = str(BUNDLE)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run(cmd: list[str], log_file: Path | None = None) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    lines: list[str] = []
    with subprocess.Popen(cmd, cwd=str(BUNDLE), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        rc = proc.wait()
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"\n### CMD: {' '.join(cmd)}\n\n")
            f.writelines(lines)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def main() -> None:
    # Pin transformers 4.57.6 (<5.0): supports Qwen3 (>=4.51) AND avoids transformers 5.x SentencePiece Unigram crash (ViT5)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.6",
            "huggingface-hub==0.36.2",
            "tokenizers==0.22.2",
            "peft==0.18.1",
            "datasets==3.6.0",
            "accelerate>=1.0.0",
            "sentencepiece",
        ]
    )

    tr = str(BUNDLE / "data/final/train_stage2.jsonl")
    dv = str(BUNDLE / "data/final/dev_stage2.jsonl")
    vln_test = str(BUNDLE / "data/benchmarks/vilexnorm_test.jsonl")
    vsec_test = str(BUNDLE / "data/benchmarks/vsec_test.jsonl")
    report = WORK / "stage2_results.md"

    # 1. Fine-tune VietAI/vit5-base LoRA (ungated Vietnamese Seq2Seq, dual-mode <casual>/<formal>) + PLD check
    vit5_dir = str(WORK / "ckpt_vit5_lora")
    run(
        [
            sys.executable,
            "scripts/train_stage2_lora.py",
            "--arch", "seq2seq",
            "--model-id", "VietAI/vit5-base",
            "--train-jsonl", tr,
            "--val-jsonl", dv,
            "--epochs", "2",
            "--batch-size", "8",
            "--grad-accum", "4",
            "--output-dir", vit5_dir,
        ],
        log_file=report,
    )

    # 2. Fine-tune Qwen/Qwen3-0.6B LoRA (ungated modern causal SLM, dual-mode <casual>/<formal>) + PLD check
    qwen_dir = str(WORK / "ckpt_qwen3_06b_lora")
    run(
        [
            sys.executable,
            "scripts/train_stage2_lora.py",
            "--arch", "causal",
            "--model-id", "Qwen/Qwen3-0.6B",
            "--train-jsonl", tr,
            "--val-jsonl", dv,
            "--epochs", "1",
            "--batch-size", "8",
            "--grad-accum", "4",
            "--output-dir", qwen_dir,
        ],
        log_file=report,
    )

    # 3. Full ViLexNorm Test (N=1,045): ViT5 LoRA (No PLD vs +PLD), Qwen3-0.6B LoRA (No PLD vs +PLD), Nom-small & bmd1905
    if Path(vln_test).exists():
        run(
            [
                sys.executable,
                "scripts/benchmark_cascade.py",
                "--data", vln_test,
                "--mode", "formal",
                "--skip-stage1-ablations",
                "--stage2-model", "VietAI/vit5-base",
                "--stage2-arch", "seq2seq",
                "--stage2-lora", vit5_dir,
                "--include-nom",
                "--include-bmd",
            ],
            log_file=report,
        )
        run(
            [
                sys.executable,
                "scripts/benchmark_cascade.py",
                "--data", vln_test,
                "--mode", "formal",
                "--skip-stage1-ablations",
                "--stage2-model", "Qwen/Qwen3-0.6B",
                "--stage2-arch", "causal",
                "--stage2-lora", qwen_dir,
            ],
            log_file=report,
        )

    # 4. Full VSEC Test (N=9,341): ViT5 LoRA (+PLD) & public baselines (`--no-pld-ablation` saves redundant pass)
    if Path(vsec_test).exists():
        run(
            [
                sys.executable,
                "scripts/benchmark_cascade.py",
                "--data", vsec_test,
                "--mode", "formal",
                "--skip-stage1-ablations",
                "--no-pld-ablation",
                "--stage2-model", "VietAI/vit5-base",
                "--stage2-arch", "seq2seq",
                "--stage2-lora", vit5_dir,
                "--include-nom",
            ],
            log_file=report,
        )

    print(f"\n[DONE] Stage 2 LoRA checkpoints & results saved under {WORK}", flush=True)


if __name__ == "__main__":
    main()
