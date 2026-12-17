"""Kaggle Account #2 GPU Runner (Stage 2 v2): ViT5-base LoRA v2 (4 epochs, r=32, Full Attention+FFN LoRA).

Trains on `data/final/train_stage2_v2.jsonl` (~141K rows, 0% eval leakage) with cosine schedule,
`group_by_length=True`, and `--t5-full-lora` (`q, k, v, o, wi, wo`), then benchmarks on:
  1. Independent 14-Error Stress Test (`stress14_test.jsonl`, N=700) + Control Token proof
  2. Blind `ViLexNorm Test` (N=1,045)
  3. Blind `VSEC Test` (N=9,341)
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
        for m in inp.rglob("stage2_slm.py"):
            cand = m.parents[1]
            if (cand / "scripts/train_stage2_lora.py").exists() and (cand / "data/final/train_stage2_v2.jsonl").exists():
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
            if (out / "data/final/train_stage2_v2.jsonl").exists():
                return out
    raise FileNotFoundError(f"Could not locate ViTelex v2 bundle under /kaggle/input!")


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
    run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers==4.57.6", "huggingface-hub==0.36.2",
            "tokenizers==0.22.2", "peft==0.18.1", "datasets==3.6.0",
            "accelerate>=1.0.0", "sentencepiece",
        ]
    )

    tr = str(BUNDLE / "data/final/train_stage2_v2.jsonl")
    dv = str(BUNDLE / "data/final/dev_stage2_v2.jsonl")
    vln_test = str(BUNDLE / "data/benchmarks/vilexnorm_test.jsonl")
    vsec_test = str(BUNDLE / "data/benchmarks/vsec_test.jsonl")
    stress14 = str(BUNDLE / "data/benchmarks/stress14_test.jsonl")
    dev_s2 = str(BUNDLE / "data/final/dev_stage2.jsonl")
    report = WORK / "stage2_vit5_v2_results.md"

    vit5_dir = str(WORK / "ckpt_vit5_lora_v2")
    run(
        [
            sys.executable, "scripts/train_stage2_lora.py",
            "--arch", "seq2seq",
            "--model-id", "VietAI/vit5-base",
            "--train-jsonl", tr,
            "--val-jsonl", dv,
            "--epochs", "4",
            "--lora-r", "32",
            "--t5-full-lora",
            "--lr", "3e-4",
            "--batch-size", "8",
            "--grad-accum", "4",
            "--group-by-length",
            "--output-dir", vit5_dir,
        ],
        log_file=report,
    )

    if Path(stress14).exists():
        run(
            [
                sys.executable, "scripts/eval_stress14.py",
                "--model-id", "VietAI/vit5-base",
                "--arch", "seq2seq",
                "--lora-dir", vit5_dir,
                "--stress-jsonl", stress14,
                "--dev-stage2", dev_s2,
            ],
            log_file=report,
        )

    if Path(vln_test).exists():
        run(
            [
                sys.executable, "scripts/benchmark_cascade.py",
                "--data", vln_test,
                "--mode", "formal",
                "--skip-stage1-ablations",
                "--no-pld-ablation",
                "--stage2-model", "VietAI/vit5-base",
                "--stage2-arch", "seq2seq",
                "--stage2-lora", vit5_dir,
            ],
            log_file=report,
        )

    if Path(vsec_test).exists():
        run(
            [
                sys.executable, "scripts/benchmark_cascade.py",
                "--data", vsec_test,
                "--mode", "formal",
                "--skip-stage1-ablations",
                "--no-pld-ablation",
                "--stage2-model", "VietAI/vit5-base",
                "--stage2-arch", "seq2seq",
                "--stage2-lora", vit5_dir,
            ],
            log_file=report,
        )

    print(f"\n[DONE] ViT5-base LoRA v2 saved to {vit5_dir} and report written to {report}", flush=True)


if __name__ == "__main__":
    main()
