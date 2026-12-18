"""Kaggle Account #3 GPU Runner (Stage 2 v2 Ep2): Continue Qwen3-1.7B LoRA v2 from Epoch 1 (`eval_loss=0.1590`).

Mounts:
  - `phcthintng/vitelex-slm-bundle` (code + train_stage2_v2.jsonl + dev_stage2_v2.jsonl + benchmarks)
  - `phcthintng/vitelex-slm-qwen17b-ep1` (Epoch 1 adapter `ckpt_qwen3_17b_ep1`, 66.5 MB)

Runs 1 additional epoch (`lr=7.5e-5`, cosine decay, `seed=102`, `--fp16-base`) -> ~8h15m on T4,
saves `/kaggle/working/ckpt_qwen3_17b_lora_v2`, then benchmarks on:
  1. 14-Error Stress Test (`stress14_test.jsonl`, N=700) + Control Token `<casual>`/`<formal>`
  2. Blind `ViLexNorm Test` (N=1,045, +PLD)
Total runtime: ~9h10m (nearly 3h safety margin under Kaggle's 12h cap).
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")


def locate_bundle_and_ep1() -> tuple[Path, Path]:
    inp = Path("/kaggle/input")
    bundle: Path | None = None
    ep1_dir: Path | None = None

    if inp.exists():
        for m in inp.rglob("train_stage2_lora.py"):
            cand = m.parents[1]
            if (cand / "data/final/train_stage2_v2.jsonl").exists():
                bundle = cand
                break
        if bundle is None:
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
                    bundle = out

        for af in inp.rglob("adapter_model.safetensors"):
            ep1_dir = af.parent
            break
        if ep1_dir is None:
            for zp in inp.rglob("ckpt_qwen3_17b_ep1.zip"):
                out_a = Path("/tmp/qwen17b_ep1")
                out_a.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(out_a)
                hits = list(out_a.rglob("adapter_model.safetensors"))
                if hits:
                    ep1_dir = hits[0].parent
                    break

    if bundle is None or ep1_dir is None:
        raise FileNotFoundError(f"Missing bundle ({bundle}) or Ep1 adapter ({ep1_dir}) under /kaggle/input!")
    return bundle, ep1_dir


BUNDLE, EP1_DIR = locate_bundle_and_ep1()
print(f"[Assets] bundle={BUNDLE} | ep1_lora={EP1_DIR}", flush=True)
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
    stress14 = str(BUNDLE / "data/benchmarks/stress14_test.jsonl")
    dev_s2 = str(BUNDLE / "data/final/dev_stage2.jsonl")
    report = WORK / "stage2_qwen17b_v2_ep2_results.md"

    qwen_dir = str(WORK / "ckpt_qwen3_17b_lora_v2")
    run(
        [
            sys.executable, "scripts/train_stage2_lora.py",
            "--arch", "causal",
            "--model-id", "Qwen/Qwen3-1.7B",
            "--init-lora-dir", str(EP1_DIR),
            "--train-jsonl", tr,
            "--val-jsonl", dv,
            "--epochs", "1",
            "--lora-r", "16",
            "--lr", "7.5e-5",
            "--batch-size", "4",
            "--grad-accum", "8",
            "--group-by-length",
            "--fp16-base",
            "--seed", "102",
            "--output-dir", qwen_dir,
        ],
        log_file=report,
    )

    if Path(stress14).exists():
        run(
            [
                sys.executable, "scripts/eval_stress14.py",
                "--model-id", "Qwen/Qwen3-1.7B",
                "--arch", "causal",
                "--lora-dir", qwen_dir,
                "--stress-jsonl", stress14,
                "--dev-stage2", dev_s2,
                "--use-pld",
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
                "--stage2-model", "Qwen/Qwen3-1.7B",
                "--stage2-arch", "causal",
                "--stage2-lora", qwen_dir,
            ],
            log_file=report,
        )

    print(f"\n[DONE] Qwen3-1.7B LoRA v2 (Epoch 2) saved to {qwen_dir} and report written to {report}", flush=True)


if __name__ == "__main__":
    main()
