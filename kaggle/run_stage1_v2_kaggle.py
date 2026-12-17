"""Kaggle GPU Runner (Stage 1 v2): Retrain Soft-Masked BamiBERT v2 & ViSoBERT v2 (ONNX INT8)
with upgraded 14-error `qwerty_noise.py` (#5 key insertion + #10 regional rhyme/coda swaps).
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
        for m in inp.rglob("soft_masked_restorer.py"):
            cand = m.parents[1]
            if (cand / "scripts/train_stage1.py").exists() and (cand / "data/final/train_stage1.jsonl").exists():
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
            if (out / "data/final/train_stage1.jsonl").exists():
                return out
    raise FileNotFoundError("Could not locate ViTelex bundle under /kaggle/input!")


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
            "tokenizers==0.22.2", "onnx", "onnxruntime", "sentencepiece",
        ]
    )

    tr = str(BUNDLE / "data/final/train_stage1.jsonl")
    dv = str(BUNDLE / "data/final/dev_stage1.jsonl")
    vln_test = str(BUNDLE / "data/benchmarks/vilexnorm_test.jsonl")
    vsec_test = str(BUNDLE / "data/benchmarks/vsec_test.jsonl")
    report = WORK / "stage1_v2_results.md"

    configs = [
        ("Qualcomm-AI-Research/BamiBERT", "soft_masked", str(WORK / "ckpt_bamibert_softmasked_v2")),
        ("uitnlp/visobert", "soft_masked", str(WORK / "ckpt_visobert_softmasked_v2")),
    ]
    for backbone, arch, out_dir in configs:
        run(
            [
                sys.executable, "scripts/train_stage1.py",
                "--train-jsonl", tr,
                "--val-jsonl", dv,
                "--backbone", backbone,
                "--arch", arch,
                "--epochs", "5",
                "--batch-size", "32",
                "--dynamic-noise",
                "--export-onnx",
                "--output-dir", out_dir,
            ],
            log_file=report,
        )

    for ckpt in (str(WORK / "ckpt_bamibert_softmasked_v2"), str(WORK / "ckpt_visobert_softmasked_v2")):
        for bench in (vln_test, vsec_test):
            if Path(bench).exists():
                run(
                    [
                        sys.executable, "scripts/benchmark_cascade.py",
                        "--data", bench,
                        "--mode", "formal",
                        "--skip-stage1-ablations",
                        "--stage1-ckpt", ckpt,
                    ],
                    log_file=report,
                )

    print(f"\n[DONE] Stage 1 v2 ONNX INT8 models & results saved under {WORK}", flush=True)


if __name__ == "__main__":
    main()
