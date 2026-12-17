"""Kaggle Account #1 GPU Runner: Train & Benchmark Stage 1 Fast Path (Soft-Masked vs Dual-Head + ONNX INT8).

Runs cleanly on Kaggle T4/P100 GPU with `vitelex-slm-bundle` attached (supports both
`/kaggle/input/<slug>` and `/kaggle/input/datasets/<user>/<slug>`, unpacked or `.zip`).
Outputs checkpoints, ONNX INT8 models, and full ViLexNorm/VSEC ablation tables to `/kaggle/working/`.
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
        # Case 1: Already unpacked anywhere under /kaggle/input
        for m in inp.rglob("soft_masked_restorer.py"):
            cand = m.parents[1]
            if (cand / "scripts/train_stage1.py").exists() and (cand / "data/final/train_stage1.jsonl").exists():
                return cand
        # Case 2: Uploaded via --dir-mode zip -> extract data.zip, scripts.zip, src.zip into /tmp/vitelex_bundle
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
            if (out / "scripts/train_stage1.py").exists():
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
    # Pin transformers 4.57.6 (<5.0) because transformers 5.x breaks legacy SentencePiece Unigram tokenizers (BamiBERT)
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
            "sentencepiece",
            "onnx>=1.16.0",
            "onnxruntime>=1.19.0",
        ]
    )

    tr = str(BUNDLE / "data/final/train_stage1.jsonl")
    dv = str(BUNDLE / "data/final/dev_stage1.jsonl")
    vln_test = str(BUNDLE / "data/benchmarks/vilexnorm_test.jsonl")
    vsec_test = str(BUNDLE / "data/benchmarks/vsec_test.jsonl")
    report = WORK / "stage1_results.md"

    runs = [
        ("bamibert_softmasked", "Qualcomm-AI-Research/BamiBERT", "soft_masked"),
        ("bamibert_dualhead", "Qualcomm-AI-Research/BamiBERT", "dual_head"),
        ("visobert_softmasked", "uitnlp/visobert", "soft_masked"),
    ]

    for tag, backbone, arch in runs:
        out_dir = str(WORK / f"ckpt_{tag}")
        run(
            [
                sys.executable,
                "scripts/train_stage1.py",
                "--train-jsonl", tr,
                "--val-jsonl", dv,
                "--backbone", backbone,
                "--arch", arch,
                "--epochs", "5",
                "--batch-size", "32",
                "--grad-accum", "1",
                "--dynamic-noise",
                "--patience", "2",
                "--export-onnx",
                "--output-dir", out_dir,
            ],
            log_file=report,
        )
        # Remove large FP32 ONNX once INT8 ONNX exists to keep Kaggle output compact
        fp32_onnx = Path(out_dir) / "model_fp32.onnx"
        int8_onnx = Path(out_dir) / "model_int8.onnx"
        if fp32_onnx.exists() and int8_onnx.exists():
            fp32_onnx.unlink()

        # Benchmark ONNX INT8 on BOTH ViLexNorm Test & VSEC Test!
        for bench_path, mode in ((vln_test, "formal"), (vsec_test, "formal")):
            if Path(bench_path).exists():
                run(
                    [
                        sys.executable,
                        "scripts/benchmark_cascade.py",
                        "--data", bench_path,
                        "--mode", mode,
                        "--stage1-ckpt", out_dir,
                        "--stage1-backend", "onnx",
                    ],
                    log_file=report,
                )

    print(f"\n[DONE] Stage 1 results & ONNX INT8 checkpoints saved under {WORK}", flush=True)


if __name__ == "__main__":
    main()
