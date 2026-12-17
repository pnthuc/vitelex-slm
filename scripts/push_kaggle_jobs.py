"""Package Clean Bundle (ZERO secrets!) & Launch GPU Training Jobs on Both Kaggle Accounts.

Usage:
    # Upload dataset bundle + push Stage 1 kernel to Acc #1 and Stage 2 kernel to Acc #2
    python scripts/push_kaggle_jobs.py --all

    # Check live status of both Kaggle GPU jobs
    python scripts/push_kaggle_jobs.py --status

    # Pull finished checkpoints & Markdown result tables back to `outputs/kaggle_acc{1,2}/`
    python scripts/push_kaggle_jobs.py --pull
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.teacher_client import load_dotenv_file

DATASET_SLUG = "vitelex-slm-bundle"
CASCADE_BUNDLE_SLUG = "vitelex-slm-cascade-bundle"
KERNEL_S1_SLUG = "vitelex-slm-stage-1-fastpath"
KERNEL_S2_SLUG = "vitelex-slm-stage-2-slowpath"
KERNEL_CASCADE_SLUG = "vitelex-slm-full-cascade-eval"
KERNEL_S2_QWEN_V2_SLUG = "vitelex-slm-stage2-qwen3-v2"
KERNEL_S2_VIT5_V2_SLUG = "vitelex-slm-stage2-vit5-v2"
KERNEL_S2_QWEN17B_V2_SLUG = "vitelex-slm-stage2-qwen17b-v2"
KERNEL_S1_V2_SLUG = "vitelex-slm-stage1-v2"


def _kaggle_env(token: str) -> Dict[str, str]:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    return env


def _run_kaggle(args: list[str], token: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(["kaggle"] + args, env=_kaggle_env(token), capture_output=True, text=True)
    print(f"$ kaggle {' '.join(args)}  (rc={proc.returncode})")
    if proc.stdout.strip():
        print(" ", proc.stdout.strip())
    if proc.stderr.strip():
        print(" ", proc.stderr.strip())
    return proc


def build_clean_bundle(staging_dir: Path, username: str) -> None:
    """Copy strictly code + final/benchmark data (NEVER `.env` or secrets!) into `staging_dir`."""
    for rel in ("src", "scripts", "data/final", "data/benchmarks"):
        src_p = ROOT / rel
        if not src_p.exists():
            raise FileNotFoundError(f"Thiếu thư mục bắt buộc để đóng gói lên Kaggle: {src_p}")
        shutil.copytree(
            src_p,
            staging_dir / rel,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env*"),
        )

    meta = {
        "title": "ViTelex SLM Clean Research Bundle",
        "id": f"{username}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (staging_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def upload_dataset(username: str, token: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        build_clean_bundle(stage, username)
        p = _run_kaggle(["datasets", "version", "-p", str(stage), "-m", "Update ViTelex v2 bundle", "--dir-mode", "zip"], token)
        out_txt = (p.stdout + p.stderr).lower()
        if p.returncode != 0 or "error" in out_txt or "not found" in out_txt or "404" in out_txt:
            p2 = _run_kaggle(["datasets", "create", "-p", str(stage), "--dir-mode", "zip"], token)
            out2 = (p2.stdout + p2.stderr).lower()
            if p2.returncode != 0 or "error" in out2:
                raise RuntimeError(f"Upload dataset thất bại cho {username}")


def upload_cascade_bundle(username: str, token: str) -> None:
    """Package updated `src/`, `scripts/`, dev/benchmark JSONLs, and Stage 2 LoRA adapters (~55MB, ZERO secrets)."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for rel in ("src", "scripts", "data/benchmarks"):
            shutil.copytree(ROOT / rel, stage / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env*"))
        (stage / "data/final").mkdir(parents=True, exist_ok=True)
        for dev_fn in ("dev_stage1.jsonl", "dev_stage2.jsonl"):
            shutil.copy2(ROOT / "data/final" / dev_fn, stage / "data/final" / dev_fn)
        for ckpt in ("ckpt_qwen3_06b_lora", "ckpt_vit5_lora"):
            shutil.copytree(ROOT / "outputs/kaggle_stage2" / ckpt, stage / "adapters" / ckpt)
        meta = {
            "title": "ViTelex SLM Cascade Eval Bundle",
            "id": f"{username}/{CASCADE_BUNDLE_SLUG}",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        p = _run_kaggle(["datasets", "version", "-p", str(stage), "-m", "Update cascade eval bundle", "--dir-mode", "zip"], token)
        out_txt = (p.stdout + p.stderr).lower()
        if p.returncode != 0 or "error" in out_txt or "not found" in out_txt or "404" in out_txt:
            p2 = _run_kaggle(["datasets", "create", "-p", str(stage), "--dir-mode", "zip"], token)
            out2 = (p2.stdout + p2.stderr).lower()
            if p2.returncode != 0 or "error" in out2:
                raise RuntimeError(f"Upload cascade bundle thất bại cho {username}")


def push_kernel(
    username: str,
    token: str,
    slug: str,
    title: str,
    script_path: Path,
    dataset_sources: list[str] | None = None,
    kernel_sources: list[str] | None = None,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        kdir = Path(tmp) / "kernel"
        kdir.mkdir()
        dst_script = kdir / script_path.name
        shutil.copy2(script_path, dst_script)
        meta = {
            "id": f"{username}/{slug}",
            "title": title,
            "code_file": script_path.name,
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": dataset_sources if dataset_sources is not None else [f"{username}/{DATASET_SLUG}"],
            "competition_sources": [],
            "kernel_sources": kernel_sources or [],
            "model_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Wait/retry briefly because newly created Kaggle datasets take ~15-30s to finish indexing
        for attempt in range(1, 5):
            p = _run_kaggle(["kernels", "push", "-p", str(kdir)], token)
            if p.returncode == 0:
                return
            if attempt < 4:
                print(f"  [retry {attempt}/3] Waiting 20s for Kaggle dataset indexing...")
                time.sleep(20)
        raise RuntimeError(f"Push kernel thất bại cho {username}/{slug}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv_file(ROOT / ".env")
    u1, t1 = os.environ["KAGGLE_USERNAME_1"].strip(), os.environ["KAGGLE_API_TOKEN_1"].strip()
    u2, t2 = os.environ["KAGGLE_USERNAME_2"].strip(), os.environ["KAGGLE_API_TOKEN_2"].strip()
    u3 = os.environ.get("KAGGLE_USERNAME_3", "").strip()
    t3 = os.environ.get("KAGGLE_API_TOKEN_3", "").strip()
    u4 = os.environ.get("KAGGLE_USERNAME_4", "").strip()
    t4 = os.environ.get("KAGGLE_API_TOKEN_4", "").strip()

    parser = argparse.ArgumentParser(description="Upload bundle & manage Kaggle GPU jobs on 2 accounts")
    parser.add_argument("--all", action="store_true", help="Upload dataset + push BOTH GPU kernels.")
    parser.add_argument("--push-only", action="store_true", help="Push BOTH GPU kernels without re-uploading dataset.")
    parser.add_argument("--acc1", action="store_true", help="Upload dataset + push Stage 1 kernel (Acc #1) only.")
    parser.add_argument("--acc2", action="store_true", help="Upload dataset + push Stage 2 kernel (Acc #2) only.")
    parser.add_argument("--status", action="store_true", help="Check live status of both Kaggle GPU jobs.")
    parser.add_argument("--pull", action="store_true", help="Download finished outputs from both Kaggle jobs.")
    parser.add_argument("--cascade-eval", action="store_true", help="Upload Stage 2 adapters & launch Full Cascade Eval GPU job on Acc #1.")
    parser.add_argument("--cascade-status", action="store_true", help="Check status of Full Cascade Eval GPU job.")
    parser.add_argument("--cascade-pull", action="store_true", help="Pull final_paper_tables.md from Full Cascade Eval job.")
    parser.add_argument("--stage2-v2", action="store_true", help="Upload updated 14-error v2 bundle & launch parallel Qwen3-0.6B v2 (Acc #1) + ViT5-base v2 (Acc #2) GPU jobs.")
    parser.add_argument("--stage2-v2-status", action="store_true", help="Check live status of all Stage 2 v2 Kaggle GPU jobs.")
    parser.add_argument("--stage2-v2-pull", action="store_true", help="Pull finished Stage 2 v2 adapters & Stress14/Blind benchmark reports.")
    parser.add_argument("--qwen17b-v2", action="store_true", help="Upload v2 bundle to Acc #3 and launch Qwen3-1.7B LoRA v2 (Option B).")
    parser.add_argument("--stage1-v2", action="store_true", help="Upload bundle (if needed) & launch Stage 1 v2 (Soft-Masked BamiBERT & ViSoBERT ONNX INT8) on --target-acc.")
    parser.add_argument("--stage1-v2-status", action="store_true", help="Check live status of Stage 1 v2 job on --target-acc.")
    parser.add_argument("--stage1-v2-pull", action="store_true", help="Pull finished Stage 1 v2 ONNX checkpoints from --target-acc.")
    parser.add_argument("--target-acc", type=int, choices=[1, 2, 3, 4], default=4, help="Target Kaggle account for --stage1-v2 (default: 4).")
    args = parser.parse_args()

    acc_map = {1: (u1, t1), 2: (u2, t2), 3: (u3, t3), 4: (u4, t4)}
    if args.qwen17b_v2:
        if not u3 or not t3:
            raise RuntimeError("Thiếu KAGGLE_USERNAME_3 / KAGGLE_API_TOKEN_3 trong .env")
        print(f"=== [Acc #3: {u3}] Uploading v2 bundle & launching Qwen3-1.7B LoRA v2 (2 ep, r=16, fp16-base) ===")
        upload_dataset(u3, t3)
        time.sleep(20)
        push_kernel(
            u3, t3, KERNEL_S2_QWEN17B_V2_SLUG, "ViTelex SLM Stage2 Qwen17B v2",
            ROOT / "kaggle/run_stage2_qwen17b_v2_kaggle.py",
        )
        return
    if args.stage1_v2:
        ua, ta = acc_map[args.target_acc]
        if not ua or not ta:
            raise RuntimeError(f"Thiếu thông tin Kaggle Acc #{args.target_acc} trong .env")
        print(f"=== [Acc #{args.target_acc}: {ua}] Uploading v2 bundle & pushing Stage 1 v2 (Soft-Masked BamiBERT & ViSoBERT ONNX INT8) ===")
        upload_dataset(ua, ta)
        time.sleep(20)
        push_kernel(
            ua, ta, KERNEL_S1_V2_SLUG, "ViTelex SLM Stage1 v2",
            ROOT / "kaggle/run_stage1_v2_kaggle.py",
        )
        return
    if args.stage1_v2_status:
        ua, ta = acc_map[args.target_acc]
        _run_kaggle(["kernels", "status", f"{ua}/{KERNEL_S1_V2_SLUG}"], ta)
        return
    if args.stage1_v2_pull:
        ua, ta = acc_map[args.target_acc]
        os1 = ROOT / "outputs/kaggle_stage1_v2"
        os1.mkdir(parents=True, exist_ok=True)
        _run_kaggle(["kernels", "output", f"{ua}/{KERNEL_S1_V2_SLUG}", "-p", str(os1)], ta)
        return

    if args.stage2_v2:
        print(f"=== [Acc #1: {u1}] Uploading v2 bundle & launching Qwen3-0.6B LoRA v2 (3 ep, r=32) ===")
        upload_dataset(u1, t1)
        time.sleep(15)
        push_kernel(
            u1, t1, KERNEL_S2_QWEN_V2_SLUG, "ViTelex SLM Stage2 Qwen3 v2",
            ROOT / "kaggle/run_stage2_qwen_v2_kaggle.py",
        )
        print(f"\n=== [Acc #2: {u2}] Uploading v2 bundle & launching ViT5-base LoRA v2 (4 ep, r=32, full LoRA) ===")
        upload_dataset(u2, t2)
        time.sleep(15)
        push_kernel(
            u2, t2, KERNEL_S2_VIT5_V2_SLUG, "ViTelex SLM Stage2 ViT5 v2",
            ROOT / "kaggle/run_stage2_vit5_v2_kaggle.py",
        )
        return
    if args.stage2_v2_status:
        _run_kaggle(["kernels", "status", f"{u1}/{KERNEL_S2_QWEN_V2_SLUG}"], t1)
        _run_kaggle(["kernels", "status", f"{u2}/{KERNEL_S2_VIT5_V2_SLUG}"], t2)
        if u3 and t3:
            _run_kaggle(["kernels", "status", f"{u3}/{KERNEL_S2_QWEN17B_V2_SLUG}"], t3)
        return
    if args.stage2_v2_pull:
        oq = ROOT / "outputs/kaggle_stage2_v2_qwen"
        ov = ROOT / "outputs/kaggle_stage2_v2_vit5"
        oq.mkdir(parents=True, exist_ok=True)
        ov.mkdir(parents=True, exist_ok=True)
        _run_kaggle(["kernels", "output", f"{u1}/{KERNEL_S2_QWEN_V2_SLUG}", "-p", str(oq)], t1)
        _run_kaggle(["kernels", "output", f"{u2}/{KERNEL_S2_VIT5_V2_SLUG}", "-p", str(ov)], t2)
        if u3 and t3:
            o17 = ROOT / "outputs/kaggle_stage2_v2_qwen17b"
            o17.mkdir(parents=True, exist_ok=True)
            _run_kaggle(["kernels", "output", f"{u3}/{KERNEL_S2_QWEN17B_V2_SLUG}", "-p", str(o17)], t3)
        return

    if args.cascade_eval:
        print(f"=== [Acc #1: {u1}] Uploading Cascade Eval bundle & launching Full Two-Stage Cascade GPU job ===")
        upload_cascade_bundle(u1, t1)
        time.sleep(15)
        push_kernel(
            u1,
            t1,
            KERNEL_CASCADE_SLUG,
            "ViTelex SLM Full Cascade Eval",
            ROOT / "kaggle/run_cascade_eval_kaggle.py",
            dataset_sources=[f"{u1}/{CASCADE_BUNDLE_SLUG}"],
            kernel_sources=[f"{u1}/{KERNEL_S1_SLUG}"],
        )
        return
    if args.cascade_status:
        _run_kaggle(["kernels", "status", f"{u1}/{KERNEL_CASCADE_SLUG}"], t1)
        return
    if args.cascade_pull:
        outc = ROOT / "outputs/kaggle_cascade"
        outc.mkdir(parents=True, exist_ok=True)
        _run_kaggle(["kernels", "output", f"{u1}/{KERNEL_CASCADE_SLUG}", "-p", str(outc)], t1)
        return

    if args.push_only:
        print(f"=== [Acc #1: {u1}] Pushing updated Stage 1 Fast-Path GPU kernel ===")
        push_kernel(u1, t1, KERNEL_S1_SLUG, "ViTelex SLM Stage 1 FastPath", ROOT / "kaggle/run_stage1_kaggle.py")
        print(f"\n=== [Acc #2: {u2}] Pushing updated Stage 2 Slow-Path GPU kernel ===")
        push_kernel(u2, t2, KERNEL_S2_SLUG, "ViTelex SLM Stage 2 SlowPath", ROOT / "kaggle/run_stage2_kaggle.py")
        return

    if args.all or args.acc1:
        print(f"=== [Acc #1: {u1}] Uploading dataset & pushing Stage 1 Fast-Path GPU job ===")
        upload_dataset(u1, t1)
        time.sleep(15)
        push_kernel(u1, t1, KERNEL_S1_SLUG, "ViTelex SLM Stage 1 FastPath", ROOT / "kaggle/run_stage1_kaggle.py")

    if args.all or args.acc2:
        print(f"\n=== [Acc #2: {u2}] Uploading dataset & pushing Stage 2 Slow-Path GPU job ===")
        upload_dataset(u2, t2)
        time.sleep(15)
        push_kernel(u2, t2, KERNEL_S2_SLUG, "ViTelex SLM Stage 2 SlowPath", ROOT / "kaggle/run_stage2_kaggle.py")

    if args.all or args.acc1 or args.acc2:
        return
    elif args.status:
        _run_kaggle(["kernels", "status", f"{u1}/{KERNEL_S1_SLUG}"], t1)
        _run_kaggle(["kernels", "status", f"{u2}/{KERNEL_S2_SLUG}"], t2)
    elif args.pull:
        out1 = ROOT / "outputs/kaggle_stage1"
        out2 = ROOT / "outputs/kaggle_stage2"
        out1.mkdir(parents=True, exist_ok=True)
        out2.mkdir(parents=True, exist_ok=True)
        _run_kaggle(["kernels", "output", f"{u1}/{KERNEL_S1_SLUG}", "-p", str(out1)], t1)
        _run_kaggle(["kernels", "output", f"{u2}/{KERNEL_S2_SLUG}", "-p", str(out2)], t2)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
