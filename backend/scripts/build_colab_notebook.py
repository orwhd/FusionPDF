#!/usr/bin/env python3
"""Generate self-contained A100/L4 Google Colab notebook sharing 100% identical logic with run_finetune_autokgs.py."""

from __future__ import annotations

import ast
import base64
import json
import lzma
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = REPO_ROOT / "finetune_autokgs_bundle"
DRIVE_DIR_ENV = os.environ.get("AUTOKGS_DRIVE_DIR", "").strip()
DRIVE_DIR = Path(DRIVE_DIR_ENV) if DRIVE_DIR_ENV else None


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


HEADER_MD = """
# FusionPDF × AutoKGS（全量增强版）：19,200+ 句段级语料 · LoRA r=64 · A100/L4 深度微调与双精度 GGUF 导出
- **运行时建议**：Google Colab **A100 GPU** 或 **L4 GPU**（亦兼容 T4）
- **训练规模**：二阶字典树全量回扫 `141.7 MB` 十学科教材库 → `19,200+` 条句子+多句学术长段落种子（约 `28,000+` 条多任务 SFT 样本）、`9,018` 条学科双语术语、`332` 条十学科双粒度隔离评测集
- **微调规格**：`tencent/Hy-MT3-1.8B`，`LoRA r=64, alpha=128`（覆盖全部 7 个注意力与 MLP 投影层），`max_seq_len=1024`，`3 Epochs`，按长度动态分组批处理
- **导出产物**：`Hy-MT3-1.8B-AutoKGS-Q4_K_M.gguf`（1.26 GiB 极速版）+ `Hy-MT3-1.8B-AutoKGS-Q8_0.gguf`（1.95 GiB 高精度版）+ `Hy-MT3-1.8B-AutoKGS-LoRA.gguf` + `eval_report_10disciplines.json`
"""

RUNNER_CELL = r"""
import base64
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path("/content/autokgs_ft_full")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = WORK_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=== 1. Checking GPU & Extracting Embedded Full-Scale AutoKGS Corpus ===")
subprocess.run(["nvidia-smi"], check=True)

(WORK_DIR / "autokgs_seed_corpus.jsonl").write_bytes(lzma.decompress(base64.b64decode(EMBEDDED_SEED_XZ_B64)))
(WORK_DIR / "autokgs_eval_10disciplines.jsonl").write_bytes(lzma.decompress(base64.b64decode(EMBEDDED_EVAL_XZ_B64)))
(WORK_DIR / "run_finetune_autokgs.py").write_bytes(lzma.decompress(base64.b64decode(EMBEDDED_SCRIPT_XZ_B64)))
(WORK_DIR / "requirements.txt").write_text(
    "transformers>=5.6.0\npeft>=0.14.0\naccelerate>=1.2.0\ndatasets>=3.0.0\n"
    "huggingface_hub>=0.26.0\nsentencepiece\nprotobuf\ngguf\nmistral_common\npyyaml\nnumpy\n",
    encoding="utf-8",
)
print(
    f"Extracted seed corpus: {(WORK_DIR / 'autokgs_seed_corpus.jsonl').stat().st_size / (1024**2):.2f} MiB | "
    f"eval corpus: {(WORK_DIR / 'autokgs_eval_10disciplines.jsonl').stat().st_size / 1024:.1f} KiB"
)

print("\n=== 2. Installing Dependencies ===")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "-r", str(WORK_DIR / "requirements.txt")])

print("\n=== 3. Running Full-Scale Fine-Tuning, 10-Discipline Evaluation & Dual GGUF Export ===")
proc = subprocess.Popen(
    [sys.executable, "-u", str(WORK_DIR / "run_finetune_autokgs.py"), "--data-dir", str(WORK_DIR), "--output-dir", str(OUT_DIR)],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"Training pipeline exited with code {ret}")

# If Google Drive is mounted at /content/drive/MyDrive, automatically copy deliverables there too
if Path("/content/drive/MyDrive").exists():
    drive_dst = Path("/content/drive/MyDrive/项目归档/fusionpdf/finetune_autokgs/outputs")
    drive_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "DELIVERABLES_MANIFEST.json",
        "eval_report_10disciplines.json",
        "Hy-MT3-1.8B-AutoKGS-LoRA.gguf",
        "Hy-MT3-1.8B-AutoKGS-Q4_K_M.gguf",
        "Hy-MT3-1.8B-AutoKGS-Q8_0.gguf",
    ):
        src_f = OUT_DIR / fname
        if src_f.is_file():
            shutil.copy2(src_f, drive_dst / fname)
            print(f"Synced to Google Drive: {drive_dst / fname}")
"""


def main() -> int:
    script_src = (BUNDLE_DIR / "run_finetune_autokgs.py").read_bytes()
    ast.parse(script_src.decode("utf-8"), filename="run_finetune_autokgs.py")
    ast.parse(RUNNER_CELL, filename="runner_cell.py")

    seed_b64 = base64.b64encode(lzma.compress((BUNDLE_DIR / "autokgs_seed_corpus.jsonl").read_bytes(), preset=9)).decode("ascii")
    eval_b64 = base64.b64encode(lzma.compress((BUNDLE_DIR / "autokgs_eval_10disciplines.jsonl").read_bytes(), preset=9)).decode("ascii")
    script_b64 = base64.b64encode(lzma.compress(script_src, preset=9)).decode("ascii")

    payload_cell = (
        "# Embedded LZMA-compressed full-scale AutoKGS 19,200+ corpus & training pipeline\n"
        f'EMBEDDED_SEED_XZ_B64 = "{seed_b64}"\n'
        f'EMBEDDED_EVAL_XZ_B64 = "{eval_b64}"\n'
        f'EMBEDDED_SCRIPT_XZ_B64 = "{script_b64}"\n'
        'print("Loaded embedded full-scale payload:", len(EMBEDDED_SEED_XZ_B64), "bytes")\n'
    )
    ast.parse(payload_cell, filename="payload_cell.py")

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "A100",
                "machine_shape": "hm",
                "name": "finetune_hymt3_autokgs_colab.ipynb",
            },
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            _md_cell(HEADER_MD),
            _code_cell(payload_cell),
            _code_cell(RUNNER_CELL),
        ],
    }

    nb_json = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    bundle_nb = BUNDLE_DIR / "finetune_hymt3_autokgs_colab.ipynb"
    bundle_nb.write_text(nb_json, encoding="utf-8")

    if DRIVE_DIR is not None and DRIVE_DIR.is_dir():
        (DRIVE_DIR / "finetune_hymt3_autokgs_colab.ipynb").write_text(nb_json, encoding="utf-8")

    print(f"Generated full-scale A100 Colab notebook: {bundle_nb} ({len(nb_json) / (1024**2):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
