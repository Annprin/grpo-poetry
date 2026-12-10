"""Проверка 7B после загрузки без использования final test."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/mmot-task2-admin/huggingface",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    (ROOT / "outputs/v3").mkdir(parents=True, exist_ok=True)
    with (ROOT / "outputs/v3/probe_job.log").open("a", encoding="utf-8", buffering=1) as log:
        subprocess.run([sys.executable, "-u", "-m", "poetry_v2.probe", "--config", "configs/v3.json", "--stage", "base"],
                       stdout=log, stderr=log, check=True)
