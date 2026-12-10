import json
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
    with (ROOT / "outputs/v2/probe_job.log").open("a", encoding="utf-8", buffering=1) as log:
        while True:
            state = json.loads((ROOT / "outputs/v2/pretrain_status.json").read_text())
            if state["phase"] == "failed":
                raise RuntimeError(state)
            if state["phase"] == "sft_ready":
                break
            time.sleep(3)
        subprocess.run([sys.executable, "-u", "-m", "poetry_v2.probe"], stdout=log, stderr=log, check=True)
