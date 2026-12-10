"""Подготовка тем и SFT выполняются на сервере независимо от SSH."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/mmot-task2-admin/huggingface",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    def state(phase, **extra):
        (ROOT / "outputs/v2/pretrain_status.json").write_text(json.dumps({"phase": phase, "pid": os.getpid(), **extra}, ensure_ascii=False, indent=2))
        print("PHASE:", phase, flush=True)
    try:
        for phase, module in [("captioning", "poetry_v2.caption"), ("data", "poetry_v2.data"), ("sft", "poetry_v2.sft")]:
            state(phase)
            subprocess.run([sys.executable, "-u", "-m", module], check=True)
        state("sft_ready")
    except Exception:
        state("failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    (ROOT / "outputs/v2").mkdir(parents=True, exist_ok=True)
    with (ROOT / "outputs/v2/pretrain_job.log").open("a", buffering=1, encoding="utf-8") as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        main()
