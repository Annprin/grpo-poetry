"""Подготовка условной CharLlama, отдельно от GRPO."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char.json")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/mmot-task2-admin/huggingface",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                      MMOT_ISOLATE_IMPORTS="1")
    config = json.loads((ROOT / args.config).read_text())
    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pretrain_job.log").open("a", encoding="utf-8", buffering=1) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        try:
            for phase, module in [("data", "poetry_v2.char_data"), ("sft", "poetry_v2.char_sft")]:
                (out / "pretrain_status.json").write_text(json.dumps({"phase": phase, "pid": os.getpid()}))
                print("PHASE:", phase, flush=True)
                command = [sys.executable, "-u", "-m", module]
                if phase == "sft":
                    command.extend(["--config", args.config])
                subprocess.run(command, check=True)
            (out / "pretrain_status.json").write_text(json.dumps({"phase": "sft_ready", "pid": os.getpid()}))
        except Exception:
            (out / "pretrain_status.json").write_text(json.dumps({"phase": "failed", "error": traceback.format_exc()}))
            raise
