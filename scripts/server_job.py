"""Полный запуск в tmux: проверка GPU, обучение, оценка и сборка сдачи."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import load_config, write_json


def main():
    os.chdir(ROOT)
    logs = ROOT / "outputs"
    logs.mkdir(exist_ok=True)
    # Ограничиваем CPU-параллелизм вспомогательных моделей.
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = "4"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    cache_root = ROOT / ".runtime" if (ROOT / ".runtime").exists() else ROOT / ".cache"
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Все используемые модели открыты; авторизация для их скачивания не нужна.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"

    def status(phase, **extra):
        write_json(logs / "job_status.json", {
            "phase": phase, "pid": os.getpid(),
            "updated_utc": datetime.now(timezone.utc).isoformat(), **extra,
        })
        print(f"\n[{datetime.now(timezone.utc).isoformat()}] {phase}", flush=True)

    def run(*command):
        print("COMMAND:", sys.executable, *command, flush=True)
        subprocess.run([sys.executable, *command], check=True)

    try:
        status("tests")
        run("-m", "unittest", "discover", "-s", "tests", "-v")
        run("scripts/smoke_grpo.py")
        status("gpu_check")
        config = load_config()
        config.update(max_steps=2, validation_every=2, save_steps=2,
                      logging_steps=1, output_dir="outputs/gpu_check")
        write_json("configs/gpu_check.json", config)
        run("-m", "src.train", "--config", "configs/gpu_check.json")
        status("experiment")
        run("scripts/run_experiment.py")
        status("notebook")
        run("scripts/update_results.py")
        run("scripts/execute_notebook.py")
        status("packaging")
        run("scripts/prepare_review.py")
        run("scripts/package_submission.py")
        if os.environ.get("MMOT_RESULTS_DESTINATION"):
            status("copying_results", destination=os.environ["MMOT_RESULTS_DESTINATION"])
            run("scripts/sync_server_results.py", "--destination", os.environ["MMOT_RESULTS_DESTINATION"])
        status("complete", submission="submission.zip")
    except Exception:
        status("failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    # Этот журнал относится только к запуску данного задания.
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / "outputs/server_job.log").open("a", encoding="utf-8", buffering=1) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        main()
