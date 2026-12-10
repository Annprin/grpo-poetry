"""Финальный опыт с исправлением ложных рифм, test закрыт до фиксации."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback
from src.common import read_json, write_json


if __name__ == "__main__":
    config = read_json("configs/char13_strict.json")
    root = Path(config["output_dir"])
    root.mkdir(exist_ok=True)
    def state(phase, **extra):
        write_json(root / "job_status.json", {"phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat(), **extra})
        print("PHASE:", phase, flush=True)
    def run(*command):
        subprocess.run([sys.executable, "-u", "-m", *command], check=True)
    try:
        state("strict_baseline")
        run("poetry_v2.strict_setup")
        state("calibration")
        run("poetry_v2.calibrate", "--config", "configs/char13_strict.json")
        if read_json(root / "reward_calibration.json")["reward_pairwise_accuracy"] < 0.9:
            raise RuntimeError("Награда не прошла проверку на отложенных строфах")
        run("poetry_v2.control_reward", "--config", "configs/char13_strict.json")
        state("grpo")
        with (root / "candidate_snapshots.log").open("a") as snapshot_log:
            watcher = subprocess.Popen([sys.executable, "-u", "-m", "poetry_v2.balanced_selection",
                                        "--watch", "--config", "configs/char13_strict.json"],
                                       stdout=snapshot_log, stderr=subprocess.STDOUT)
            try:
                run("poetry_v2.train", "--config", "configs/char13_strict.json")
                watcher.wait(timeout=60)
            finally:
                if watcher.poll() is None:
                    watcher.terminate()
        if read_json(root / "grpo/best_score.json")["step"] == 0:
            state("needs_review", reason="Нет улучшения strict reward на validation")
            sys.exit(0)
        state("frozen_test")
        run("poetry_v2.select_run", "--evaluate")
        state("notebook")
        run("poetry_v2.make_notebook")
        run("poetry_v2.execute_notebook")
        run("poetry_v2.prepare_review")
        state("package")
        # README содержит конкретный путь итогового варианта.
        p = Path("README_IMPROVED.md")
        p.write_text(p.read_text().replace("outputs/char13/", config["output_dir"] + "/"))
        run("poetry_v2.package")
        state("complete")
    except Exception:
        state("failed", error=traceback.format_exc())
        raise
