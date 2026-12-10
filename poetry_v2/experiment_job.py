"""Полный опыт после SFT. Final test закрыт до фиксации итоговых весов."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    from src.common import read_json, read_jsonl, write_json, file_hash
    config = read_json(args.config)
    root = Path(config["output_dir"])
    def state(phase, **extra):
        write_json(root / "job_status.json", {"phase": phase, "pid": os.getpid(),
                                             "updated_utc": datetime.now(timezone.utc).isoformat(), **extra})
        print("PHASE:", phase, flush=True)
    def run(*command):
        print("COMMAND:", sys.executable, *command, flush=True)
        subprocess.run([sys.executable, "-u", *command], check=True)
    try:
        state("waiting_for_sft")
        while True:
            p = root / "pretrain_status.json"
            if p.exists():
                pretrain = read_json(p)
                if pretrain["phase"] == "failed":
                    raise RuntimeError(pretrain)
                if pretrain["phase"] == "sft_ready":
                    break
            time.sleep(5)
        state("waiting_for_judge")
        while True:
            try:
                with urlopen(config["judge_url"], timeout=10) as response:
                    ready = json.load(response)
                if ready["revision"] == config["judge_revision"]:
                    break
            except OSError:
                pass
            time.sleep(5)
        write_json(root / "resolved_config.json", config)
        state("calibration")
        run("-m", "poetry_v2.calibrate", "--config", args.config)
        calibration = read_json(root / "reward_calibration.json")
        if calibration["reward_pairwise_accuracy"] < 0.9:
            raise RuntimeError("Награда недостаточно хорошо отделяет хорошие стихи от перестановки слов")
        state("initial_validation")
        run("-m", "poetry_v2.evaluate", "--config", args.config, "--stage", "sft", "--output", str(root / "initial_validation"))
        initial = read_jsonl(root / "initial_validation/generations.jsonl")
        avg = {k: sum(r["metrics"][k] for r in initial) / len(initial) for k in initial[0]["metrics"]}
        write_json(root / "initial_validation/summary.json", avg)
        # Это диагностический порог, не обещание оценки преподавателя.
        if avg["rhyme"] < 0.25 or avg["meter"] < 0.25:
            state("needs_review", reason="Слишком слабая начальная просодия", metrics=avg)
            return
        state("grpo")
        run("-m", "poetry_v2.train", "--config", args.config)
        best = read_json(root / "grpo/best_score.json")
        if best["step"] == 0:
            state("needs_review", reason="GRPO пока не улучшил validation относительно SFT")
            return
        state("freeze")
        write_json(root / "final_model_frozen.json", {
            "frozen_utc": datetime.now(timezone.utc).isoformat(), "best_step": best["step"],
            "config_sha256": file_hash(args.config),
            "sft_sha256": file_hash(Path(config["sft_dir"]) / "adapter_model.safetensors"),
            "grpo_sha256": file_hash(root / "grpo/best/adapter_model.safetensors"),
            "test_sha256": file_hash(Path(config["data_dir"]) / "final_test.jsonl"),
        })
        state("final_evaluation")
        for stage in ["base", "sft", "grpo"]:
            run("-m", "poetry_v2.evaluate", "--config", args.config, "--stage", stage,
                "--split", "final_test", "--output", str(root / (stage + "_test")))
        state("report")
        run("-m", "poetry_v2.finalize", "--config", args.config)
        state("complete")
    except Exception:
        state("failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char13.json")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/mmot-task2-admin/huggingface",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                      MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), MMOT_ISOLATE_IMPORTS="1")
    config = json.loads((ROOT / args.config).read_text())
    log_root = ROOT / config["output_dir"]
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / "experiment.log").open("a", encoding="utf-8", buffering=1) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        main(args)
