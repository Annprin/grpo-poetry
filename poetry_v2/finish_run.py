"""Зафиксировать завершённое обучение и один раз открыть final_test."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from src.common import read_json, file_hash, write_json


def freeze(config_path):
    config = read_json(config_path)
    root = Path(config["output_dir"])
    target = root / "final_model_frozen.json"
    if target.exists():
        raise FileExistsError("Модель уже зафиксирована")
    best = read_json(root / "grpo/best_score.json")
    if best["step"] == 0:
        raise RuntimeError("GRPO не улучшил validation; сначала разобрать результат")
    write_json(target, {"frozen_utc": datetime.now(timezone.utc).isoformat(), "best_step": best["step"],
                        "config_sha256": file_hash(config_path),
                        "sft_sha256": file_hash(Path(config["sft_dir"]) / "adapter_model.safetensors"),
                        "grpo_sha256": file_hash(root / "grpo/best/adapter_model.safetensors"),
                        "test_sha256": file_hash(Path(config["data_dir"]) / "final_test.jsonl")})
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char13.json")
    args = parser.parse_args()
    config = read_json(args.config)
    if config.get("strict_rhymes"):
        from .balanced_selection import choose
        choose(config)
    config = freeze(args.config)
    for stage in ["base", "sft", "grpo"]:
        subprocess.run([sys.executable, "-m", "poetry_v2.evaluate", "--config", args.config,
                        "--stage", stage, "--split", "final_test", "--output",
                        str(Path(config["output_dir"]) / f"{stage}_test")], check=True)
    subprocess.run([sys.executable, "-m", "poetry_v2.finalize", "--config", args.config], check=True)
