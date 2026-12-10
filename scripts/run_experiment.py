"""Один запуск: фиксация моделей -> baseline -> GRPO -> итоговая оценка."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_config, write_json


def main():
    from huggingface_hub import model_info
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("Запусти эксперимент на сервере с NVIDIA GPU")
    root = Path(config["output_dir"])
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} не пуста. Укажи новый output_dir в конфиге.")
    # И baseline, и адаптер используют один и тот же commit базовой модели.
    config["model_revision"] = model_info(config["model_name"], revision=config["model_revision"]).sha
    config["semantic_revision"] = model_info(config["semantic_model"]).sha
    config["accent_revision"] = model_info("ruaccent/accentuator").sha
    resolved = root / "resolved_config.json"
    write_json(resolved, config)
    write_json(root / "environment.json", {
        "python": sys.version, "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
        "versions": {p: version(p) for p in ["torch", "transformers", "trl", "peft", "ruaccent"]},
    })

    def run(*command):
        subprocess.run([sys.executable, *map(str, command)], check=True)

    run("scripts/make_data.py")
    run("-m", "src.evaluate", "--config", resolved, "--output", root / "before")
    run("-m", "src.train", "--config", resolved)
    run("-m", "src.evaluate", "--config", resolved, "--adapter", root / "best", "--output", root / "after")
    run("-m", "src.compare", "--before", root / "before", "--after", root / "after",
        "--logs", root / "training_log.jsonl", "--output", root / "comparison")
    print(f"Готово. Адаптер: {root / 'best'}, результаты: {root / 'comparison'}")


if __name__ == "__main__":
    main()
