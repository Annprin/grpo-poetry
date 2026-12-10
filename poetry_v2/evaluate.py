import argparse
from pathlib import Path
import platform
from importlib.metadata import version
from src.common import read_json, read_jsonl, write_jsonl, write_json, file_hash
from .generation import evaluate_rows
from .model import load
from .reward import Reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--stage", choices=["base", "sft", "grpo"], required=True)
    parser.add_argument("--split", choices=["validation", "final_test"], default="validation")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    root = Path(config["output_dir"])
    if args.split == "final_test":
        if Path("outputs/selection_pending.json").exists():
            raise RuntimeError("Final test закрыт: ещё не завершён выбор запуска по validation")
        if not (root / "final_model_frozen.json").exists():
            raise RuntimeError("Final test закрыт до фиксации итоговой модели")
        frozen = read_json(root / "final_model_frozen.json")
        checks = {"config_sha256": args.config,
                  "sft_sha256": Path(config["sft_dir"]) / "adapter_model.safetensors",
                  "grpo_sha256": root / "grpo/best/adapter_model.safetensors",
                  "test_sha256": Path(config["data_dir"]) / "final_test.jsonl"}
        if any(file_hash(path) != frozen[key] for key, path in checks.items()):
            raise ValueError("После фиксации изменились веса, конфигурация или test")
    output = Path(args.output)
    if (output / "generations.jsonl").exists():
        raise FileExistsError("Оценка уже сохранена; не перезаписываю")
    model, tokenizer = load(config, args.stage)
    reward = Reward(config)
    path = config.get("data_dir", "data/v2") + f"/{args.split}.jsonl"
    rows = read_jsonl(path)
    records = evaluate_rows(model, tokenizer, rows, reward, config, samples=config.get("validation_samples", 1) if args.split == "validation" else config["eval_samples"])
    write_jsonl(output / "generations.jsonl", records)
    write_json(output / "summary.json", {key: sum(r["metrics"][key] for r in records) / len(records)
                                          for key in records[0]["metrics"]})
    write_json(output / "metadata.json", {"stage": args.stage, "split": args.split, "config": config,
                                          "data_sha256": file_hash(path), "base_revision": config["model_revision"],
                                          "python": platform.python_version(),
                                          "parameters_loaded": model.num_parameters(),
                                          "versions": {p: version(p) for p in ["torch", "transformers", "trl", "peft", "ruaccent"]}})


if __name__ == "__main__":
    main()
