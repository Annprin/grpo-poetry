import argparse
from importlib.metadata import version
from pathlib import Path

from .common import file_hash, load_config, read_jsonl, write_json, write_jsonl
from .generation import evaluate_rows, load_model
from .reward import PoetryReward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--adapter")
    parser.add_argument("--data", default="data/test.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output)
    if (output / "generations.jsonl").exists():
        raise FileExistsError(f"Оценка уже есть: {output}. Выбери новую папку.")
    model, tokenizer = load_model(config, args.adapter)
    reward = PoetryReward(config)
    records = evaluate_rows(model, tokenizer, read_jsonl(args.data), reward, config)
    write_jsonl(output / "generations.jsonl", records)
    write_json(output / "metadata.json", {
        "model": config["model_name"], "adapter": args.adapter,
        "base_revision": model.config._commit_hash,
        "data_sha256": file_hash(args.data), "config": config,
        "versions": {p: version(p) for p in ["torch", "transformers", "trl", "peft", "ruaccent", "sentence-transformers"]},
    })


if __name__ == "__main__":
    main()
