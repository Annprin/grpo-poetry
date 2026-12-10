import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path="configs/train.json"):
    config = read_json(path)
    if abs(sum(config["reward_weights"].values()) - 1) > 1e-8:
        raise ValueError("Веса награды должны давать 1")
    if config["num_generations"] < 2:
        raise ValueError("Для GRPO нужно хотя бы два ответа на запрос")
    batch = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if batch % config["num_generations"]:
        raise ValueError("Размер группы должен делить эффективный batch size")
    return config
