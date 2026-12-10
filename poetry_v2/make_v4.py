"""Фиксирую few-shot заранее; final test с этими промптами ещё не оценивался."""
import json
from pathlib import Path
from src.common import read_json, read_jsonl, write_json, write_jsonl, file_hash
from .fewshot import add_examples


if __name__ == "__main__":
    root = Path("data/v4")
    manifest = {"source": "Те же темы, что зафиксированы в data/v2; добавлены два постоянных образца формы",
                "few_shot": "poetry_v2/fewshot.py, одинаковый контекст до и после RL", "splits": {}}
    for split in ["train", "validation", "final_test"]:
        rows = read_jsonl(f"data/v2/{split}.jsonl")
        for row in rows:
            row["prompt"] = add_examples(row["prompt"])
            row["id"] = row["id"].replace("v2-", "v4-", 1)
        path = root / f"{split}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][split] = {"rows": len(rows), "sha256": file_hash(path)}
    write_json(root / "manifest.json", manifest)
    config = read_json("configs/v3.json")
    config.update(output_dir="outputs/v4", data_dir="data/v4", max_prompt_length=512,
                  few_shot=True, eval_temperature=0.7)
    write_json("configs/v4.json", config)
    print(manifest)
