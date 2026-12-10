"""Таблица для слепой ручной оценки. Ключ соответствия хранится отдельно."""
import argparse
import csv
import random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/grpo")
    args = parser.parse_args()
    root = Path(args.root)
    before, after = [read_jsonl(root / label / "generations.jsonl") for label in ["before", "after"]]
    if [(r["id"], r["sample"]) for r in before] != [(r["id"], r["sample"]) for r in after]:
        raise ValueError("Генерации не совпадают по запросам")
    pairs = [(a, b) for a, b in zip(before, after) if a["sample"] == 0]
    rng = random.Random(72)
    rng.shuffle(pairs)
    rows, key = [], {}
    for i, (a, b) in enumerate(pairs[:24]):
        candidates = [("before", a), ("after", b)]
        rng.shuffle(candidates)
        for letter, (label, record) in zip(["A", "B"], candidates):
            review_id = f"{i:02d}-{letter}"
            key[review_id] = {"model": label, "id": record["id"]}
            rows.append({"review_id": review_id, "topic": record["topic"], "scheme": record["scheme"],
                         "text": record["text"], "topic_0_5": "", "meaning_0_5": "",
                         "rhythm_0_5": "", "rhyme_0_5": "", "pleasantness_0_5": "", "comment": ""})
    destination = root / "human_review.csv"
    if destination.exists():
        raise FileExistsError("Таблица уже существует; не перезаписываю оценки")
    with destination.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "human_review_key.json", key)
    print(destination)


if __name__ == "__main__":
    main()
