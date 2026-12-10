"""Пустая таблица для читателя. Оценки не придумываю."""
import csv
import random
from pathlib import Path
from src.common import read_json, read_jsonl, write_json


def main():
    config = read_json("configs/final.json")
    root = Path(config["output_dir"])
    rows = {s: [r for r in read_jsonl(root / f"{s}_test/generations.jsonl") if r["sample"] == 0]
            for s in ["sft", "grpo"]}
    rng = random.Random(72)
    order = list(range(len(rows["sft"])))
    rng.shuffle(order)
    sheet, key = [], {}
    for i, index in enumerate(order):
        variants = ["sft", "grpo"]
        rng.shuffle(variants)
        for letter, stage in zip(["A", "B"], variants):
            record = rows[stage][index]
            rid = f"{i:02d}-{letter}"
            key[rid] = {"stage": stage, "id": record["id"], "sample": 0}
            sheet.append({"review_id": rid, "topic": record["topic"], "text": record["text"],
                          "topic_0_5": "", "meaning_0_5": "", "rhythm_0_5": "", "rhyme_0_5": "",
                          "pleasantness_0_5": "", "comment": ""})
    destination = root / "human_review.csv"
    if destination.exists():
        raise FileExistsError(destination)
    with destination.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    write_json(root / "human_review_key.json", key)


if __name__ == "__main__":
    main()
