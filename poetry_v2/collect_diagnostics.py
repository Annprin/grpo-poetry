"""Сохраняю неудачные validation-пробы, не маскируя их под финальные метрики."""
from pathlib import Path
from src.common import read_json, read_jsonl, write_json, write_jsonl


if __name__ == "__main__":
    out = Path("artifacts/prior_validation")
    for version in ["v2", "v3", "v4"]:
        source = Path("outputs") / version / "prosody_probe"
        if not (source / "generations.jsonl").exists():
            continue
        records = read_jsonl(source / "generations.jsonl")
        for row in records:
            for key in ["reward", "meaning", "judge_coherence", "judge_topic"]:
                row["metrics"].pop(key, None)
        write_jsonl(out / version / "generations.jsonl", records)
        write_json(out / version / "summary.json", {"evaluation": "prosody_only, no meaning judge",
                   "config": read_json(f"configs/{version}.json"),
                   "means": {key: sum(r["metrics"][key] for r in records) / len(records)
                             for key in records[0]["metrics"]}})
