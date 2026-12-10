"""Основной вариант: перекрёстная рифмовка; тема задаётся одной фразой."""
import re
from pathlib import Path
from src.common import read_json, read_jsonl, write_jsonl, write_json, file_hash
from .data import VALIDATION, FINAL_TEST


def make_prompt(topic):
    return "<s>Тема: " + topic + "\nРазмер: четырёхстопный ямб. Рифмовка: ABAB. Четыре строки.\n\x08"


def accented_text(lines):
    return "\n".join(re.sub(r"\+([аеёиоуыэюяАЕЁИОУЫЭЮЯ])", lambda m: m[1] + "\u0301", line) for line in lines)


def build():
    root = Path("data/char")
    heldout = {s.lower().strip() for s in VALIDATION + FINAL_TEST}
    rows = [r for r in read_jsonl("data/v2/captioned.jsonl") if r["scheme"] == "ABAB" and r["topic"].lower().strip() not in heldout]
    for split in ["train", "validation"]:
        selected = [r for r in rows if r["split"] == split]
        write_jsonl(root / f"sft_{split}.jsonl", [{**r, "prompt": make_prompt(r["topic"]),
                                                  "completion": accented_text(r["accented"]) + "</s>"} for r in selected])
    topics = sorted({r["topic"] for r in rows if r["split"] == "train" and r["topic"].lower().strip() not in heldout})
    manifest = {"form": "четыре строки, четырёхстопный ямб, ABAB",
                "scope": "Уровень 3 не требует нескольких схем; основная задача фиксирована до открытия final_test",
                "test_topics_unchanged": True, "splits": {}}
    for split, names in [("train", topics), ("validation", VALIDATION), ("final_test", FINAL_TEST)]:
        records = [{"id": f"char-{split}-{i:04d}", "topic": topic, "mood": "по теме", "group": topic,
                    "scheme": "ABAB", "prompt": make_prompt(topic)} for i, topic in enumerate(names)]
        path = root / f"{split}.jsonl"
        write_jsonl(path, records)
        manifest["splits"][split] = {"rows": len(records), "sha256": file_hash(path)}
    write_json(root / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    build()
