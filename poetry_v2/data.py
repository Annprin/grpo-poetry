"""Новый закрытый test. Выбор параметров — только по validation."""
from pathlib import Path
import hashlib
from src.common import read_jsonl, write_jsonl, write_json, file_hash
from .prompts import prompt

VALIDATION = [
    "летняя ночь над рекой", "старый дом на рассвете", "ожидание письма от друга", "дорога через осенний лес",
    "огонь в деревенской печи", "птица у зимнего окна", "возвращение домой после долгой поездки", "прощание с уходящим днём",
]
FINAL_TEST = [
    "маяк на далёком мысе", "тишина пустой библиотеки", "первый день в новом доме", "потерянный ключ",
    "сад после ночной грозы", "рыбак перед рассветом", "свет в окне незнакомого дома", "долгожданное примирение",
    "старые часы на стене", "лодочная пристань весной", "неожиданный звонок старого друга", "следы на свежем песке",
    "письмо самому себе в будущем", "последний лист на яблоне", "заброшенная мельница", "новая книга на столе",
    "огонёк костра в горах", "утро перед дальней дорогой", "собака ждёт хозяина", "зеркало в пустой комнате",
    "воздушный змей над лугом", "запах свежего хлеба", "старинная фотография", "человек сажает дерево",
]


def build():
    root = Path("data/v2")
    rows = read_jsonl(root / "captioned.jsonl")
    held_out = {s.lower().strip() for s in VALIDATION + FINAL_TEST}
    sft = [r for r in rows if r["topic"].lower().strip() not in held_out]
    for split in ["train", "validation"]:
        write_jsonl(root / f"sft_{split}.jsonl", [r for r in sft if r["split"] == split])
    topics = sorted({r["topic"] for r in sft if r["split"] == "train"})
    manifest = {"test_policy": "final_test не оценивается до записи final_model_frozen.json; старый test используется только как результат v1",
                "sft_split": "по целым произведениям", "splits": {}}
    for split, topics_for_split in [("train", topics), ("validation", VALIDATION), ("final_test", FINAL_TEST)]:
        prompts = []
        for i, topic in enumerate(topics_for_split):
            for scheme in ["ABAB", "AABB", "ABBA"]:
                prompts.append({"id": f"v2-{split}-{i:04d}-{scheme}", "topic": topic,
                                "mood": "по теме", "scheme": scheme, "group": topic,
                                "prompt": prompt(topic, scheme)})
        path = root / f"{split}.jsonl"
        write_jsonl(path, prompts)
        manifest["splits"][split] = {"topics": len(topics_for_split), "rows": len(prompts), "sha256": file_hash(path)}
    write_json(root / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    build()
