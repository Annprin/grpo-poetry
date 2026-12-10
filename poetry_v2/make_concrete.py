"""Конкретные темы из заранее составленного train первого опыта."""
from pathlib import Path
import shutil
from src.common import read_jsonl, write_jsonl, write_json, file_hash
from .char_data import make_prompt


if __name__ == "__main__":
    root = Path("data/char_concrete")
    root.mkdir(exist_ok=True)
    topics = sorted({row["topic"] for row in read_jsonl("data/train.jsonl")})
    heldout = {r["topic"].lower() for split in ["validation", "final_test"]
               for r in read_jsonl(f"data/char/{split}.jsonl")}
    if {t.lower() for t in topics} & heldout:
        raise ValueError("В train попали отложенные темы")
    write_jsonl(root / "train.jsonl", [{"id": f"concrete-{i:03d}", "topic": topic,
                "mood": "по теме", "group": topic, "scheme": "ABAB", "prompt": make_prompt(topic)}
               for i, topic in enumerate(topics)])
    for split in ["validation", "final_test"]:
        shutil.copy2(f"data/char/{split}.jsonl", root / f"{split}.jsonl")
    write_json(root / "manifest.json", {"form": "четыре строки, четырёхстопный ямб, ABAB",
               "source": "48 конкретных тем из train первого опыта, составленного до нового test",
               "source_sha256": file_hash("data/train.jsonl"),
               "splits": {s: {"rows": len(read_jsonl(root / f"{s}.jsonl")), "sha256": file_hash(root / f"{s}.jsonl")}
                          for s in ["train", "validation", "final_test"]}})
