"""Отбираю ровные рифмованные строфы; разделяю целыми произведениями."""
import hashlib
import json
from pathlib import Path
import random
import re

from src.common import write_json, write_jsonl, file_hash
from src.prosody import analyze_line, meter_score, rhyme_score, words
from .prosody import poem_meter, rhymes


def normalized(text):
    text = text.replace("+", "").replace("\u0301", "").replace("\u0300", "")
    return " ".join(words(text)).replace("ё", "е")


def convert_accent(text):
    text = text.replace("\\n", "\n").replace("\u0300", "")
    return re.sub(r"([аеёиоуыэюяАЕЁИОУЫЭЮЯ])\u0301", r"+\1", text)


def build():
    root = Path("data/v2")
    source = json.loads((root / "raw/arspoetica.json").read_text())
    rifma = json.loads((root / "raw/rifma_dataset.json").read_text())
    # RIFMA — для калибровки проверяющей программы, не для SFT.
    calibration, excluded_lines = [], set()
    for index, row in enumerate(rifma):
        scheme = row["rhyme_scheme"]
        lines = [s.strip() for s in convert_accent(row["accentuation_markup"]).splitlines() if s.strip()]
        if len(lines) != 4 or scheme not in {"ABAB", "AABB", "ABBA"}:
            continue
        if not all(len(analyze_line(s).stresses) in (8, 9) for s in lines):
            continue
        if poem_meter(lines) < 0.78 or min(rhymes(lines, scheme)[1]) < 0.6:
            continue
        calibration.append({"id": f"rifma-{index}", "accented": lines,
                            "text": "\n".join(s.replace("+", "") for s in lines), "scheme": scheme})
        excluded_lines.update(normalized(s) for s in lines)
        if len(calibration) == 80:
            break
    candidates, seen = [], set()
    for row in source:
        poem_id = hashlib.sha256((row["author"] + "\n" + row["title"] + "\n" + row["poem_text"]).encode()).hexdigest()[:16]
        for block in re.split(r"\n\s*\n", convert_accent(row["accentuation"])):
            lines = [s.strip() for s in block.splitlines() if s.strip()]
            if len(lines) != 4 or not all(len(analyze_line(s).stresses) in (8, 9) for s in lines):
                continue
            if any(normalized(s) in excluded_lines for s in lines):
                continue
            score = poem_meter(lines)
            if score < 0.76:
                continue
            scheme, r = max(((s, rhymes(lines, s)[0]) for s in ["ABAB", "AABB", "ABBA"]), key=lambda x: x[1])
            if min(rhymes(lines, scheme)[1]) < 0.6:
                continue
            text = "\n".join(line.replace("+", "") for line in lines)
            key = normalized(text)
            if key in seen:
                continue
            seen.add(key)
            candidates.append({"id": f"sft-{len(candidates):05d}", "poem_id": poem_id,
                               "author": row["author"], "title": row["title"], "text": text,
                               "accented": lines, "scheme": scheme,
                               "gold_meter": score, "gold_rhyme": r})
    groups = sorted({row["poem_id"] for row in candidates})
    random.Random(1907).shuffle(groups)
    val_groups = set(groups[:max(1, round(len(groups) * 0.12))])
    for row in candidates:
        row["split"] = "validation" if row["poem_id"] in val_groups else "train"
    write_jsonl(root / "sft_candidates.jsonl", candidates)
    write_jsonl(root / "calibration.jsonl", calibration)
    write_json(root / "sources.json", {
        "ArsPoetica": {"url": "https://huggingface.co/datasets/inkoziev/ArsPoetica",
                       "revision": "3b860d3e595bba9846d6bda61fbf6d1afe33ea07", "sha256": file_hash(root / "raw/arspoetica.json")},
        "RIFMA": {"url": "https://github.com/Koziev/Rifma", "sha256": file_hash(root / "raw/rifma_dataset.json")},
        "sft_rows": len(candidates), "sft_poems": len(groups), "calibration_rows": len(calibration),
        "filter": "4 строки, 8/9 слогов, gold meter >= 0.76, обе рифмы >= 0.6; исключены строки калибровки",
        "split": "Полные произведения разделены до генерации тем; общий текст строф дедуплицирован",
    })
    print({"SFT": len(candidates), "calibration": len(calibration), "poems": len(groups)})


if __name__ == "__main__":
    build()
