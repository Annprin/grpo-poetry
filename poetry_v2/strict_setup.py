"""Те же SFT-веса и генерации; пересчёт baseline новой версией reward."""
from pathlib import Path
import shutil
from src.common import read_json, read_jsonl, write_json, write_jsonl, file_hash
from .reward import Reward


if __name__ == "__main__":
    config = read_json("configs/char13_strict.json")
    root = Path(config["output_dir"])
    root.mkdir(exist_ok=True)
    if (root / "sft/best").exists():
        raise FileExistsError("Подготовка уже выполнялась")
    shutil.copytree("outputs/char13/sft/best", root / "sft/best")
    shutil.copy2("outputs/char13/sft/summary.json", root / "sft/summary.json")
    source = "outputs/char13/initial_validation/generations.jsonl"
    rows = read_jsonl(source)
    reward = Reward(config)
    scores = reward.score_batch([r["text"] for r in rows], [r["topic"] for r in rows], [r["scheme"] for r in rows])
    write_jsonl(root / "initial_validation/generations.jsonl", [{**r, "metrics": s} for r, s in zip(rows, scores)])
    write_json(root / "initial_validation/summary.json", {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]})
    write_json(root / "initial_validation/metadata.json", {
        "stage": "sft", "config": config, "source_generations_sha256": file_hash(source),
        "method": "same stored SFT generations and seeds, re-scored with strict rhyme; no resampling",
        "sft_weights_sha256": file_hash(root / "sft/best/adapter_model.safetensors")})
    write_json(root / "resolved_config.json", config)
