"""Выбираю LR по validation; только потом открываю общий final test."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
from src.common import read_json, write_json, file_hash
from .finish_run import freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    pending = read_json("outputs/selection_pending.json")
    for path in pending.get("legacy_candidates", []):
        config = read_json(path)
        source = Path(config["output_dir"]) / "grpo"
        out = Path("artifacts/grpo_candidates/lenient_prototypes") / Path(config["output_dir"]).name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out / "config.json")
        for name in ["training_log.jsonl", "validation_log.jsonl", "best_score.json", "trainer_state.json"]:
            if (source / name).exists():
                shutil.copy2(source / name, out / name)
        if (source / "validation").exists():
            shutil.copytree(source / "validation", out / "validation", dirs_exist_ok=True)
    candidates = []
    for path in pending["candidates"]:
        config = read_json(path)
        root = Path(config["output_dir"])
        if not (root / "grpo/last/adapter_model.safetensors").exists() or not (root / "grpo/trainer_state.json").exists():
            raise RuntimeError(f"Обучение ещё не завершено: {path}")
        if config.get("strict_rhymes"):
            from .balanced_selection import choose
            choose(config)
        best = read_json(root / "grpo/best_score.json")
        candidates.append({"config": path, "learning_rate": config["learning_rate"],
                           "best": best, "config_sha256": file_hash(path)})
        out = Path("artifacts/grpo_candidates") / root.name
        out.mkdir(parents=True, exist_ok=True)
        for name in ["training_log.jsonl", "validation_log.jsonl", "best_score.json", "trainer_state.json", "selection_policy.json"]:
            shutil.copy2(root / "grpo" / name, out / name)
        shutil.copy2(path, out / "config.json")
    eligible = [r for r in candidates if r["best"]["step"] > 0]
    if not eligible:
        raise RuntimeError("Ни один GRPO-запуск не улучшил SFT на validation. Final test остаётся закрытым.")
    winner = max(eligible, key=lambda row: row["best"]["reward"])
    final = Path("configs/final.json")
    if final.exists():
        raise FileExistsError("Итоговая конфигурация уже выбрана")
    shutil.copy2(winner["config"], final)
    config = read_json(final)
    root = Path(config["output_dir"])
    selection = {"selected_utc": datetime.now(timezone.utc).isoformat(), "criterion": pending["criterion"],
                 "candidates": candidates, "winner": winner["config"], "test_used_for_selection": False,
                 "legacy_candidates": pending.get("legacy_candidates", []),
                 "legacy_note": "Early lenient-rhyme prototypes; do not compare reward values directly to strict final run"}
    write_json(root / "candidate_selection.json", selection)
    frozen = root / "final_model_frozen.json"
    if frozen.exists():
        if read_json(frozen)["config_sha256"] != file_hash(final):
            raise ValueError("Конфигурация расходится с зафиксированной")
    else:
        freeze(str(final))
    Path("outputs/selection_pending.json").unlink()
    if args.evaluate:
        for stage in ["base", "sft", "grpo"]:
            subprocess.run([sys.executable, "-u", "-m", "poetry_v2.evaluate", "--config", str(final),
                            "--stage", stage, "--split", "final_test", "--output", str(root / f"{stage}_test")], check=True)
        subprocess.run([sys.executable, "-m", "poetry_v2.finalize", "--config", str(final)], check=True)
    print("Выбрана конфигурация:", winner["config"])


if __name__ == "__main__":
    main()
