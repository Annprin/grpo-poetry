"""Сохраняю кандидаты; финальный выбор не должен ухудшать смысл и тему."""
import argparse
import fcntl
from pathlib import Path
import shutil
import time
from src.common import read_json, read_jsonl, write_json


def collect(config):
    root = Path(config["output_dir"]) / "grpo"
    out = root / "review_candidates"
    out.mkdir(parents=True, exist_ok=True)
    if not (root / "validation_log.jsonl").exists():
        return
    scores = {r["step"]: r for r in read_jsonl(root / "validation_log.jsonl")}
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for step, score in scores.items():
            target = out / f"step-{step}"
            source = root / f"checkpoint-{step}"
            if target.exists() or not (source / "trainer_state.json").exists():
                continue
            pending = out / f".step-{step}.pending"
            pending.mkdir()
            for name in ["adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"]:
                shutil.copy2(source / name, pending / name)
            write_json(pending / "run_config.json", config)
            write_json(pending / "validation_score.json", score)
            pending.rename(target)
            print("Сохранён кандидат", step, flush=True)


def choose(config):
    collect(config)
    root = Path(config["output_dir"]) / "grpo"
    initial = read_json(Path(config["output_dir"]) / "initial_validation/summary.json")
    policy = read_json(root / "selection_policy.json")
    floors = {"meter": policy["meter_floor"], "rhyme": policy["rhyme_floor"],
              "judge_coherence": initial["judge_coherence"], "judge_topic": initial["judge_topic"],
              "topic": initial["topic"]}
    candidates = [(root / "best", read_json(root / "best_score.json"))]
    candidates += [(p, read_json(p / "validation_score.json")) for p in (root / "review_candidates").glob("step-*")]
    eligible = [(p, s) for p, s in candidates if s["step"] > 0 and s["reward"] > initial["reward"]
                and all(s[key] >= floor for key, floor in floors.items())]
    if not eligible:
        raise RuntimeError("Нет кандидата с приростом reward без снижения смысла и темы")
    path, score = max(eligible, key=lambda x: x[1]["reward"])
    write_json(root / "balanced_selection.json", {"policy_set_before_final_test": True, "floors": floors,
              "chosen_step": score["step"], "candidates": [s for _, s in candidates],
              "principle": "No decline in validation coherence or topic; same fixed SFT baseline"})
    if path != root / "best":
        (root / "best").rename(root / "reward_best_before_balance")
        shutil.copytree(path, root / "best")
        write_json(root / "best_score.json", score)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char13_strict.json")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    while True:
        collect(config)
        if not args.watch or (Path(config["output_dir"]) / "grpo/trainer_state.json").exists():
            break
        time.sleep(15)
