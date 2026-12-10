"""Быстрая проверка SFT на validation, пока готовится смысловой оценщик."""
from src.common import read_json, read_jsonl, write_jsonl, write_json
from .generation import evaluate_rows
from .model import load
from .reward import Reward


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--stage", default="sft", choices=["base", "sft"])
    args = parser.parse_args()
    config = read_json(args.config)
    model, tokenizer = load(config, args.stage)
    reward = Reward(config, use_judge=False)
    records = evaluate_rows(model, tokenizer, read_jsonl(config.get("data_dir", "data/v2") + "/validation.jsonl"), reward, config, samples=1)
    for row in records:
        row["evaluation"] = "prosody_only"
        for key in ["meaning", "judge_coherence", "judge_topic", "reward"]:
            row["metrics"].pop(key, None)
    write_jsonl(config["output_dir"] + "/prosody_probe.jsonl", records)
    keys = ["meter", "rhyme", "both_rhyme_pairs", "syllable_accuracy", "all_lines_correct_syllables", "novelty", "strict_format"]
    summary = {k: sum(row["metrics"][k] for row in records) / len(records) for k in keys}
    summary["note"] = "Только validation-просодия; смысл не оценивался, полная награда здесь не используется"
    write_json(config["output_dir"] + "/prosody_probe.json", summary)
    print(summary)
    for row in records[:3]:
        print(row["topic"],row["scheme"],"\n",row["text"])
