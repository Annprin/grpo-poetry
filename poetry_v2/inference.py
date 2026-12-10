"""Один вызов — одно стихотворение, без отбора кандидатов по reward."""
import argparse
from src.common import read_json
from .char_data import make_prompt
from .generation import generate
from .model import load


def write_poem(model, tokenizer, topic, config, seed=42):
    if not topic.strip():
        raise ValueError("Нужно задать тему")
    return generate(model, tokenizer, make_prompt(topic.strip()), seed,
                    config["eval_max_new_tokens"], config["eval_temperature"], config["eval_top_p"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--stage", choices=["base", "sft", "grpo"], default="grpo")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = read_json(args.config)
    model, tokenizer = load(config, args.stage)
    print(write_poem(model, tokenizer, args.topic, config, args.seed)["text"])
