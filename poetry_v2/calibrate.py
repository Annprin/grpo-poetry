"""Проверяю награду на отдельном gold-наборе и испорченных версиях."""
import random
from statistics import mean
from src.common import read_json, read_jsonl, write_json
from .reward import Reward


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2.json")
    args = parser.parse_args()
    config = read_json(args.config)
    reward = Reward(config)
    rows = read_jsonl("data/v2/calibration.jsonl")
    texts, topics, schemes = [], [], []
    rng = random.Random(211)
    for row in rows:
        corrupted = []
        for line in row["text"].splitlines():
            tokens = line.split()
            rng.shuffle(tokens)
            corrupted.append(" ".join(tokens))
        texts.extend([row["text"], "\n".join(corrupted)])
        topics.extend(["русское лирическое стихотворение"] * 2)
        schemes.extend([row["scheme"]] * 2)
    scores = reward.score_batch(texts, topics, schemes)
    pairs = list(zip(scores[::2], scores[1::2]))
    result = {
        "source": "80 отложенных строф RIFMA; строки исключены из SFT",
        "corruption": "перестановка слов внутри строк; число слогов сохранено",
        "gold_mean": {key: mean(a[key] for a, _ in pairs) for key in ["meter", "rhyme", "reward", "judge_coherence"]},
        "shuffled_mean": {key: mean(b[key] for _, b in pairs) for key in ["meter", "rhyme", "reward", "judge_coherence"]},
        "reward_pairwise_accuracy": mean(a["reward"] > b["reward"] for a, b in pairs),
        "meter_pairwise_accuracy": mean(a["meter"] > b["meter"] for a, b in pairs),
    }
    write_json(config["output_dir"] + "/reward_calibration.json", result)
    print(result)


if __name__ == "__main__":
    main()
