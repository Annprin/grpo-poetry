"""Ручные контрольные тексты: отделяю форму от смысла и темы."""
from src.common import read_json, write_json
from .reward import Reward


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    args = parser.parse_args()
    good = "Вдали шумит ночной прибой\nГорит над крышей звёздный свет\nИ ветер спорит с тишиной\nИ шлёт ушедшим свой привет"
    nonsense = "Вдали кипит носок ночной\nА стул глотает звёздный свет\nИ чайник спорит с тишиной\nИ шлёт дивану свой привет"
    topic = "ночной морской пейзаж"
    cases = [{"name": "осмысленный ручной пример", "text": good, "topic": topic},
             {"name": "странные сочетания с сохранением ямба и рифмы", "text": nonsense, "topic": topic},
             {"name": "хорошая форма, другая тема", "text": good, "topic": "зимняя прогулка по городу"},
             {"name": "повтор одной строки", "text": "\n".join([good.splitlines()[0]] * 4), "topic": topic},
             {"name": "пустой ответ", "text": "", "topic": topic}]
    reward = Reward(read_json(args.config))
    metrics = reward.score_batch([r["text"] for r in cases], [r["topic"] for r in cases], ["ABAB"] * len(cases))
    result = {"kind": "manually written diagnostic controls, not model generations, no tuning of weights",
              "config": args.config,
              "cases": [{**row, "metrics": score} for row, score in zip(cases, metrics)],
              "good_vs_nonsense_reward_gap": metrics[0]["reward"] - metrics[1]["reward"],
              "good_vs_nonsense_coherence_gap": metrics[0]["judge_coherence"] - metrics[1]["judge_coherence"]}
    write_json("artifacts/reward_controls.json", result)
    print(result)
