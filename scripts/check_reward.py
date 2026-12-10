"""Проверка настоящих вспомогательных моделей на тексте, написанном вручную."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_config, write_json
from src.reward import PoetryReward


if __name__ == "__main__":
    import torch
    from huggingface_hub import model_info
    torch.set_num_threads(2)
    config = load_config()
    config["semantic_revision"] = model_info(config["semantic_model"]).sha
    config["accent_revision"] = model_info("ruaccent/accentuator").sha
    reward = PoetryReward(config)
    text = ("Вдали шумит ночной прибой\n"
            "И ветер спорит с тишиной\n"
            "Горит над крышей звёздный свет\n"
            "И шлёт ушедшим свой привет")
    scores = reward.score_batch([text, "прибой прибой прибой\n" * 4, ""],
                                ["вечер у моря"] * 3, ["AABB"] * 3)
    assert scores[0]["reward"] > scores[1]["reward"] > scores[2]["reward"], scores
    result = {"kind": "Проверка reward на ручных примерах, не результат обучения",
              "semantic_revision": config["semantic_revision"], "accent_revision": config["accent_revision"],
              "manual_poem": text, "accented": [reward.accent(line) for line in text.splitlines()],
              "scores": scores}
    write_json("artifacts/reward_check.json", result)
    print(result)
