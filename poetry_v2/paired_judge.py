"""Дополнительная попарная оценка смысла тем же замороженным LLM.

Порядок A/B проверяется в обе стороны. Это не человеческая оценка
и не независимая от модели награды модель.
"""
from pathlib import Path
from statistics import mean
from src.common import read_json, read_jsonl, write_json, file_hash


def run(config):
    root = Path(config["output_dir"])
    destination = root / "comparison/paired_meaning.json"
    frozen_hash = file_hash(root / "final_model_frozen.json")
    if destination.exists():
        result = read_json(destination)
        if result["frozen_sha256"] != frozen_hash:
            raise ValueError("Попарная оценка относится к другой модели")
        return result
    before, after = [read_jsonl(root / f"{s}_test/generations.jsonl") for s in ["sft", "grpo"]]
    pairs = [(a, b) for a, b in zip(before, after) if a["sample"] == 0]
    if any((a["id"], a["seed"]) != (b["id"], b["seed"]) for a, b in pairs):
        raise ValueError("Не совпадают пары")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_name, revision = config["judge_model"], config["judge_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=torch.bfloat16,
                                               device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    digit_tokens = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(3)]
    if any(len(ids) != 1 for ids in digit_tokens):
        raise ValueError("Метки должны быть одним токеном")
    digit_ids = torch.tensor([v[0] for v in digit_tokens], device=model.device)
    rubric = ("Сравни два русских четверостишия по смыслу, естественности языка и соответствию теме. "
              "Игнорируй рифму и ритм. Проверь, что фразы грамматически и логически связаны, "
              "образы понятны, а заданная тема раскрыта. Не оправдывай случайные словосочетания метафорой. "
              "Ответ: 0 — качество одинаковое, 1 — лучше A, 2 — лучше B. Ответь только цифрой.")
    prompts = []
    for a, b in pairs:
        for first, second in [(a, b), (b, a)]:
            prompts.append(tokenizer.apply_chat_template([
                {"role": "system", "content": "Ты строгий редактор. Сравниваешь анонимные тексты, не знаешь их авторов."},
                {"role": "user", "content": rubric + "\nТема: " + a["topic"] + "\nA:\n" + first["text"]
                 + "\nB:\n" + second["text"] + "\nОтвет:"},
            ], tokenize=False, add_generation_prompt=True))
    probabilities = []
    for start in range(0, len(prompts), 8):
        inputs = tokenizer(prompts[start:start + 8], padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :].float()
            probabilities += logits[:, digit_ids].softmax(-1).cpu().tolist()
    details = []
    for i, (a, b) in enumerate(pairs):
        forward, reverse = probabilities[2 * i:2 * i + 2]
        # В прямом порядке GRPO = B, в обратном GRPO = A.
        score = ((forward[2] - forward[1]) + (reverse[1] - reverse[2])) / 2
        def choice(probs):
            return max(range(3), key=lambda j: probs[j])
        first, second = choice(forward), choice(reverse)
        consistent = (first == second == 0) or (first == 1 and second == 2) or (first == 2 and second == 1)
        details.append({"topic": a["topic"], "id": a["id"], "seed": a["seed"],
                        "probabilities_sft_grpo": forward, "probabilities_grpo_sft": reverse,
                        "preference_for_grpo": score, "order_consistent": consistent})
    result = {"kind": "LLM pairwise, same frozen judge, first seed of all 24 test topics, both orders",
              "model": model_name, "revision": revision, "rubric": rubric,
              "frozen_sha256": frozen_hash, "mean_preference_for_grpo": mean(d["preference_for_grpo"] for d in details),
              "positive_topics": sum(d["preference_for_grpo"] > 0 for d in details),
              "negative_topics": sum(d["preference_for_grpo"] < 0 for d in details),
              "order_consistent_topics": sum(d["order_consistent"] for d in details),
              "topics": len(details), "details": details}
    write_json(destination, result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char13.json")
    run(read_json(parser.parse_args().config))
