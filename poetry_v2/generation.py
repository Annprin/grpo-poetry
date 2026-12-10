"""Одинаковый autocast для baseline, QLoRA и демонстрации."""
import torch
from contextlib import nullcontext
from src.generation import generate as _generate, fixed_seed
from src.prosody import plain


def generate(*args, **kwargs):
    context = torch.autocast("cuda", dtype=torch.bfloat16) if args[0].device.type == "cuda" else nullcontext()
    with context:
        model, tokenizer, prompt = args[:3]
        if not isinstance(prompt, str):
            return _generate(*args, **kwargs)
        seed = kwargs.get("seed", args[3] if len(args) > 3 else 42)
        limit = kwargs.get("max_new_tokens", args[4] if len(args) > 4 else 384)
        temperature = kwargs.get("temperature", args[5] if len(args) > 5 else 0.8)
        top_p = kwargs.get("top_p", args[6] if len(args) > 6 else 0.95)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        was_training = model.training
        model.eval()
        try:
            with fixed_seed(seed), torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=limit, do_sample=True,
                                         temperature=temperature, top_p=top_p, top_k=0, use_cache=True,
                                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            ids = output[0, encoded["input_ids"].shape[1]:]
            raw = tokenizer.decode(ids, skip_special_tokens=True)
            text = plain(raw).replace("\u0300", "").replace("\x08", "").strip()
            return {"text": text, "raw_completion": raw, "length_tokens": len(ids),
                    "truncated": bool(len(ids) == limit and ids[-1].item() != tokenizer.eos_token_id)}
        finally:
            model.train(was_training)


def evaluate_rows(model, tokenizer, rows, reward, config, samples=None):
    samples = config["eval_samples"] if samples is None else samples
    records = []
    for index, row in enumerate(rows):
        for sample in range(samples):
            seed = config["eval_seed"] + index * 100 + sample
            result = generate(model, tokenizer, row["prompt"], seed,
                              config["eval_max_new_tokens"], config["eval_temperature"], config["eval_top_p"])
            records.append({**row, **result, "seed": seed, "sample": sample})
        print(f"Оценено запросов: {index + 1}/{len(rows)}", flush=True)
    metrics = reward.score_batch([r["text"] for r in records], [r["topic"] for r in records], [r["scheme"] for r in records])
    return [{**record, "metrics": metric} for record, metric in zip(records, metrics)]
