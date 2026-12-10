from contextlib import contextmanager
import random


def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@contextmanager
def fixed_seed(seed):
    """Оценка не меняет генератор случайных чисел продолжающегося обучения."""
    import numpy as np
    import torch
    from transformers import set_seed
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count()))
    try:
        with torch.random.fork_rng(devices=devices):
            set_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def load_model(config, adapter=None, device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .common import read_json
    from pathlib import Path

    device = device or get_device()
    revision = config["model_revision"]
    if adapter is not None:
        info = read_json(Path(adapter) / "run_config.json")
        if info["model_name"] != config["model_name"]:
            raise ValueError("Адаптер относится к другой базовой модели")
        revision = info["model_revision"]
    dtype = torch.float32 if device == "cpu" else (
        torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=revision,
                                              padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"], revision=revision, torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    if sum(p.numel() for p in model.parameters()) > 10_000_000_000:
        raise ValueError("Модель превышает ограничение 10B")
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, seed=42, max_new_tokens=160,
             temperature=0.8, top_p=0.95):
    import torch
    encoded = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    was_training = model.training
    model.eval()
    try:
        with fixed_seed(seed), torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
                repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id, use_cache=True,
            )
        ids = output[0, encoded["input_ids"].shape[1]:]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        return {"text": text, "length_tokens": len(ids),
                "truncated": bool(len(ids) == max_new_tokens and ids[-1].item() != tokenizer.eos_token_id)}
    finally:
        model.train(was_training)


def evaluate_rows(model, tokenizer, rows, reward, config, samples=None):
    records = []
    samples = config["eval_samples"] if samples is None else samples
    for index, row in enumerate(rows):
        for sample in range(samples):
            seed = config["eval_seed"] + index * 100 + sample
            generated = generate(model, tokenizer, row["prompt"], seed,
                                 config["eval_max_new_tokens"], config["eval_temperature"],
                                 config["eval_top_p"])
            records.append({**row, **generated, "sample": sample, "seed": seed})
        print(f"Оценено запросов: {index + 1}/{len(rows)}", flush=True)
    metrics = reward.score_batch([r["text"] for r in records], [r["topic"] for r in records],
                                 [r["scheme"] for r in records])
    return [{**record, "metrics": metric} for record, metric in zip(records, metrics)]
