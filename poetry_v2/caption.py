"""Модель формулирует темы для готовых хороших стихов, не пишет сами стихи."""
import json
from pathlib import Path
import re

from src.common import read_json, read_jsonl, write_json
from .model import load


def main():
    import torch
    config = read_json("configs/v2.json")
    rows = read_jsonl("data/v2/sft_candidates.jsonl")
    output = Path("data/v2/captioned.jsonl")
    existing = read_jsonl(output) if output.exists() else []
    done = {r["id"] for r in existing}
    remaining = [r for r in rows if r["id"] not in done]
    model, tokenizer = load(config)
    with output.open("a", encoding="utf-8", buffering=1) as f:
        for start in range(0, len(remaining), 16):
            batch = remaining[start:start + 16]
            prompts = [[{"role": "user", "content": (
                "Прочитай четверостишие и назови его главную тему одной короткой фразой из 3–8 слов. "
                "Не упоминай автора, размер или слово «стихотворение». Не объясняй ответ.\n\n" + row["text"]
            )}] for row in batch]
            strings = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
            inputs = tokenizer(strings, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=28, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            texts = tokenizer.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for row, text in zip(batch, texts):
                topic = re.sub(r"^(тема|ответ)\s*:\s*", "", text.strip(), flags=re.IGNORECASE).strip(' "«»\n.')
                topic = topic.splitlines()[0][:130] if topic else row["title"]
                if not re.search(r"[а-яё]", topic, flags=re.IGNORECASE):
                    topic = row["title"]
                f.write(json.dumps({**row, "topic": topic}, ensure_ascii=False) + "\n")
            print(f"Темы готовы: {len(existing) + min(start + 16, len(remaining))}/{len(rows)}", flush=True)
    write_json("data/v2/caption_metadata.json", {
        "model": config["model_name"], "revision": config["model_revision"],
        "method": "greedy, batch 16; тема сформулирована по тексту; gold стихи не генерировались",
    })


if __name__ == "__main__":
    main()
