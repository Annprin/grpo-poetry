"""Замороженная Qwen 7B оценивает только смысл и тему, не ритм.

Сервис доступен только на 127.0.0.1. Его запускаю на второй GPU.
Сохраняются вероятности всех оценок, а не только итоговый балл.
"""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3

import torch
from src.common import read_json
from .model import load

RUBRICS = {
    "meaning": (
        "Оцени смысловую связность и естественность русского текста. Не оценивай рифму, ритм и число строк. "
        "0: бессвязный набор слов; 1: серьёзные смысловые или грамматические ошибки; "
        "2: смысл понятен частично, есть неестественные сочетания или противоречия; "
        "3: связный понятный текст с небольшими шероховатостями; 4: связный естественный текст и ясный образ. "
        "Не считай любые случайные сочетания красивой метафорой."
    ),
    "topic": (
        "Оцени соответствие текста заданной теме. Не оценивай рифму, ритм и число строк. "
        "0: совершенно другая тема; 1: лишь случайное слово по теме; 2: частичное соответствие; "
        "3: в основном по теме; 4: тема ясно раскрывается во всём тексте."
    ),
}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = read_json(args.config)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_name = config["judge_model"]
    revision = config["judge_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision,
                                               torch_dtype=torch.bfloat16, device_map={"": 0},
                                               attn_implementation="sdpa")
    model.eval()
    digit_ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(5)]
    if any(len(ids) != 1 for ids in digit_ids):
        raise RuntimeError("Оценки 0–4 должны соответствовать одному токену")
    digits = torch.tensor([ids[0] for ids in digit_ids], device="cuda")
    path = Path(config["output_dir"])
    path.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path / "judge_cache.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.commit()

    def score(items):
        results, missing = [None] * len(items), []
        for i, item in enumerate(items):
            key = hashlib.sha256(json.dumps({"item": item, "rubrics": RUBRICS,
                                           "model": revision}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            cached = db.execute("SELECT payload FROM scores WHERE key=?", (key,)).fetchone()
            if cached:
                results[i] = json.loads(cached[0])
            else:
                missing.append((i, item, key))
        for start in range(0, len(missing), 8):
            batch = missing[start:start + 8]
            texts = []
            for _, item, _ in batch:
                for rubric in RUBRICS.values():
                    messages = [
                        {"role": "system", "content": "Ты строгий редактор русских текстов. Ответь одной цифрой от 0 до 4, без пояснений."},
                        {"role": "user", "content": rubric + "\nТема: " + item["topic"] + "\nТекст:\n" + item["text"] + "\nОценка:"},
                    ]
                    texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=768, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                logits = model(**inputs, logits_to_keep=1).logits[:, -1, :].float()
                probs = logits[:, digits].softmax(-1).cpu().tolist()
            for j, (index, item, key) in enumerate(batch):
                pair = probs[2 * j:2 * j + 2]
                result = {}
                for name, probabilities in zip(RUBRICS, pair):
                    result[name] = min(1.0, max(0.0, sum(i * p for i, p in enumerate(probabilities)) / 4))
                    result[name + "_probabilities"] = probabilities
                results[index] = result
                db.execute("INSERT OR REPLACE INTO scores VALUES (?,?)", (key, json.dumps(result)))
                with (path / "judge_audit.jsonl").open("a", encoding="utf-8") as audit:
                    audit.write(json.dumps({"key": key, **item, **result}, ensure_ascii=False) + "\n")
            db.commit()
        return results

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ready": True, "model": model_name, "revision": revision}).encode())

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > 1_000_000:
                    raise ValueError("Слишком большой запрос")
                items = json.loads(self.rfile.read(size))["items"]
                result = score(items)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())
            except Exception as e:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(str(e).encode())

        def log_message(self, fmt, *args):
            pass

    print("JUDGE_READY 127.0.0.1:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()


if __name__ == "__main__":
    main()
