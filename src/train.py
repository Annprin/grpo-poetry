import argparse
import json
from pathlib import Path

from .common import file_hash, load_config, read_json, read_jsonl, write_json, write_jsonl


def main():
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from .generation import evaluate_rows, load_model
    from .reward import PoetryReward

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--resume", help="Путь к checkpoint-N, если запуск прервался")
    args = parser.parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("Для основного обучения нужен NVIDIA GPU. Локально можно запускать тесты награды.")
    if int(__import__("os").environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Этот вариант рассчитан на одну GPU; запускай через python, без torchrun.")
    set_seed(config["seed"])
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "run_config.json").exists() and not args.resume:
        raise FileExistsError("В папке уже есть запуск. Используй --resume или другой output_dir.")
    if args.resume:
        previous = read_json(root / "run_config.json")
        # max_steps можно увеличить, остальная процедура должна остаться прежней.
        for key in config:
            if key not in {"max_steps", "model_revision"} and config[key] != previous.get(key):
                raise ValueError(f"Нельзя менять {key} при resume")
        config["model_revision"] = previous["model_revision"]
        expected_hashes = read_json(root / "data_hashes.json")
        if any(file_hash(f"data/{split}.jsonl") != value for split, value in expected_hashes.items()):
            raise ValueError("Данные изменились после предыдущего запуска")
    model, tokenizer = load_model(config, device="cuda")
    config["model_revision"] = model.config._commit_hash
    write_json(root / "run_config.json", config)
    write_json(root / "data_hashes.json", {s: file_hash(f"data/{s}.jsonl")
                                          for s in ["train", "validation"]})
    train_rows = read_jsonl("data/train.jsonl")
    validation = read_jsonl("data/validation.jsonl")
    if {r["topic"] for r in train_rows} & {r["topic"] for r in validation}:
        raise ValueError("Есть пересечение train и validation")
    reward = PoetryReward(config)

    class SaveLogs(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            with (root / "training_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, **logs}, ensure_ascii=False) + "\n")

    class Validation(TrainerCallback):
        def __init__(self):
            path = root / "best_score.json"
            self.best = read_json(path)["reward"] if args.resume and path.exists() else -1.0
            self.last_step = -1

        def check(self, state, model):
            if self.last_step == state.global_step:
                return
            self.last_step = state.global_step
            records = evaluate_rows(model, tokenizer, validation, reward, config, samples=1)
            score = sum(r["metrics"]["reward"] for r in records) / len(records)
            write_jsonl(root / "validation" / f"step-{state.global_step}.jsonl", records)
            with (root / "validation_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "reward": score}) + "\n")
            if score > self.best:
                self.best = score
                model.save_pretrained(root / "best")
                tokenizer.save_pretrained(root / "best")
                write_json(root / "best" / "run_config.json", config)
                write_json(root / "best_score.json", {"step": state.global_step, "reward": score})

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step % config["validation_every"] == 0:
                self.check(state, model)

        def on_train_end(self, args, state, control, model=None, **kwargs):
            self.check(state, model)

    bf16 = torch.cuda.is_bf16_supported()
    training_args = GRPOConfig(
        output_dir=str(root), max_steps=config["max_steps"],
        learning_rate=config["learning_rate"], warmup_ratio=0.1,
        lr_scheduler_type="cosine", optim="adamw_torch", max_grad_norm=1.0,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_generations=config["num_generations"],
        max_prompt_length=config["max_prompt_length"],
        max_completion_length=config["max_completion_length"],
        temperature=config["temperature"], top_p=config["top_p"], top_k=0,
        beta=config["beta"], loss_type="grpo", scale_rewards="group",
        num_iterations=1, disable_dropout=True, use_vllm=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16, logging_steps=config["logging_steps"],
        logging_first_step=True, save_steps=config["save_steps"], save_total_limit=2,
        report_to="none", remove_unused_columns=False, seed=config["seed"],
        data_seed=config["seed"], eval_strategy="no",
    )
    lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                      lora_dropout=0.0, task_type="CAUSAL_LM", bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=model, processing_class=tokenizer,
                          reward_funcs=reward.trl_function(), args=training_args,
                          train_dataset=Dataset.from_list(train_rows), peft_config=lora,
                          callbacks=[SaveLogs(), Validation()])
    trainer.model.print_trainable_parameters()
    result = trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(root / "last"))
    tokenizer.save_pretrained(root / "last")
    write_json(root / "last" / "run_config.json", config)
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    print(f"Лучший адаптер: {root / 'best'}")


if __name__ == "__main__":
    main()
