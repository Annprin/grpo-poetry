"""GRPO с LoRA/QLoRA; reference — база или база с SFT, по конфигурации."""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from src.common import read_json, read_jsonl, write_json, write_jsonl, file_hash
from .generation import evaluate_rows
from .model import load
from .reward import Reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--resume")
    args = parser.parse_args()
    config = read_json(args.config)
    set_seed(config["seed"])
    root = Path(config["output_dir"]) / "grpo"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "run_config.json").exists() and not args.resume:
        raise FileExistsError("Запуск уже есть; используй --resume")
    if args.resume and read_json(root / "run_config.json") != config:
        raise ValueError("Конфигурация изменилась после прерывания")
    data_dir = config.get("data_dir", "data/v2")
    train_rows = read_jsonl(data_dir + "/train.jsonl")
    validation = read_jsonl(data_dir + "/validation.jsonl")
    hashes = {s: file_hash(f"{data_dir}/{s}.jsonl") for s in ["train", "validation"]}
    if args.resume and read_json(root / "data_hashes.json") != hashes:
        raise ValueError("Данные изменились после прерывания")
    if {r["topic"] for r in train_rows} & {r["topic"] for r in validation}:
        raise ValueError("Есть пересечение train / validation")
    write_json(root / "run_config.json", config)
    write_json(root / "data_hashes.json", hashes)
    # При warm_start=False используется исходная база без SFT.
    model, tokenizer = load(config, stage="sft")
    reward = Reward(config)
    baseline_path = Path(config.get("baseline_validation", str(Path(config["output_dir"]) / "initial_validation/generations.jsonl")))
    baseline_records = read_jsonl(baseline_path)
    baseline_reward = sum(r["metrics"]["reward"] for r in baseline_records) / len(baseline_records)
    baseline_meter = sum(r["metrics"]["meter"] for r in baseline_records) / len(baseline_records)
    baseline_rhyme = sum(r["metrics"]["rhyme"] for r in baseline_records) / len(baseline_records)
    meter_floor = max(0.6, 0.9 * baseline_meter)
    rhyme_floor = max(0.6, 0.9 * baseline_rhyme)
    write_json(root / "selection_policy.json", {"meter_floor": meter_floor, "rhyme_floor": rhyme_floor,
                                                "principle": "Повышение награды не должно достигаться ценой слабой просодии"})
    reference = {
        "base_model": config["model_name"], "revision": config["model_revision"],
        "sft_adapter": config["sft_dir"] if config.get("warm_start", True) else None,
        "method": "disable RL adapter => reference policy",
    }
    if config.get("warm_start", True):
        reference["sft_weights_sha256"] = file_hash(Path(config["sft_dir"]) / "adapter_model.safetensors")
    write_json(root / "reference_policy.json", reference)

    class Logs(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                with (root / "training_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    class Validation(TrainerCallback):
        def __init__(self):
            self.best = read_json(root / "best_score.json")["reward"] if args.resume and (root / "best_score.json").exists() else baseline_reward
            self.last_step = -1
            self.stale = 0

        def check(self, state, model, control):
            if state.global_step == self.last_step:
                return
            self.last_step = state.global_step
            records = evaluate_rows(model, tokenizer, validation, reward, config, samples=config.get("validation_samples", 1))
            keys = records[0]["metrics"]
            metrics = {key: sum(r["metrics"][key] for r in records) / len(records) for key in keys}
            write_jsonl(root / "validation" / f"step-{state.global_step}.jsonl", records)
            with (root / "validation_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, **metrics}) + "\n")
            feasible = metrics["meter"] >= meter_floor and metrics["rhyme"] >= rhyme_floor
            if feasible and metrics["reward"] > self.best:
                self.best = metrics["reward"]
                self.stale = 0
                model.save_pretrained(root / "best")
                tokenizer.save_pretrained(root / "best")
                write_json(root / "best/run_config.json", config)
                write_json(root / "best_score.json", {"step": state.global_step, **metrics})
            else:
                self.stale += 1
                if self.stale >= config.get("patience", 3):
                    control.should_training_stop = True

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step % config["validation_every"] == 0:
                self.check(state, model, control)

        def on_train_end(self, args, state, control, model=None, **kwargs):
            self.check(state, model, control)

    training_args = GRPOConfig(
        output_dir=str(root), max_steps=config["max_steps"], learning_rate=config["learning_rate"],
        warmup_ratio=0.05, lr_scheduler_type="cosine", optim="adamw_torch", max_grad_norm=1.0,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_generations=config["num_generations"], max_prompt_length=config["max_prompt_length"],
        max_completion_length=config["max_completion_length"], temperature=config["temperature"],
        top_p=config["top_p"], top_k=0, beta=config["beta"], loss_type="grpo", scale_rewards="group",
        num_iterations=1, disable_dropout=True, use_vllm=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, fp16=False, logging_steps=config["logging_steps"], logging_first_step=True,
        save_steps=config["save_steps"], save_total_limit=2, report_to="none", remove_unused_columns=False,
        seed=config["seed"], data_seed=config["seed"], eval_strategy="no",
    )
    lora = LoraConfig(r=config["lora_r"], lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    class PoetryTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            import torch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return super()._generate_and_score_completions(inputs)

    trainer = PoetryTrainer(model=model, processing_class=tokenizer, args=training_args,
                          reward_funcs=reward.trl_function(), train_dataset=Dataset.from_list(train_rows),
                          peft_config=lora, callbacks=[Logs(), Validation()])
    if not args.resume:
        trainer.model.save_pretrained(root / "best")
        tokenizer.save_pretrained(root / "best")
        write_json(root / "best/run_config.json", config)
        write_json(root / "best_score.json", {"step": 0, "reward": baseline_reward,
                                               "note": "Нулевая RL-адаптация равна исходной политике; не выбираем ухудшившуюся модель"})
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(root / "last"))
    tokenizer.save_pretrained(root / "last")
    write_json(root / "last/run_config.json", config)
    trainer.save_state()


if __name__ == "__main__":
    main()
