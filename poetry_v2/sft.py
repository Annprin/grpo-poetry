"""Небольшой SFT-разогрев. Его вклад будет показан отдельно от GRPO."""
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed, TrainerCallback
from trl import SFTConfig, SFTTrainer

from src.common import read_json, read_jsonl, write_json
from .model import load
from .prompts import prompt


def main():
    import torch
    config = read_json("configs/v2.json")
    set_seed(config["seed"])
    rows = read_jsonl("data/v2/sft_train.jsonl") + read_jsonl("data/v2/sft_validation.jsonl")
    root = Path(config["output_dir"]) / "sft"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "best/adapter_model.safetensors").exists():
        raise FileExistsError("SFT уже обучен; не перезаписываю")
    splits = {}
    for split in ["train", "validation"]:
        selected = [r for r in rows if r["split"] == split]
        splits[split] = Dataset.from_list([
            {"prompt": prompt(r["topic"], r["scheme"]),
             "completion": [{"role": "assistant", "content": r["text"]}]} for r in selected
        ])
    model, tokenizer = load(config)

    class Logs(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            import json
            if logs:
                with (root / "log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    args = SFTConfig(
        output_dir=str(root), num_train_epochs=config["sft_epochs"], learning_rate=config["sft_lr"],
        per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=2,
        max_length=384, completion_only_loss=True, packing=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, fp16=False, optim="adamw_torch", warmup_ratio=0.05, lr_scheduler_type="cosine",
        logging_steps=5, eval_strategy="epoch", save_strategy="epoch", save_only_model=True,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", seed=config["seed"],
    )
    lora = LoraConfig(r=config["sft_lora_r"], lora_alpha=64, lora_dropout=0.05,
                      task_type="CAUSAL_LM", bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=args,
                         train_dataset=splits["train"], eval_dataset=splits["validation"],
                         peft_config=lora, callbacks=[Logs()])
    trainer.train()
    trainer.save_model(config["sft_dir"])
    tokenizer.save_pretrained(config["sft_dir"])
    write_json(Path(config["sft_dir"]) / "run_config.json", config)
    write_json(root / "summary.json", {"best_checkpoint": trainer.state.best_model_checkpoint,
                                        "best_eval_loss": trainer.state.best_metric,
                                        "train_rows": len(splits["train"]), "validation_rows": len(splits["validation"])})


if __name__ == "__main__":
    main()
