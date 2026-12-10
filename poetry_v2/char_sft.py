"""SFT учит формат условной генерации; акценты берутся из исходной разметки."""
from pathlib import Path
import json
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed, TrainerCallback
from trl import SFTConfig, SFTTrainer

from src.common import read_json, read_jsonl, write_json
from .model import load


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char.json")
    args = parser.parse_args()
    config = read_json(args.config)
    set_seed(config["seed"])
    root = Path(config["output_dir"]) / "sft"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "best/adapter_model.safetensors").exists():
        raise FileExistsError("Char SFT уже сохранён")
    splits = {split: Dataset.from_list([{k: r[k] for k in ["prompt", "completion"]}
                                       for r in read_jsonl(f"data/char/sft_{split}.jsonl")])
              for split in ["train", "validation"]}
    model, tokenizer = load(config, "base")

    class Logs(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                with (root / "log.jsonl").open("a") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    args = SFTConfig(output_dir=str(root), num_train_epochs=config["sft_epochs"], learning_rate=config["sft_lr"],
                     per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=4,
                     max_length=640, completion_only_loss=True, packing=False,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     bf16=True, fp16=False, optim="adamw_torch", warmup_ratio=0.05, lr_scheduler_type="cosine",
                     logging_steps=5, eval_strategy="epoch", save_strategy="epoch", save_only_model=True,
                     save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
                     greater_is_better=False, report_to="none", seed=config["seed"])
    lora = LoraConfig(r=config["sft_lora_r"], lora_alpha=2 * config["sft_lora_r"], lora_dropout=0.05, task_type="CAUSAL_LM", bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=args,
                         train_dataset=splits["train"], eval_dataset=splits["validation"], peft_config=lora,
                         callbacks=[Logs()])
    trainer.train()
    trainer.save_model(config["sft_dir"])
    tokenizer.save_pretrained(config["sft_dir"])
    write_json(root / "summary.json", {"best_checkpoint": trainer.state.best_model_checkpoint,
                                        "best_eval_loss": trainer.state.best_metric,
                                        "train_rows": len(splits["train"]), "validation_rows": len(splits["validation"])})


if __name__ == "__main__":
    main()
