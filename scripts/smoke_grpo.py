"""Один настоящий шаг GRPO на случайной крошечной модели, только проверка API.

Результат не является обученной моделью для сдачи и сохраняется во временную папку.
Не скачивает веса из интернета.
"""
import tempfile


def main():
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    torch.set_num_threads(2)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "напиши": 3, "стих": 4,
             "море": 5, "свет": 6, "ветер": 7, "ночь": 8, "луна": 9}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                       eos_token="[EOS]", unk_token="[UNK]")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_layer=1, n_head=2,
                                     n_embd=16, n_positions=64, bos_token_id=1,
                                     eos_token_id=1, pad_token_id=0))
    # Проверяем передачу дополнительных столбцов в функцию награды.
    def check_reward(completions, topic, scheme, **kwargs):
        assert topic == ["море"] * len(completions)
        assert scheme == ["AABB"] * len(completions)
        return [float(text.count("свет")) + 0.1 * len(text.split()) for text in completions]

    with tempfile.TemporaryDirectory() as tmp:
        args = GRPOConfig(output_dir=tmp, use_cpu=True, bf16=False, fp16=False,
                          per_device_train_batch_size=1, gradient_accumulation_steps=4,
                          num_generations=4, max_prompt_length=8, max_completion_length=8,
                          max_steps=1, learning_rate=1e-4, beta=0.04, loss_type="grpo",
                          scale_rewards="group", report_to="none", logging_steps=1,
                          save_strategy="no", gradient_checkpointing=True,
                          gradient_checkpointing_kwargs={"use_reentrant": False},
                          disable_dropout=True, dataloader_pin_memory=False)
        trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=args,
                              train_dataset=Dataset.from_list([
                                  {"prompt": "напиши стих", "topic": "море", "scheme": "AABB"}] * 4),
                              reward_funcs=check_reward,
                              peft_config=LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM",
                                                     target_modules=["c_attn"]))
        trainer.train()
        last = next(row for row in trainer.state.log_history if "reward" in row)
        for metric in ["reward", "completions/mean_length", "entropy"]:
            assert metric in last, last
        trainer.save_model(tmp + "/adapter")
        print("OK: шаг GRPO с LoRA, KL, reward, length, entropy и сохранением адаптера")


if __name__ == "__main__":
    main()
