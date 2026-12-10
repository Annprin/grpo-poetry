import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def load(config, stage="base", adapter=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if config.get("quantized") and device != "cuda":
        raise RuntimeError("Для этой 4-битной модели нужен NVIDIA GPU")
    source = config["model_name"]
    if config.get("character_model"):
        from huggingface_hub import snapshot_download
        # У этой модели исходные веса в .bin. Загрузка snapshot-папки
        # не запускает фоновое скачивание автоматической конверсии HF.
        source = snapshot_download(source, revision=config["model_revision"],
                                   allow_patterns=["config.json", "tokenizer_config.json", "pytorch_model*.bin",
                                                   "pytorch_model.bin.index.json"])
        from .character_tokenizer import CharacterTokenizer
        tokenizer = CharacterTokenizer.from_pretrained(source)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"], padding_side="left")
    if not config.get("character_model"):
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"device_map": {"": 0}} if config.get("quantized") else {}
    if config.get("character_model"):
        kwargs.update(use_safetensors=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=config["model_revision"],
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="sdpa", **kwargs,
    )
    model.config._name_or_path = config["model_name"]
    model.config._commit_hash = config["model_revision"]
    model.name_or_path = config["model_name"]
    if not config.get("quantized"):
        model.to(device)
    if model.num_parameters() > 10_000_000_000:
        raise ValueError("Базовая модель больше 10B")
    if config.get("quantized"):
        from peft import prepare_model_for_kbit_training
        from trl.trainer.utils import peft_module_casting_to_bf16
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        peft_module_casting_to_bf16(model)
    if stage in {"sft", "grpo"} and config.get("warm_start", True):
        model = PeftModel.from_pretrained(model, config["sft_dir"]).merge_and_unload()
    if stage == "grpo":
        model = PeftModel.from_pretrained(model, adapter or str(Path(config["output_dir"]) / "grpo/best"), autocast_adapter_dtype=False)
        if config.get("quantized"):
            peft_module_casting_to_bf16(model)
    model.eval()
    return model, tokenizer
