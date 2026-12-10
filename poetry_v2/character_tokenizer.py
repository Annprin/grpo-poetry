"""Совместимый с CharLlama словарь символов на текущем Transformers.

Порядок символов читается из tokenizer_config.json исходной модели.
Схема id совпадает с Koziev/character-tokenizer (MIT); код обёртки написан здесь.
"""
import json
from pathlib import Path
from transformers import PreTrainedTokenizer
from huggingface_hub import hf_hub_download


class CharacterTokenizer(PreTrainedTokenizer):
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, characters, model_max_length=4096, **kwargs):
        self.characters = list(characters)
        special = ["<pad>", "<s>", "</s>", "<unk>", "<sep>", "<cls>", "<mask>"]
        self.vocab = {token: i for i, token in enumerate(special + self.characters)}
        self.inverse = {i: token for token, i in self.vocab.items()}
        super().__init__(pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                         sep_token="<sep>", cls_token="<cls>", mask_token="<mask>",
                         model_max_length=model_max_length, padding_side="left",
                         clean_up_tokenization_spaces=False, **kwargs)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def get_vocab(self):
        return dict(self.vocab)

    def _tokenize(self, text):
        return list(text)

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, 3)

    def _convert_id_to_token(self, index):
        return self.inverse.get(index, "<unk>")

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return token_ids_0 if token_ids_1 is None else token_ids_0 + token_ids_1

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        return [int(i in self.all_special_ids) for i in self.build_inputs_with_special_tokens(token_ids_0, token_ids_1)]

    def save_pretrained(self, save_directory, **kwargs):
        root = Path(save_directory)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "tokenizer_config.json"
        path.write_text(json.dumps({"name": "CharacterTokenizer", "char_ords": [ord(c) for c in self.characters],
                                    "model_max_length": self.model_max_length, "size": len(self.characters)}, ensure_ascii=False))
        return (str(path),)

    @classmethod
    def from_pretrained(cls, name, revision=None, **kwargs):
        local = Path(name) / "tokenizer_config.json"
        path = local if local.exists() else Path(hf_hub_download(str(name), "tokenizer_config.json", revision=revision))
        config = json.loads(path.read_text())
        return cls([chr(i) for i in config["char_ords"]], model_max_length=min(config["model_max_length"], 4096))
