"""Моя функция награды. Вспомогательные модели работают на CPU."""

from functools import lru_cache
from statistics import mean

from .prosody import (
    analyze_line, format_score, meter_score, plain, poem_lines,
    repetition_score, rhyme_score, words,
)


class PoetryReward:
    def __init__(self, config, accentizer=None, encoder=None, morph=None):
        self.weights = config["reward_weights"]
        if accentizer is None:
            from ruaccent import RUAccent
            accentizer = RUAccent()
            workdir = None
            if config.get("accent_revision"):
                from huggingface_hub import snapshot_download
                # Те же файлы, что загружает RUAccent 1.6.0; commit фиксируется до эксперимента.
                workdir = snapshot_download(
                    "ruaccent/accentuator", revision=config["accent_revision"],
                    allow_patterns=["dictionary/omographs.json.gz", "dictionary/yo_words.json.gz",
                                    "dictionary/yo_homographs.json.gz", "dictionary/accents_nn.json.gz",
                                    "nn/nn_accent/*", "nn/nn_yo_homograph_resolver/*",
                                    "nn/nn_stress_usage_predictor/*",
                                    f"nn/nn_omograph/{config['accent_model']}/*"],
                    ignore_patterns=["nn/nn_accent/big.onnx"],
                )
            accentizer.load(omograph_model_size=config["accent_model"],
                            use_dictionary=False, device="CPU", workdir=workdir)
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(config["semantic_model"], device="cpu",
                                          revision=config.get("semantic_revision"))
        if morph is None:
            import pymorphy3
            morph = pymorphy3.MorphAnalyzer()
        self.accentizer = accentizer
        self.encoder = encoder
        self.morph = morph

    @lru_cache(maxsize=30000)
    def lemma(self, word):
        return self.morph.parse(word)[0].normal_form

    @lru_cache(maxsize=30000)
    def is_known(self, word):
        return self.morph.word_is_known(word)

    @lru_cache(maxsize=16000)
    def accent(self, line):
        return self.accentizer.process_all(plain(line))

    def score_batch(self, texts, topics, schemes):
        import numpy as np

        if not (len(texts) == len(topics) == len(schemes)):
            raise ValueError("Не совпадают длины ответов, тем и схем")
        if any(scheme not in {"ABAB", "AABB"} for scheme in schemes):
            raise ValueError("Поддерживаются схемы ABAB и AABB")
        if not texts:
            return []
        lines_batch = [poem_lines(text)[:4] for text in texts]
        # Один пакет вместо отдельного вызова энкодера для каждой строки.
        phrases = set(topics)
        for lines in lines_batch:
            phrases.update(lines)
            phrases.add(" ".join(lines))
        phrases = sorted(phrases)
        embeddings = self.encoder.encode(phrases, normalize_embeddings=True,
                                         batch_size=32, show_progress_bar=False)
        vectors = dict(zip(phrases, embeddings))

        def sim(a, b):
            # Отрицательная близость не должна давать отрицательную компоненту.
            return float(np.clip(np.dot(vectors[a], vectors[b]), 0, 1))

        scores = []
        for text, topic, scheme, lines in zip(texts, topics, schemes, lines_batch):
            infos = [analyze_line(self.accent(line)) for line in lines]
            padded = infos + [analyze_line("")] * (4 - len(infos))
            pairs = [(0, 2), (1, 3)] if scheme == "ABAB" else [(0, 1), (2, 3)]
            rhyme = mean(rhyme_score(padded[i], padded[j], self.lemma) for i, j in pairs)
            topic_score = (0.5 * sim(topic, " ".join(lines))
                           + 0.5 * sum(sim(topic, line) for line in lines) / 4)
            adjacent = [sim(a, b) for a, b in zip(lines, lines[1:])]
            tokens = [w for line in lines for w in words(line)]
            language = sum(self.is_known(w) for w in tokens) / max(len(tokens), 1)
            components = {
                "topic": topic_score,
                "coherence": sum(adjacent) / 3,
                "meter": sum(meter_score(info) for info in infos) / 4,
                "rhyme": rhyme,
                "language": language,
                "diversity": repetition_score(lines, self.lemma),
            }
            gate = format_score(text)
            # Грамотные слова и отсутствие повторов нужны для всех компонент.
            repetition_gate = 0.3 + 0.7 * components["diversity"]
            language_gate = 0.3 + 0.7 * language
            total = gate * repetition_gate * language_gate * sum(
                self.weights[k] * v for k, v in components.items()
            )
            scores.append({
                **components, "format": gate, "reward": float(total),
                "stress_coverage": sum(info.coverage for info in infos) / 4,
                "syllable_accuracy": sum(len(info.stresses) in (8, 9) for info in infos) / 4,
                "strict_format": float(len(poem_lines(text)) == 4 and gate > 0.99),
            })
        return scores

    def trl_function(self):
        def poetry_reward(completions, topic, scheme, **kwargs):
            texts = [completion_text(c) for c in completions]
            return [row["reward"] for row in self.score_batch(texts, topic, scheme)]
        return poetry_reward


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    return "\n".join(message.get("content", "") for message in completion
                     if message.get("role", "assistant") == "assistant")
