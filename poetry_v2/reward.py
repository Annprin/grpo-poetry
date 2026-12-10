import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from src.common import read_jsonl
from src.reward import PoetryReward, completion_text
from src.prosody import (analyze_line, format_score, plain, poem_lines,
                         repetition_score, words)
from .prosody import poem_meter, rhymes, joint_reward


class Reward(PoetryReward):
    def __init__(self, config, use_judge=True, **kwargs):
        super().__init__(config, **kwargs)
        self.judge_url = config["judge_url"]
        self.use_judge = use_judge
        self.strict_rhymes = config.get("strict_rhymes", False)
        self.training_ngrams = set()
        path = Path("data/v2/sft_train.jsonl")
        if path.exists():
            for row in read_jsonl(path):
                tokens = words(row["text"])
                self.training_ngrams.update(tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3))
        if config.get("few_shot"):
            from .fewshot import EXAMPLES
            for _, _, lines in EXAMPLES:
                tokens = words(" ".join(lines))
                self.training_ngrams.update(tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3))

    def score_batch(self, texts, topics, schemes):
        if not len(texts) == len(topics) == len(schemes):
            raise ValueError("Не совпадают размеры пакетов")
        if not texts:
            return []
        # У CharLlama акценты — часть предобучения. Проверяю сами слова заново,
        # одинаково при обучении и оценке; не доверяю сгенерированным ударениям.
        texts = [plain(text).replace("\u0300", "").replace("\x08", "").strip() for text in texts]
        lines_batch = [poem_lines(plain(text))[:4] for text in texts]
        phrases = sorted(set(topics) | {" ".join(lines) for lines in lines_batch})
        embeddings = self.encoder.encode(phrases, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        vectors = dict(zip(phrases, embeddings))
        if self.use_judge:
            request = Request(self.judge_url, data=json.dumps({"items": [
                {"topic": topic, "text": text} for topic, text in zip(topics, texts)
            ]}).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                judged = json.load(response)
        else:
            # Только для анализа просодии; не выдаётся за полную reward-оценку.
            judged = [{"meaning": 1.0, "topic": 1.0} for _ in texts]
        scores = []
        for text, topic, scheme, lines, semantic in zip(texts, topics, schemes, lines_batch, judged):
            accented = [self.accent(line) for line in lines]
            meter = poem_meter(accented)
            rhyme, pair_scores = rhymes(accented, scheme, self.lemma)
            if self.strict_rhymes:
                from .strict_rhyme import rhymes as strict_rhymes
                rhyme, pair_scores = strict_rhymes(accented, scheme, self.lemma)
            tokens = [w for line in lines for w in words(line)]
            ngrams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
            novelty = 1 - sum(g in self.training_ngrams for g in ngrams) / max(len(ngrams), 1)
            infos = [analyze_line(line) for line in accented]
            result = {
                "meter": meter, "rhyme": rhyme, "rhyme_pair_1": pair_scores[0], "rhyme_pair_2": pair_scores[1],
                "topic": float(np.clip(np.dot(vectors[topic], vectors[" ".join(lines)]), 0, 1)),
                "meaning": math.sqrt(semantic["meaning"] * semantic["topic"]),
                "judge_coherence": semantic["meaning"], "judge_topic": semantic["topic"],
                "language": sum(self.is_known(w) for w in tokens) / max(len(tokens), 1),
                "diversity": repetition_score(lines, self.lemma), "novelty": novelty,
                "format": format_score(text),
                "syllable_accuracy": sum(len(info.stresses) in (8, 9) for info in infos) / 4,
                "all_lines_correct_syllables": float(len(poem_lines(text)) == 4 and len(infos) == 4 and all(len(info.stresses) in (8, 9) for info in infos)),
                "both_rhyme_pairs": float(min(pair_scores) >= 0.65),
                "strict_format": float(len(poem_lines(text)) == 4 and format_score(text) > 0.99),
                "stress_coverage": sum(info.coverage for info in infos) / 4,
            }
            result["reward"] = joint_reward(result, self.weights)
            scores.append(result)
        return scores

    def trl_function(self):
        def poetry_reward_v2(completions, topic, scheme, **kwargs):
            texts = [completion_text(c) for c in completions]
            return [r["reward"] for r in self.score_batch(texts, topic, scheme)]
        return poetry_reward_v2
