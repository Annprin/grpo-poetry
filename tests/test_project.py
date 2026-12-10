import copy
from pathlib import Path
import tempfile
import unittest

from src.common import file_hash, load_config, read_json, read_jsonl
from src.prosody import (analyze_line, format_score, meter_score, plain,
                         repetition_score, rhyme_score, rhyme_tail)
from src.reward import PoetryReward, completion_text
from scripts.make_data import build_data


class ProsodyTests(unittest.TestCase):
    def test_iamb(self):
        info = analyze_line("Вдал+и шум+ит ночн+ой приб+ой")
        self.assertEqual(info.stresses, [0, 1, 0, 1, 0, 1, 0, 1])
        self.assertAlmostEqual(meter_score(info), 1.0)

    def test_feminine_ending(self):
        info = analyze_line("Мор+оз и с+олнце д+ень чуд+есный")
        self.assertEqual(len(info.stresses), 9)
        self.assertGreater(meter_score(info), 0.95)

    def test_wrong_stress_is_worse(self):
        good = meter_score(analyze_line("Вдал+и шум+ит ночн+ой приб+ой"))
        bad = meter_score(analyze_line("Вд+али ш+умит н+очной пр+ибой"))
        self.assertGreater(good, bad)

    def test_unknown_stress_does_not_get_full_reward(self):
        info = analyze_line("вдали шумит ночной прибой")
        self.assertEqual(info.coverage, 0)
        self.assertEqual(meter_score(info), 0)

    def test_yo(self):
        self.assertEqual(analyze_line("берёза").stresses, [0, 1, 0])

    def test_rhyme_devoicing(self):
        self.assertEqual(rhyme_tail("св+ет"), rhyme_tail("сл+ед"))
        self.assertEqual(rhyme_score(analyze_line("св+ет"), analyze_line("сл+ед")), 1.0)

    def test_same_word_not_a_rhyme(self):
        self.assertEqual(rhyme_score(analyze_line("св+ет"), analyze_line("св+ет")), 0)

    def test_same_lemma_not_a_rhyme(self):
        self.assertEqual(rhyme_score(analyze_line("волн+а"), analyze_line("волн+ы"), lambda w: "волна"), 0)

    def test_single_vowel_rhyme_discount(self):
        self.assertLess(rhyme_score(analyze_line("вод+а"), analyze_line("мечт+а")), 0.5)

    def test_different_stressed_vowels(self):
        self.assertEqual(rhyme_score(analyze_line("св+ет"), analyze_line("к+от")), 0)

    def test_empty(self):
        self.assertEqual(meter_score(analyze_line("")), 0)
        self.assertEqual(format_score(""), 0)
        self.assertEqual(repetition_score([]), 0)

    def test_format_and_repetition(self):
        line = "Вдали шумит ночной прибой"
        four = "\n".join([line] * 4)
        self.assertEqual(format_score(four), 1)
        self.assertLess(format_score(four + "\nПятая строка не нужна"), 0.5)
        self.assertLess(repetition_score([line] * 4), 0.1)
        self.assertEqual(format_score("one two three\n" * 4), 0)

    def test_remove_user_stresses(self):
        self.assertEqual(plain("пр+ивет, доро\u0301га"), "привет, дорога")

    def test_completion_format(self):
        self.assertEqual(completion_text([{"role": "assistant", "content": "строка"}]), "строка")
        self.assertEqual(completion_text("строка"), "строка")


class DataTests(unittest.TestCase):
    def test_split_is_deterministic_and_grouped(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_data(tmp)
            rows = {split: read_jsonl(Path(tmp) / f"{split}.jsonl") for split in manifest["splits"]}
            self.assertEqual([len(rows[s]) for s in rows], [288, 32, 48])
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
                for key in ["topic", "group", "id"]:
                    self.assertFalse({r[key] for r in rows[a]} & {r[key] for r in rows[b]})
            build_data(tmp)
            for split, info in manifest["splits"].items():
                self.assertEqual(file_hash(Path(tmp) / f"{split}.jsonl"), info["sha256"])


class RewardTests(unittest.TestCase):
    """Заглушки нужны только для тестов, не для обучения и итоговых оценок."""
    def make_reward(self):
        import numpy as np
        import pymorphy3

        class FakeAccent:
            def process_all(self, text):
                accents = {"Вдали": "Вдал+и", "шумит": "шум+ит", "ночной": "ночн+ой", "прибой": "приб+ой",
                           "Горит": "Гор+ит", "над": "над", "крышей": "кр+ышей", "звёздный": "звёздный", "свет": "св+ет"}
                return " ".join(accents.get(w, w) for w in text.split())

        class FakeEncoder:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0] for _ in texts])

        return PoetryReward(load_config(), FakeAccent(), FakeEncoder(), pymorphy3.MorphAnalyzer())

    def test_bounded_and_empty(self):
        reward = self.make_reward()
        texts = ["", "Вдали шумит ночной прибой\nГорит над крышей звёздный свет\n" * 2, "абракадабра\n" * 4]
        scores = reward.score_batch(texts, ["море"] * 3, ["AABB"] * 3)
        self.assertEqual(scores[0]["reward"], 0)
        for row in scores:
            for score in row.values():
                self.assertTrue(0 <= score <= 1, row)

    def test_manual_accents_not_trusted(self):
        reward = self.make_reward()
        self.assertEqual(reward.accent("Вдал+и"), reward.accent("Вдали"))

    def test_batch_lengths_checked(self):
        with self.assertRaises(ValueError):
            self.make_reward().score_batch(["текст"], [], [])


class ComparisonTests(unittest.TestCase):
    def test_paired_statistics(self):
        from src.compare import paired_comparison
        a = [{"id": str(i), "sample": 0, "seed": i, "prompt": [], "topic": str(i),
              "mood": "", "scheme": "AABB", "text": "первый второй третий",
              "metrics": {"reward": 0.2}, "length_tokens": 10, "truncated": False} for i in range(3)]
        b = copy.deepcopy(a)
        for row in b:
            row["metrics"]["reward"] = 0.4
        stats = paired_comparison(a, b, bootstrap=100)
        self.assertAlmostEqual(stats["reward"]["delta"], 0.2)
        self.assertAlmostEqual(stats["reward"]["ci95"][0], 0.2)
        b[0]["seed"] = 123
        with self.assertRaises(ValueError):
            paired_comparison(a, b)


if __name__ == "__main__":
    unittest.main()
