import json
from pathlib import Path
import random
import unittest

from poetry_v2.prosody import line_meter, poem_meter, rhymes, joint_reward
from poetry_v2.corpus import convert_accent, normalized


class ProsodyV2Tests(unittest.TestCase):
    def test_strict_rhyme_rejects_bad_vowels_and_open_rhyme(self):
        from poetry_v2.strict_rhyme import strict_word_rhyme
        from src.prosody import analyze_line
        def score(a, b):
            return strict_word_rhyme(analyze_line(a), analyze_line(b))
        self.assertEqual(score("н+очью", "т+очат"), 0)
        self.assertLess(score("мен+я", "камыш+а"), 0.2)
        self.assertGreater(score("мен+я", "кон+я"), 0.7)
        self.assertGreater(score("лун+а", "стен+а"), 0.7)
        self.assertEqual(score("приб+ой", "тишин+ой"), 1)
        self.assertEqual(score("св+ет", "прив+ет"), 1)
    def test_character_tokenizer_preserves_poem_and_eos(self):
        from tempfile import TemporaryDirectory
        from poetry_v2.character_tokenizer import CharacterTokenizer
        config = json.loads(Path("data/v2/raw/char13_tokenizer_config.json").read_text())
        tokenizer = CharacterTokenizer([chr(i) for i in config["char_ords"]], model_max_length=config["model_max_length"])
        model_config = json.loads(Path("data/v2/raw/char13_config.json").read_text())
        self.assertEqual(tokenizer.vocab_size, model_config["vocab_size"])
        text = "<s>Тема: ночь\n\x08Вдали́ шумит прибой.\n</s>"
        ids = tokenizer.encode(text, add_special_tokens=False)
        self.assertEqual(ids[0], tokenizer.bos_token_id)
        self.assertEqual(ids[-1], tokenizer.eos_token_id)
        self.assertNotIn(tokenizer.unk_token_id, ids)
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), text)
        with TemporaryDirectory() as path:
            tokenizer.save_pretrained(path)
            restored = CharacterTokenizer.from_pretrained(path)
            self.assertEqual(restored.encode(text), ids)

    def test_character_data_has_no_heldout_topics_or_poems_in_train(self):
        from src.common import read_jsonl
        splits = {s: read_jsonl(f"data/char/{s}.jsonl") for s in ["train", "validation", "final_test"]}
        names = {s: {r["topic"].lower().strip() for r in rows} for s, rows in splits.items()}
        self.assertFalse(names["train"] & (names["validation"] | names["final_test"]))
        a = read_jsonl("data/char/sft_train.jsonl")
        b = read_jsonl("data/char/sft_validation.jsonl")
        self.assertFalse({r["poem_id"] for r in a} & {r["poem_id"] for r in b})
        self.assertFalse({r["topic"].lower().strip() for r in a} & (names["validation"] | names["final_test"]))

    def test_correct_iamb(self):
        self.assertAlmostEqual(line_meter("Вдал+и шум+ит ночн+ой приб+ой"), 1.0)
        self.assertAlmostEqual(line_meter("Мор+оз и с+олнце д+ень чуд+есный"), 1.0)

    def test_missing_line_breaks_meter(self):
        good = "Вдал+и шум+ит ночн+ой приб+ой"
        self.assertEqual(poem_meter([good] * 3), 0)
        self.assertGreater(poem_meter([good] * 4), 0.99)

    def test_both_rhyme_pairs_required(self):
        a = ["приб+ой", "св+ет", "тишин+ой", "прив+ет"]
        r, pairs = rhymes(a, "ABAB")
        self.assertEqual(pairs, [1.0, 1.0])
        a[-1] = "волн+а"
        r2, _ = rhymes(a, "ABAB")
        self.assertLess(r2, r * 0.3)

    def test_no_reward_for_format_alone(self):
        good = {"meter": 0.9, "rhyme": 0.9, "format": 1, "diversity": 1,
                "language": 1, "meaning": 1, "topic": 0.6, "novelty": 1}
        no_rhyme = {**good, "rhyme": 0}
        self.assertGreater(joint_reward(good), 2 * joint_reward(no_rhyme))
        self.assertEqual(joint_reward({**good, "format": 0}), 0)
        self.assertLess(joint_reward({**good, "meaning": 0}), joint_reward(good) * 0.3)
        self.assertLess(joint_reward({**good, "novelty": 0}), joint_reward(good) * 0.4)

    def test_accent_conversion(self):
        self.assertEqual(convert_accent("Вдали́\\nсвет"), "Вдал+и\nсвет")
        self.assertEqual(normalized("Све́т, ёлка!"), "свет елка")

    def test_calibration_gold_better_than_shuffle(self):
        from src.common import read_jsonl
        rows = read_jsonl("data/v2/calibration.jsonl")
        rng = random.Random(211)
        wins = 0
        for row in rows:
            shuffled = []
            for line in row["accented"]:
                tokens = line.split()
                rng.shuffle(tokens)
                shuffled.append(" ".join(tokens))
            wins += poem_meter(row["accented"]) > poem_meter(shuffled)
        self.assertGreater(wins / len(rows), 0.9)

    def test_sft_corpus_no_calibration_lines(self):
        from src.common import read_jsonl
        calibration = read_jsonl("data/v2/calibration.jsonl")
        candidates = read_jsonl("data/v2/sft_candidates.jsonl")
        reserved = {normalized(line) for r in calibration for line in r["accented"]}
        self.assertFalse(any(normalized(line) in reserved for row in candidates for line in row["accented"]))
        train = {r["poem_id"] for r in candidates if r["split"] == "train"}
        val = {r["poem_id"] for r in candidates if r["split"] == "validation"}
        self.assertFalse(train & val)


if __name__ == "__main__":
    unittest.main()
