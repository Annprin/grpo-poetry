"""Ритм оценивается по всем строкам, обе пары рифм тоже нужны."""
import math
from statistics import mean
from src.prosody import analyze_line, rhyme_score, words, VOWELS, WEAK_WORDS

FLEXIBLE_MONO = WEAK_WORDS | set("я ты он мы вы их мне мне мой твой наш ваш все всё тот та кто что как где там здесь так уж лишь пусть этот".split())


def line_meter(accented):
    info = analyze_line(accented)
    pattern, costs = [], []
    import re
    for token in re.findall(r"[а-яё+]+", accented.lower()):
        raw = token.replace("+", "")
        n = sum(c in VOWELS for c in raw)
        part = analyze_line(token).stresses
        for stress in part:
            pattern.append(stress)
            costs.append(0.0 if n == 1 and raw in FLEXIBLE_MONO else (0.25 if n == 1 else 1.0))
    n = len(pattern)
    if not n:
        return 0.0
    distance = min(abs(n - 8), abs(n - 9))
    error = 0.0
    for i, (stress, cost) in enumerate(zip(pattern, costs)):
        if stress is None or cost == 0:
            continue
        expected = int(i < 8 and i % 2 == 1)
        if stress != expected:
            error += 0.35 if expected else cost
    alignment = max(0.0, 1 - error / max(n / 2, 1))
    ending = 1.0 if n >= 8 and pattern[7] == 1 else 0.4
    return math.exp(-distance) * alignment ** 2 * ending * info.coverage


def poem_meter(accented_lines):
    scores = [line_meter(line) for line in accented_lines[:4]]
    scores += [0.0] * (4 - len(scores))
    # Одна сломанная строка теперь не теряется в среднем.
    geometric = math.prod(scores) ** 0.25
    return 0.75 * geometric + 0.25 * min(scores)


def rhymes(accented_lines, scheme, lemma=lambda word: word):
    infos = [analyze_line(line) for line in accented_lines[:4]]
    infos += [analyze_line("")] * (4 - len(infos))
    pairs = {"ABAB": [(0, 2), (1, 3)], "AABB": [(0, 1), (2, 3)], "ABBA": [(0, 3), (1, 2)]}[scheme]
    values = [rhyme_score(infos[i], infos[j], lemma) for i, j in pairs]
    # Открытая мужская рифма беднее, но может быть правильной.
    values = [0.7 if abs(v - 0.45) < 1e-8 else v for v in values]
    return 0.35 * mean(values) + 0.65 * math.sqrt(values[0] * values[1]), values


def joint_reward(metrics, weights=None):
    weights = weights or {"joint_poetry": 0.50, "meter": 0.25, "rhyme": 0.15, "topic": 0.10}
    m, r = metrics["meter"], metrics["rhyme"]
    poetry = weights["joint_poetry"] * math.sqrt(m * r) + weights["meter"] * m + weights["rhyme"] * r + weights["topic"] * metrics["topic"]
    return (metrics["format"] * (0.2 + 0.8 * metrics["diversity"])
            * (0.2 + 0.8 * metrics["language"]) * (0.2 + 0.8 * metrics["meaning"])
            * (0.3 + 0.7 * metrics.get("novelty", 1.0)) * poetry)
