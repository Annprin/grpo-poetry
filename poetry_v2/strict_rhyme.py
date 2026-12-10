"""Более строгая рифма: гласные после ударения и опорный согласный."""
import math
from statistics import mean
from src.prosody import analyze_line, rhyme_score, rhyme_tail, VOWELS


def open_rhyme_onset(accented):
    clean = accented.replace("+", "").lower()
    if not clean:
        return ""
    vowel = clean[-1]
    previous = clean[-2] if len(clean) > 1 else ""
    if vowel in "яюеё" and (not previous or previous in VOWELS or previous in "ьъ"):
        return "й"
    if previous in VOWELS or not previous:
        return ""
    soft = vowel in "яюеёи" and previous not in "жшц"
    return previous + ("'" if soft else "")


def strict_word_rhyme(first, second, lemma=lambda word: word):
    if not first.last_word or not second.last_word or lemma(first.last_word) == lemma(second.last_word):
        return 0.0
    a, b = rhyme_tail(first.last_accented), rhyme_tail(second.last_accented)
    if not a or not b or a[0] != b[0]:
        return 0.0
    def vowels(tail):
        sequence = [c for c in tail if c in VOWELS]
        # Упрощённая редукция безударных, ударная гласная должна совпасть.
        mapping = str.maketrans({"о": "а", "э": "и"})
        return sequence[:1] + [c.translate(mapping) for c in sequence[1:]]
    if vowels(a) != vowels(b):
        return 0.0
    if len(a) == len(b) == 1:
        onset_a, onset_b = open_rhyme_onset(first.last_accented), open_rhyme_onset(second.last_accented)
        return 0.8 if onset_a and onset_a == onset_b else 0.1
    return rhyme_score(first, second, lemma)


def rhymes(accented_lines, scheme, lemma=lambda word: word):
    infos = [analyze_line(line) for line in accented_lines[:4]]
    infos += [analyze_line("")] * (4 - len(infos))
    pairs = {"ABAB": [(0, 2), (1, 3)], "AABB": [(0, 1), (2, 3)], "ABBA": [(0, 3), (1, 2)]}[scheme]
    values = [strict_word_rhyme(infos[i], infos[j], lemma) for i, j in pairs]
    return 0.35 * mean(values) + 0.65 * math.sqrt(values[0] * values[1]), values
