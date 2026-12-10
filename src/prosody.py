"""Простые признаки ритма и рифмы. Здесь нет загрузки моделей."""

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

VOWELS = set("аеёиоуыэюя")
WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)
ACCENTED_WORD_RE = re.compile(r"[а-яё+]+", re.IGNORECASE)
# Эти односложные слова могут примыкать к соседнему слову без своего ударения.
WEAK_WORDS = set("и а но да не ни бы ли же ведь в во на за под по до от из у к ко с со о об при для без над что как".split())


def words(text):
    return WORD_RE.findall(text.lower())


def plain(text):
    # Модель не должна сама подсказывать проверяющей программе ударения.
    return text.replace("+", "").replace("\u0301", "")


def poem_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass
class LineInfo:
    stresses: list
    last_word: str
    last_accented: str
    coverage: float


def analyze_line(accented):
    result = []
    known = 0
    tokens = ACCENTED_WORD_RE.findall(accented.lower())
    for token in tokens:
        clean = token.replace("+", "")
        vowels = [i for i, char in enumerate(clean) if char in VOWELS]
        if not vowels:
            continue
        marked = set()
        offset = 0
        for i, char in enumerate(token):
            if char == "+":
                if i + 1 < len(token) and token[i + 1] in VOWELS:
                    marked.add(offset)
            else:
                if char == "ё":
                    marked.add(offset)
                offset += 1
        if len(vowels) == 1:
            pattern = [None if clean in WEAK_WORDS else 1]
            known += 1
        elif len(marked) == 1:
            pattern = [int(i in marked) for i in vowels]
            known += len(vowels)
        else:
            pattern = [None] * len(vowels)
        result.extend(pattern)
    return LineInfo(result, tokens[-1].replace("+", "") if tokens else "",
                    tokens[-1] if tokens else "", known / max(len(result), 1))


def meter_score(info):
    n = len(info.stresses)
    if not n:
        return 0.0
    # Пропуск ударения на сильной доле (пиррихий) мягче лишнего ударения.
    error = 0.0
    for i, stress in enumerate(info.stresses):
        if stress is None:
            continue
        expected = int(i < 8 and i % 2 == 1)
        if stress != expected:
            error += 0.35 if expected else 1.0
    alignment = max(0.0, 1 - error / max(n / 2, 1))
    length = math.exp(-min(abs(n - 8), abs(n - 9)) / 2)
    # В ямбе последнее опорное ударение должно приходиться на восьмой слог.
    ending = 1.0 if n >= 8 and info.stresses[7] == 1 else 0.5
    return alignment * length * ending * info.coverage


def rhyme_tail(accented):
    clean = accented.replace("+", "").lower()
    marked = []
    offset = 0
    for i, char in enumerate(accented.lower()):
        if char == "+":
            if i + 1 < len(accented) and accented[i + 1].lower() in VOWELS:
                marked.append(offset)
        else:
            if char == "ё":
                marked.append(offset)
            offset += 1
    if not marked:
        positions = [i for i, c in enumerate(clean) if c in VOWELS]
        if len(positions) != 1:
            return ""
        marked = positions
    start = max(marked)
    tail = clean[start:]
    # Приближение к звучанию: йотированные гласные и оглушение в конце.
    tail = tail.translate(str.maketrans({"я": "а", "ю": "у", "ё": "о", "е": "э", "ь": "", "ъ": ""}))
    if tail:
        tail = tail[:-1] + tail[-1].translate(str.maketrans("бвгджз", "пфктшс"))
    return tail


def rhyme_score(first, second, lemma=lambda word: word):
    if not first.last_word or not second.last_word:
        return 0.0
    # Одинаковые слова и формы одной леммы не считаю полноценной рифмой.
    if lemma(first.last_word) == lemma(second.last_word):
        return 0.0
    a, b = rhyme_tail(first.last_accented), rhyme_tail(second.last_accented)
    if not a or not b or a[0] != b[0]:
        return 0.0
    if sum(c in VOWELS or c == "э" for c in a) != sum(c in VOWELS or c == "э" for c in b):
        return 0.0
    score = SequenceMatcher(None, a, b).ratio()
    # Одно совпавшее «а» слишком легко получить случайно.
    return score * (0.45 if min(len(a), len(b)) == 1 else 1.0)


def repetition_score(lines, lemma=lambda word: word):
    tokens = [lemma(w) for line in lines for w in words(line) if w not in WEAK_WORDS]
    if len(tokens) < 4:
        return 0.0
    pairs = list(zip(tokens, tokens[1:]))
    token_diversity = len(set(tokens)) / len(tokens)
    pair_diversity = len(set(pairs)) / max(len(pairs), 1)
    line_diversity = len(set(" ".join(words(line)) for line in lines)) / max(len(lines), 1)
    return token_diversity * pair_diversity * line_diversity


def format_score(text):
    lines = poem_lines(text)
    if not lines:
        return 0.0
    count = math.exp(-abs(len(lines) - 4))
    line_length = sum(3 <= len(words(line)) <= 12 for line in lines) / len(lines)
    letters = [c for c in text if c.isalpha()]
    russian = sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in letters)
    language = russian / max(len(letters), 1)
    # Цифры, markdown и управляющая разметка не относятся к стихотворению.
    allowed = sum(c.isalpha() or c.isspace() or c in ',.!?:;—–-«»"()…' for c in text) / max(len(text), 1)
    return count * line_length * language * allowed
