"""Постоянные образцы формы; они одинаковы для baseline и GRPO."""
EXAMPLES = [
    ("вечер у моря", "AABB", [
        "Вдали шумит ночной прибой,", "И ветер спорит с тишиной.",
        "Горит над крышей звёздный свет", "И шлёт ушедшим свой привет.",
    ]),
    ("тихая зимняя ночь", "ABAB", [
        "Лежит на крышах белый снег,", "Вдали огни ещё горят.",
        "И тихо дремлет человек,", "И звёзды с крышами молчат.",
    ]),
]


def add_examples(messages):
    prefix = [messages[0]]
    for topic, scheme, lines in EXAMPLES:
        prefix.extend([
            {"role": "user", "content": f"Покажи пример: {topic}. Четыре строки, четырёхстопный ямб, рифмовка {scheme}."},
            {"role": "assistant", "content": "\n".join(lines)},
        ])
    return prefix + messages[1:]
