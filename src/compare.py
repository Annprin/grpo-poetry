"""Сравнение на совпадающих запросах; CI считаем по темам, а не по токенам."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

from .common import read_json, read_jsonl, write_json
from .prosody import words


def distinct_n(texts, n):
    ngrams = []
    for text in texts:
        tokens = words(text)
        ngrams.extend(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return len(set(ngrams)) / max(len(ngrams), 1)


def paired_comparison(before, after, bootstrap=2000):
    import numpy as np
    keys_before = [(r["id"], r["sample"], r["seed"]) for r in before]
    keys_after = [(r["id"], r["sample"], r["seed"]) for r in after]
    if keys_before != keys_after or len(set(keys_before)) != len(keys_before) or not before:
        raise ValueError("Нужны одинаковые непустые наборы запросов, samples и seed без дублей")
    for a, b in zip(before, after):
        if any(a[k] != b[k] for k in ["prompt", "topic", "mood", "scheme"]):
            raise ValueError("Отличаются входные запросы")
    result = {}
    rng = np.random.default_rng(42)
    metrics = list(before[0]["metrics"]) + ["length_tokens", "truncated"]
    for metric in metrics:
        def value(row):
            return row[metric] if metric in {"length_tokens", "truncated"} else row["metrics"][metric]
        a = np.array([value(r) for r in before], dtype=float)
        b = np.array([value(r) for r in after], dtype=float)
        grouped = defaultdict(list)
        for row, delta in zip(before, b - a):
            grouped[row["topic"]].append(delta)
        per_topic = np.array([np.mean(values) for values in grouped.values()])
        boot = rng.choice(per_topic, size=(bootstrap, len(per_topic)), replace=True).mean(axis=1)
        result[metric] = {"before": float(a.mean()), "after": float(b.mean()),
                          "delta": float((b - a).mean()),
                          "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}
    for n in [1, 2]:
        a, b = [distinct_n([r["text"] for r in rows], n) for rows in [before, after]]
        result[f"distinct_{n}"] = {"before": a, "after": b, "delta": b - a}
    for label, rows in [("before", before), ("after", after)]:
        normalized = [re.sub(r"\s+", " ", r["text"].strip().lower()) for r in rows]
        result.setdefault("unique_poems", {})[label] = len(set(normalized)) / len(normalized)
    result["unique_poems"]["delta"] = result["unique_poems"]["after"] - result["unique_poems"]["before"]
    return result


def plot_logs(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logs = read_jsonl(path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title in zip(axes, ["reward", "completions/mean_length", "entropy"],
                                  ["Reward", "Completion length, tokens", "Token entropy, nats"]):
        points = [(row["step"], row[metric]) for row in logs if metric in row]
        if not points:
            raise ValueError(f"В логах нет обязательной метрики {metric}")
        x, y = zip(*points)
        ax.plot(x, y, alpha=0.4)
        if len(y) >= 5:
            import pandas as pd
            ax.plot(x, pd.Series(y).rolling(5, min_periods=1).mean())
        ax.set(title=title, xlabel="Optimizer step")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", default="outputs/grpo/before")
    parser.add_argument("--after", default="outputs/grpo/after")
    parser.add_argument("--logs", default="outputs/grpo/training_log.jsonl")
    parser.add_argument("--output", default="outputs/grpo/comparison")
    args = parser.parse_args()
    before_path, after_path, output = map(Path, [args.before, args.after, args.output])
    before_meta, after_meta = [read_json(p / "metadata.json") for p in [before_path, after_path]]
    for key in ["model", "base_revision", "data_sha256", "config", "versions"]:
        if before_meta[key] != after_meta[key]:
            raise ValueError(f"Для честного сравнения должен совпадать {key}")
    before, after = [read_jsonl(p / "generations.jsonl") for p in [before_path, after_path]]
    result = paired_comparison(before, after)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", result)
    lines = ["# Результаты эксперимента", "", "Средние по всем ответам. Δ = после − до.", "",
             "| Метрика | До | После | Δ | 95% CI для Δ |", "|---|---:|---:|---:|---|"]
    for metric, row in result.items():
        ci = row.get("ci95")
        interval = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "—"
        lines.append(f"| {metric} | {row['before']:.3f} | {row['after']:.3f} | {row['delta']:+.3f} | {interval} |")
    lines += ["", "Интервалы: парный bootstrap по 12 темам, 2000 повторов. "
              "Выборка небольшая, а близкие темы внутри групп могут зависеть друг от друга.",
              "", "## Первые три запроса (без отбора по качеству)", ""]
    shown_topics = set()
    for a, b in zip(before, after):
        if a["sample"] != 0 or a["topic"] in shown_topics:
            continue
        shown_topics.add(a["topic"])
        lines += [f"### {a['topic']}, {a['scheme']}", "", "До:", "", "```text", a["text"], "```",
                  "", "После:", "", "```text", b["text"], "```", ""]
        if len(shown_topics) == 3:
            break
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_logs(args.logs, output / "training.png")
    print("\n".join(lines[:22]))


if __name__ == "__main__":
    main()
