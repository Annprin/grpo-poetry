"""Добавить в описание и ноутбук только фактически полученные результаты."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, read_json, read_jsonl, write_json


def main():
    import nbformat
    root = Path(load_config()["output_dir"])
    metrics = read_json(root / "comparison/metrics.json")
    best = read_json(root / "best_score.json")
    steps = max(row["step"] for row in read_jsonl(root / "training_log.jsonl"))
    summary = (
        f"Выполнено {steps} шагов GRPO; выбран адаптер с шага {best['step']} "
        f"по validation reward {best['reward']:.3f}. "
        f"На отложенном test прирост reward: {metrics['reward']['delta']:+.3f}, "
        f"ритма: {metrics['meter']['delta']:+.3f}, "
        f"рифмы: {metrics['rhyme']['delta']:+.3f}, "
        f"distinct-2: {metrics['distinct_2']['delta']:+.3f}. "
        "Это автоматические оценки; ручная оценка художественного качества ещё не выполнена."
    )
    validation_path = Path("artifacts/validation.json")
    validation = read_json(validation_path) if validation_path.exists() else {}
    validation["main_training"] = {
        "executed": True, "completed": True, "steps": steps,
        "best_step": best["step"], "environment": read_json(root / "environment.json"),
        "results": str(root / "comparison/metrics.json"),
    }
    write_json(validation_path, validation)
    readme = Path("README.md")
    content = readme.read_text(encoding="utf-8")
    start = content.index("**Статус:**")
    end = content.index("\n\n##", start)
    readme.write_text(content[:start] + "**Статус:** эксперимент завершён. " + summary + content[end:], encoding="utf-8")
    report = Path("REPORT.md")
    content = report.read_text(encoding="utf-8")
    content = content.replace(
        "**Это описание реализации и плана эксперимента. Основной RL-запуск ещё\n"
        "не выполнен, поэтому численных выводов о приросте здесь пока нет.**",
        "**Эксперимент выполнен. Фактические результаты приведены ниже.**",
    )
    start = content.index("## Результаты")
    end = content.index("## Ссылки", start)
    result_table = (root / "comparison/results.md").read_text(encoding="utf-8").split("\n", 1)[1]
    report.write_text(content[:start] + "## Результаты\n\n" + summary + "\n" + result_table + "\n" + content[end:], encoding="utf-8")
    path = Path("notebooks/GRPO_poetry.ipynb")
    nb = nbformat.read(path, as_version=4)
    nb.cells[0].source = nb.cells[0].source.replace(
        "В исходном проекте **нет обученных весов и результатов RL**: они появятся\n"
        "после запуска на GPU.", "Основное обучение выполнено; результаты и обученный адаптер находятся в `outputs/grpo/`."
    )
    last = nb.cells[-1].source
    marker = "**Вывод по реальному запуску:**"
    if marker in last:
        nb.cells[-1].source = last.split(marker)[0] + marker + " " + summary
    nbformat.write(nb, path)
    print(summary)


if __name__ == "__main__":
    main()
