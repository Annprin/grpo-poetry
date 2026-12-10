"""Таблицы, графики и отчёт строятся из сохранённых результатов."""
import argparse
from pathlib import Path
from statistics import mean

from src.common import read_json, read_jsonl, write_json
from src.compare import paired_comparison, plot_logs

STAGES = ["base", "sft", "grpo"]
NAMES = {"base": "Исходная модель", "sft": "После SFT", "grpo": "После SFT + GRPO"}
METRICS = ["reward", "meter", "rhyme", "joint_form_success", "both_rhyme_pairs", "syllable_accuracy",
           "all_lines_correct_syllables", "judge_coherence", "judge_topic", "topic",
           "strict_format", "novelty", "diversity", "language"]


def make_comparison(config):
    root = Path(config["output_dir"])
    rows = {s: read_jsonl(root / f"{s}_test/generations.jsonl") for s in STAGES}
    for stage_rows in rows.values():
        for row in stage_rows:
            m = row["metrics"]
            m["joint_form_success"] = float(m["strict_format"] == 1 and m["all_lines_correct_syllables"] == 1
                                              and m["both_rhyme_pairs"] == 1 and m["meter"] >= 0.7)
    meta = [read_json(root / f"{s}_test/metadata.json") for s in STAGES]
    for key in ["config", "base_revision", "data_sha256", "versions"]:
        if any(m[key] != meta[0][key] for m in meta[1:]):
            raise ValueError(f"Сравниваются разные условия: {key}")
    results = {"base_to_sft": paired_comparison(rows["base"], rows["sft"]),
               "sft_to_grpo": paired_comparison(rows["sft"], rows["grpo"]),
               "base_to_grpo": paired_comparison(rows["base"], rows["grpo"])}
    output = root / "comparison"
    output.mkdir(exist_ok=True)
    write_json(output / "metrics.json", results)
    # При on-policy GRPO средняя loss может округляться до нуля, хотя
    # её градиент ненулевой. Проверяю также сохранённые RL-матрицы B.
    from safetensors import safe_open
    with safe_open(root / "grpo/best/adapter_model.safetensors", framework="pt", device="cpu") as weights:
        tensors = [weights.get_tensor(k).float() for k in weights.keys() if "lora_B" in k]
        write_json(output / "optimization_check.json", {
            "initial_lora_B": "zero by PEFT init_lora_weights=True",
            "trained_B_max_abs": max(t.abs().max().item() for t in tensors),
            "trained_B_nonzero_values": sum(t.count_nonzero().item() for t in tensors),
        })
    plot_logs(root / "grpo/training_log.jsonl", output / "training.png")
    # Видно, был ли рост reward связан с ростом ритма и рифмы на validation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = read_jsonl(root / "grpo/validation_log.jsonl")
    initial = read_json(root / "initial_validation/summary.json")
    history = [{"step": 0, **initial}] + history
    fig, ax = plt.subplots(figsize=(8, 4))
    for key in ["reward", "meter", "rhyme", "judge_coherence"]:
        ax.plot([r["step"] for r in history], [r[key] for r in history], marker="o", label=key)
    ax.set(xlabel="GRPO step", ylabel="Validation mean", ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "validation.png", dpi=160)
    plt.close(fig)
    return rows, results


def write_report(config, rows, results):
    root = Path(config["output_dir"])
    best = read_json(root / "grpo/best_score.json")
    actual_steps = read_json(root / "grpo/trainer_state.json")["global_step"]
    sft = read_json(root / "sft/summary.json")
    calibration = read_json(root / "reward_calibration.json")
    controls = read_json("artifacts/reward_controls.json")
    control_table = ["| Ручной контроль | M | R | LLM смысл | F | Reward |", "|---|---:|---:|---:|---:|---:|"]
    for row in controls["cases"]:
        m = row["metrics"]
        control_table.append(f"| {row['name']} | {m['meter']:.3f} | {m['rhyme']:.3f} | {m['judge_coherence']:.3f} | {m['format']:.3f} | {m['reward']:.3f} |")
    paired = read_json(root / "comparison/paired_meaning.json")
    manifest = read_json(Path(config["data_dir"]) / "manifest.json")
    selection_lines = []
    selection_path = root / "candidate_selection.json"
    if selection_path.exists():
        selection = read_json(selection_path)
        selection_lines = ["\nФиксация финального запуска по validation:\n",
                           "| Вариант | LR | Лучший шаг | Validation reward |", "|---|---|---:|---:|"]
        for candidate in selection["candidates"]:
            selection_lines.append(f"| {candidate['config']} | {candidate['learning_rate']} | {candidate['best']['step']} | {candidate['best']['reward']:.4f} |")
        selection_lines += ["", "После этого зафиксировал победившие веса и открыл общий test один раз.", ""]
        if selection.get("legacy_candidates"):
            selection_lines += ["До этого проверил три прототипа с более мягкой рифмой. Их результаты",
                                "сохранены отдельно в artifacts/grpo_candidates/lenient_prototypes.",
                                "Обнаружил ложные рифмы на validation, исправил правило и заново",
                                "обучил финальный вариант. Значения старого и нового reward напрямую не сравниваю.", ""]
    means = {s: {k: mean(r["metrics"][k] for r in rows[s]) for k in METRICS} for s in STAGES}
    table = ["| Метрика | База | SFT | SFT + GRPO | Прирост от GRPO [95% CI] |",
             "|---|---:|---:|---:|---|"]
    for key in METRICS:
        change = results["sft_to_grpo"][key]
        ci = change["ci95"]
        table.append(f"| {key} | {means['base'][key]:.3f} | {means['sft'][key]:.3f} | "
                     f"{means['grpo'][key]:.3f} | {change['delta']:+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}] |")
    for key in ["length_tokens", "truncated", "distinct_1", "distinct_2", "unique_poems"]:
        a = results["base_to_sft"][key]
        b = results["sft_to_grpo"][key]
        table.append(f"| {key} | {a['before']:.3f} | {b['before']:.3f} | {b['after']:.3f} | {b['delta']:+.3f} |")
    examples = []
    # Первые шесть тем, первый seed: порядок задан до просмотра ответов.
    for stage_rows in zip(*(rows[s] for s in STAGES)):
        if stage_rows[0]["sample"] != 0:
            continue
        examples += [f"### {stage_rows[0]['topic']}", ""]
        for s, row in zip(STAGES, stage_rows):
            examples += [NAMES[s] + ":", "", "```text", row["text"], "```", ""]
        if sum(line.startswith("### ") for line in examples) == 6:
            break
    reward_change = results["sft_to_grpo"]["reward"]
    meter_change = results["sft_to_grpo"]["meter"]
    rhyme_change = results["sft_to_grpo"]["rhyme"]
    interpretation = []
    for key, label in [("reward", "Общая награда"), ("meter", "Ритм"), ("rhyme", "Рифма"),
                       ("judge_coherence", "Смысл по LLM-оценщику"), ("judge_topic", "Тема по LLM-оценщику")]:
        ci = results["sft_to_grpo"][key]["ci95"]
        finding = ("интервал прироста выше нуля" if ci[0] > 0 else
                   "интервал прироста ниже нуля" if ci[1] < 0 else
                   "интервал включает ноль, устойчивый прирост на этой выборке не подтвердился")
        interpretation.append(f"- {label}: {finding}.")
    report = f"""# ДЗ 2. Стихотворения с помощью GRPO

Я выбрал третий уровень. На вход подаю тему, на выходе получаю русское
четверостишие. Для основного опыта фиксирую четырёхстопный ямб и рифмовку ABAB.
Уровень 3 не требует нескольких схем, поэтому проверяю одну форму подробно.

## Модель и обучение

База — [{config['model_name']}](https://huggingface.co/{config['model_name']}),
около 1.37B параметров, revision `{config['model_revision']}`. Модель использует
символы и знаки ударения. При выдаче убираю только знаки ударения и служебный
символ: слова, порядок строк и окончания не исправляю. Генерирую один ответ;
отбора лучшего из нескольких попыток в оценке и демо нет.

Это уже база с поэтическими текстами в предобучении, а не модель, впервые
увидевшая стихи в моём опыте. [Описание семейства CharLlama](https://huggingface.co/ai-forever/charllama-2.6B)
указывает на тексты с ударениями, включая поэзию. Поэтому отдельно измеряю
прирост от своего SFT и от GRPO. Лицензия базы — MIT.

Сначала делаю LoRA-SFT: {config['sft_epochs']} эпохи, rank {config['sft_lora_r']},
LR {config['sft_lr']}, batch 4 × accumulation 4. Это подготовка условной генерации,
а не замена RL. Лучший SFT: `{sft['best_checkpoint']}`, eval loss {sft['best_eval_loss']:.4f}.
Затем сливаю SFT в базу в памяти и добавляю отдельную LoRA для GRPO.
GRPO из TRL: группа {config['num_generations']}, rank {config['lora_r']}, LR
{config['learning_rate']}, KL beta {config['beta']}, нормировка награды внутри группы.
Reference — замороженная политика после SFT. На validation выбран шаг **{best['step']}**.
Фактически выполнено {actual_steps} шагов при лимите {config['max_steps']}.
После {config.get('patience', 3)} проверок подряд без улучшения обучение останавливается.
Логи содержат реальные reward, длину и энтропию предсказаний; графики находятся
в `{root}/comparison/`.
Средняя loss при on-policy GRPO с центрированными advantages иногда
округляется до нуля. Это не означает нулевой градиент: grad_norm записан
в логах, ненулевые RL-матрицы B проверены в `comparison/optimization_check.json`.

{chr(10).join(selection_lines)}

## Данные и разделение

Стихи взяты из [ArsPoetica](https://huggingface.co/datasets/inkoziev/ArsPoetica).
Отбор: четыре строки, 8/9 слогов, достаточно хороший ямб и две пары рифм по
моим правилам. SFT train: {sft['train_rows']}, validation: {sft['validation_rows']}.
Разделяю по целым произведениям, затем удаляю дубли строф. Qwen 3B формулировала
короткие темы уже существующих строф; сами целевые стихи не генерировала.
В GRPO нужны только темы: {manifest['splits']['train']['rows']} запросов.
В опытах сравнивались 1748 тем, сформулированных по корпусу, и 48 более
конкретных тем из train первого опыта. Полные конфигурации кандидатов
и их validation-логи сохранены в `artifacts/grpo_candidates/`.
Названия отложенных тем исключены из SFT и RL train; смысловая близость тем
всё же возможна. Предобучение базы я не контролировал, его пересечение
с классикой и темами неизвестно.

Validation: 8 других тем × 3 генерации. Итоговый test: 24 темы × 3 генерации,
то есть 72 ответа для каждой из трёх политик. Все три получают одинаковые
запросы, seed и параметры sampling. До итогового test фиксирую хэши конфигурации,
адаптеров и test в `final_model_frozen.json`. Набор не участвовал в выборе
checkpoint. Изначальный слабый опыт Qwen 1.5B и неудачные validation-пробы
других Qwen сохранены отдельно; их просмотренный test не используется здесь.

80 строф [RIFMA](https://github.com/Koziev/Rifma) отложены только для проверки
reward. Их строки исключены из SFT. При перемешивании слов число слогов
сохраняется, а ритм и смысл портятся. Reward предпочёл исходник в
{calibration['reward_pairwise_accuracy']:.1%} пар. Это простой контроль, а не
доказательство полной надёжности награды.

Проверил также ручные контрольные тексты, которые не являются генерациями
обученной модели. В паре «осмысленный / странные сочетания» сохранены
одинаковые ямб и рифма. Полные тексты и все компоненты —
`artifacts/reward_controls.json`.

{chr(10).join(control_table)}

У пустого ответа LLM ошибочно дал высокую оценку смысла. Итоговый reward
равен нулю благодаря F. Этот контроль показывает, зачем нужны независимые
проверки структуры и почему одному LLM-баллу я не доверяю.

## Моя функция награды

Реализация: `poetry_v2/reward.py`, `poetry_v2/prosody.py` и базовые функции
`src/prosody.py`. Все компоненты приведены к [0, 1].

`P = 0.50 sqrt(M R) + 0.25 M + 0.15 R + 0.10 T`

`reward = F (0.2+0.8D) (0.2+0.8L) (0.2+0.8C) (0.3+0.7N) P`

- M: расстановка ударений независимым RUAccent, число слогов и совпадение
  с ямбом. Сгенерированным моделью ударениям не доверяю. Внутри строки
  допускаю пропуски ударений на сильных долях и гибкие односложные слова.
  Штрафую ударения на слабых долях, неверную длину и плохое покрытие.
  По четырём строкам беру 0.75 геометрического среднего + 0.25 минимума.
- R: созвучие от последней ударной гласной для 1–3 и 2–4 строк. Упрощённо
  нормализую йотированные гласные и оглушаю конечные звонкие; полноценной
  фонетической транскрипции здесь нет. Мягкость учитывается у опорного согласного
  открытой рифмы. Совпадение одной леммы
  и одинаковые окончания-слова не награждаю. Две пары соединяю как
  0.35 среднего + 0.65 геометрического среднего.
  В финальной версии также сравниваю последовательности гласных после
  ударения с упрощённой редукцией. Поэтому «ночью / точат» не засчитывается.
  Для высокой оценки открытого окончания одной ударной гласной требую совпадения опорного
  согласного и его мягкости: «меня / коня» допустимо, «меня / камыша»
  получает только 0.1. Это исправление сделано до открытия test.
  Бедные рифмы этим правилом сознательно оцениваются ниже богатых;
  это предпочтение функции награды, а не утверждение, что всякая бедная
  рифма недопустима. Об опорном звуке и богатой рифме:
  [Большая российская энциклопедия](https://old.bigenc.ru/literature/text/2691019).
- T: cosine similarity темы и текста через multilingual MiniLM.
- C: sqrt(смысл × соответствие теме) от замороженного Qwen2.5-7B-Instruct
  в 4 битах на второй GPU. Получаю ожидание оценки 0–4 по вероятностям цифр,
  нормирую в [0,1]. Рубрики, revision, вероятности и кэш доступны в логах
  оценщика. Он не обучается вместе с поэтом.
- D: отсутствие повторов строк, лемм и биграмм; L: доля слов из pymorphy3.
- N: доля новых четырёхсловных n-грамм относительно SFT train до ограничения
  схемой ABAB (более широкий индекс для проверки заимствований).
- F: четыре строки русского текста без пояснений и мусорной разметки.

Слагаемое sqrt(M R) требует одновременно ритма и рифмы. Мультипликативные
штрафы мешают набрать высокую награду только на форме. Лучший checkpoint
выбирается по validation reward с нижними порогами на M и R; политика
отбора записана в `grpo/selection_policy.json`.
Перед открытием test также требую, чтобы средние оценки смысла и темы
на validation были не ниже SFT. Этот выбор и все рассмотренные checkpoints
записаны в `grpo/balanced_selection.json`.

## Результаты

""" + "\n".join(table) + f"""

joint_form_success — одновременно четыре корректные строки, 8/9 слогов
в каждой, обе пары рифм >= 0.65 и meter >= 0.7. Это проверка формы,
а не художественного качества.

95% интервалы: парный bootstrap по 24 темам, 2000 повторов. Несколько
ответов одной темы объединены до bootstrap. Это небольшая выборка.
Прирост от GRPO относительно SFT: reward {reward_change['delta']:+.3f},
meter {meter_change['delta']:+.3f}, rhyme {rhyme_change['delta']:+.3f}.
Полный путь база → SFT → GRPO показан, чтобы не приписывать RL пользу SFT.

{chr(10).join(interpretation)}

Дополнительно сравнил смысл пары SFT/GRPO на первом seed каждой из 24 тем
с помощью другой рубрики того же замороженного оценщика. Порядок A/B
проверен в обе стороны. Средняя разность вероятностей предпочтения GRPO
и SFT: {paired['mean_preference_for_grpo']:+.3f}; положительна на
{paired['positive_topics']}/{paired['topics']} темах. Решение устойчиво к
перестановке A/B на {paired['order_consistent_topics']}/{paired['topics']} темах.
Это дополнительная автоматическая проверка, не независимый человеческий тест.

![Обучение]({root}/comparison/training.png)

![Validation]({root}/comparison/validation.png)

## Ограничения

Автоматический ямб и рифма — приближение: омографы, вторичные ударения,
йотированные гласные и допустимые поэтические отступления учитываются
неполно. Словарь не проверяет грамматику. LLM-оценщик иногда одобряет
странные образы; он может ошибаться и быть чувствителен к формулировке
рубрики. Это не человеческая оценка. Метрики смысла частично входят
в reward, поэтому сами по себе не являются независимым доказательством.
Для оценки приятности чтения нужно читать полные ответы вслух.

Корпус может содержать современные произведения. ArsPoetica: в README
CC-BY-NC-4.0, в метаданных CC-BY-4.0; для этой учебной некоммерческой работы
сохраняю исходный README и атрибуцию Ilya Koziev. RIFMA — MIT.
Индивидуальные авторы и названия сохранены в данных. Веса базы отдельно
не перепаковываю: сдаю оба обученных LoRA-адаптера с точной версией базы.

## Первые шесть тем test без отбора примеров

""" + "\n".join(examples)
    Path("REPORT_IMPROVED.md").write_text(report, encoding="utf-8")
    (root / "comparison/results.md").write_text("# Итоговые метрики\n\n" + "\n".join(table) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/char13.json")
    args = parser.parse_args()
    config = read_json(args.config)
    from .paired_judge import run
    run(config)
    rows, results = make_comparison(config)
    write_report(config, rows, results)
    print("Отчёт собран из настоящих test-генераций")


if __name__ == "__main__":
    main()
