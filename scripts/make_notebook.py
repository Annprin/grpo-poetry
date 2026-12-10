"""Сборка ноутбука, чтобы его было удобно обновлять вместе с кодом."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


cells = [
    md("""
    # ДЗ 2. Учу небольшую модель писать стихи через GRPO

    Я выбрал третий уровень: обычные стихотворения на заданную тему.
    Базовая модель — **Qwen2.5-1.5B-Instruct**, обучение — GRPO с LoRA.
    Ограничил задачу четверостишиями на русском языке: четырёхстопный ямб,
    схемы ABAB или AABB. Так проще проверить, стал ли лучше именно ритм.

    Здесь можно запустить эксперимент, посмотреть сравнение и задать свою тему.
    В исходном проекте **нет обученных весов и результатов RL**: они появятся
    после запуска на GPU. Ручная проверка reward не является результатом обучения.

    Перед запуском: установить зависимости из `requirements.txt` в окружение
    выбранного Jupyter kernel. Команды для сервера есть в `README.md`.
    """),
    code("""
    import os
    import sys
    import subprocess
    from pathlib import Path

    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / 'configs/train.json').exists()), None)
    if ROOT is None:
        raise RuntimeError('Открой ноутбук из распакованного проекта')
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))

    import torch
    import pandas as pd
    from IPython.display import display, Image, Markdown
    from src.common import load_config, read_json, read_jsonl

    torch.set_num_threads(2)
    config = load_config()
    run_root = Path(config['output_dir'])
    print('GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'CUDA недоступна')
    print('Модель:', config['model_name'])
    print('Адаптер обучен:', (run_root / 'best/adapter_model.safetensors').exists())
    """),
    md("""
    ## Данные

    Для GRPO нужны запросы, а не готовые правильные ответы. Я вручную составил
    68 тем и скомбинировал их с настроением и схемой рифмовки.
    В train получилось 288 запросов, в validation — 32, в test — 48.
    Тематические группы разделены **до** составления комбинаций.
    Например, музыка и туман есть только в test.

    На validation выбирается адаптер. Test используется для итогового сравнения:
    одинаковые запросы, 3 ответа на каждый запрос, одинаковые seed и параметры
    генерации. После просмотра test настройки больше не подбираю.
    """),
    code("""
    manifest = read_json('data/manifest.json')
    display(pd.DataFrame(manifest['splits']).T[['rows', 'topics', 'groups']])
    train = read_jsonl('data/train.jsonl')
    display(pd.DataFrame(train)[['topic', 'mood', 'scheme']].head(6))
    print(train[0]['prompt'][1]['content'])
    """),
    md(r"""
    ## Как устроена награда

    Все компоненты лежат в $[0,1]$:

    $$S = 0.22T + 0.10C + 0.30M + 0.20R + 0.08L + 0.10D.$$
    $$reward = F\,(0.3 + 0.7D)\,(0.3 + 0.7L)\,S.$$

    - $T$: близость стихотворения и отдельных строк к теме (multilingual MiniLM).
    - $C$: близость соседних строк. Это приближённая оценка связности.
    - $M$: число слогов, ударения на чётных позициях и опора на 8-й слог.
      Ударения расставляет RUAccent, их расположение оценивает мой код.
    - $R$: созвучие окончаний от последней ударной гласной по заданной схеме.
    - $L$: доля слов, известных pymorphy3. Это не полная проверка грамматики.
    - $D$: разнообразие лемм и биграмм, отсутствие одинаковых строк.
    - $F$: четыре строки, 3–12 слов в каждой, русский текст без разметки.

    У ритма самый большой вес. Штраф за пропуск ударения на сильной доле
    меньше штрафа за лишнее ударение: в реальном ямбе бывают пиррихии.
    Неизвестные ударения снижают покрытие, а не считаются автоматически верными.
    Один совпавший гласный даёт лишь часть награды за рифму.
    Одинаковые слова и формы одной леммы рифмой не считаю.

    Эти признаки можно обмануть. Поэтому отдельно нужны чтение примеров вслух
    и ручная оценка смысла; один рост reward ещё не доказывает улучшение стихов.
    Подробности и ограничения — в `REPORT.md`.
    """),
    code("""
    # Это ручные примеры для проверки reward, а не генерации обученной модели.
    check_path = Path('artifacts/reward_check.json')
    if check_path.exists():
        check = read_json(check_path)
        print(check['kind'])
        print('\\n'.join(check['accented']))
        display(pd.DataFrame(check['scores'], index=['ручное четверостишие', 'повтор слова', 'пустой ответ']))
    else:
        print('Для проверки настоящих моделей: python scripts/check_reward.py')
    """),
    md("""
    ## Обучение

    GRPO генерирует группу из 4 ответов и сравнивает их награды внутри группы.
    Относительная награда определяет, какие ответы модель должна делать вероятнее.
    Использую `loss_type='grpo'`, KL к исходной модели с коэффициентом 0.04,
    LoRA ранга 16 и learning rate 1e-5. Плановый запуск — 400 шагов оптимизатора.
    Каждые 100 шагов проверяю все 32 validation-запроса и сохраняю лучший адаптер.

    Чтобы запустить всё из ноутбука, изменить флаг ниже на `True`.
    Скрипт сначала фиксирует версии моделей, получает baseline, обучает модель
    и затем оценивает лучший адаптер. Непустую папку запуска он не перезаписывает.
    """),
    code("""
    RUN_EXPERIMENT = False
    if RUN_EXPERIMENT:
        subprocess.run([sys.executable, 'scripts/run_experiment.py'], check=True)
    else:
        print('Запуск на сервере: python scripts/run_experiment.py')
    """),
    md("""
    ## Логи и сравнение до / после

    На графиках показываются настоящие логи TRL: средняя награда, длина ответа
    в токенах и средняя энтропия распределения следующего токена (в натах).
    Снижение энтропии может говорить о потере разнообразия, поэтому ещё смотрю
    distinct-1/2 и долю уникальных стихотворений на test.
    """),
    code("""
    from src.compare import plot_logs
    log_path = run_root / 'training_log.jsonl'
    if log_path.exists():
        plot_path = run_root / 'training_notebook.png'
        plot_logs(log_path, plot_path)
        display(Image(filename=str(plot_path)))
    else:
        print('Логов RL пока нет. Сначала нужно выполнить обучение.')
    """),
    code("""
    metrics_path = run_root / 'comparison/metrics.json'
    if metrics_path.exists():
        metrics = pd.DataFrame(read_json(metrics_path)).T
        display(metrics[['before', 'after', 'delta', 'ci95']])
    else:
        print('Таблица появится после итоговой оценки.')
    """),
    md("""
    Интервалы для прироста считаются парным bootstrap по темам (2000 повторов).
    Не считаю все 144 ответа независимыми: для одной темы есть несколько
    комбинаций и несколько случайных генераций. Тем всего 12, так что интервал
    нужно воспринимать осторожно. Темы внутри тематических групп тоже связаны.

    Ниже вывожу первые три **разные темы**, первый seed и первую схему,
    без отбора красивых примеров. Полные генерации сохранены в JSONL.
    """),
    code("""
    before_path = run_root / 'before/generations.jsonl'
    after_path = run_root / 'after/generations.jsonl'
    if before_path.exists() and after_path.exists():
        before, after = read_jsonl(before_path), read_jsonl(after_path)
        seen = set()
        for a, b in zip(before, after):
            if a['sample'] != 0 or a['topic'] in seen:
                continue
            seen.add(a['topic'])
            print(f"Тема: {a['topic']} ({a['scheme']})")
            print('ДО:\\n' + a['text'])
            print('ПОСЛЕ:\\n' + b['text'])
            print('Reward:', round(a['metrics']['reward'], 3), '->', round(b['metrics']['reward'], 3))
            print()
            if len(seen) == 3:
                break
    else:
        print('Сравнительных генераций пока нет.')
    """),
    md("""
    ## Можно задать свою тему

    Я загружаю один базовый checkpoint с обученным адаптером. Чтобы получить
    ответ исходной модели, временно отключаю LoRA — это экономит видеопамять.
    Reward ниже нужен только для разбора ответа: выбор лучшего из нескольких
    попыток в демо не используется.
    """),
    code("""
    from src.generation import load_model, generate
    from src.reward import PoetryReward
    from src.prompts import make_prompt

    adapter_path = run_root / 'best'
    demo_model = None
    demo_reward = None
    if (adapter_path / 'adapter_model.safetensors').exists():
        inference_config = read_json(adapter_path / 'run_config.json')
        demo_model, demo_tokenizer = load_model(inference_config, adapter=adapter_path)
        demo_reward = PoetryReward(inference_config)
        print('Модель загружена, можно генерировать.')
    else:
        print('Сначала обучи адаптер или скопируй best/ с сервера в outputs/grpo/.')
    """),
    code("""
    import ipywidgets as widgets
    from contextlib import nullcontext

    if demo_model is not None:
        topic_input = widgets.Text(value='осенний вечер у реки', description='Тема:', layout=widgets.Layout(width='90%'))
        scheme_input = widgets.Dropdown(options=['ABAB', 'AABB'], description='Рифмовка:')
        mood_input = widgets.Dropdown(options=['светлое', 'задумчивое', 'печальное'], description='Настроение:')
        model_input = widgets.Dropdown(options=['После GRPO', 'До GRPO'], description='Модель:')
        seed_input = widgets.IntText(value=42, description='Seed:')
        button = widgets.Button(description='Написать стих', button_style='primary')
        output = widgets.Output()

        def on_generate(_):
            button.disabled = True
            try:
                with output:
                    output.clear_output()
                    context = demo_model.disable_adapter() if model_input.value == 'До GRPO' else nullcontext()
                    with context:
                        result = generate(demo_model, demo_tokenizer,
                                          make_prompt(topic_input.value, mood_input.value, scheme_input.value),
                                          seed=seed_input.value)
                    print(result['text'])
                    score = demo_reward.score_batch([result['text']], [topic_input.value], [scheme_input.value])[0]
                    display(pd.DataFrame([score]).round(3))
                    if result['truncated']:
                        print('Ответ достиг лимита токенов.')
            finally:
                button.disabled = False

        button.on_click(on_generate)
        display(widgets.VBox([topic_input, mood_input, scheme_input, model_input, seed_input, button, output]))
    """),
    md("""
    Если виджеты не работают в интерфейсе сервера, можно вызвать модель обычным кодом:
    """),
    code("""
    if demo_model is not None:
        prompt = make_prompt('тихий вечер в библиотеке', 'задумчивое', 'ABAB')
        print(generate(demo_model, demo_tokenizer, prompt, seed=123)['text'])
    """),
    md("""
    ## Ручная оценка и выводы

    Дополнительно можно выполнить `python scripts/prepare_review.py`.
    Он создаст 24 пары с перемешанными обозначениями A/B. В таблице предлагается
    поставить 0–5 за тему, смысл, ритм, рифму и приятность чтения.
    Соответствие A/B моделям хранится отдельно в `human_review_key.json`.
    Если оцениваю сам и уже видел ответы, такая оценка не является полностью слепой.

    После эксперимента нужно прочитать примеры вслух, заполнить вывод ниже
    и сохранить ноутбук с выполненными ячейками. Автоматический отчёт находится
    в `outputs/grpo/comparison/results.md`.

    **Вывод по реальному запуску:** пока не заполнен, RL ещё не запускался.
    Здесь нужно написать, насколько изменились ритм, смысл и разнообразие,
    и совпал ли рост reward с впечатлением от стихов. Отрицательный результат
    тоже нужно показать, если он получился.
    """),
]
notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}}
path = Path('notebooks/GRPO_poetry.ipynb')
path.parent.mkdir(exist_ok=True)
nbf.write(notebook, path)
print(path)
