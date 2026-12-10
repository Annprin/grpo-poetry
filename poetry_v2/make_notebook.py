"""Демонстрация с сохранённым test и настоящей интерактивной генерацией."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


def main():
    cells = [
        md("""
        # ДЗ 2: учу CharLlama писать четверостишия

        Уровень 3. На вход подаю тему, на выходе — четыре строки, ямб, ABAB.
        База: `ai-forever/charllama-1.3B` (~1.37B параметров). Сначала LoRA-SFT
        на размеченных строфах, затем **GRPO** с моей функцией награды.
        В таблицах отдельно показан вклад SFT и прирост от GRPO.

        Перед запуском установить `requirements.txt` и `poetry_v2/requirements.txt`
        в окружение выбранного kernel. Для генерации нужен доступ к Hugging Face
        при первом скачивании базы и желательно NVIDIA GPU с 8+ GB памяти.
        Смысловой оценщик для обычной генерации не нужен.
        """),
        code("""
        import os
        import sys
        from pathlib import Path

        ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                     if (p / 'configs/final.json').exists()), None)
        if ROOT is None:
            raise RuntimeError('Открой ноутбук из распакованного проекта')
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
        os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
        os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
        import pandas as pd
        import torch
        from IPython.display import display, Image
        from src.common import read_json, read_jsonl
        config = read_json('configs/final.json')
        run = Path(config['output_dir'])
        frozen = read_json(run / 'final_model_frozen.json')
        print('GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')
        print('База:', config['model_name'], config['model_revision'])
        print('Выбран шаг GRPO:', frozen['best_step'])
        """),
        md("""
        ## Данные и награда

        Исходные строфы — ArsPoetica, авторы и названия сохранены. SFT разделён
        по произведениям. Для GRPO нужны только темы. Validation и test не входят
        в RL train. Test не использовался при выборе checkpoint.
        Ударения модели удаляю и расставляю заново через RUAccent.

        `P = .50 sqrt(M*R) + .25 M + .15 R + .10 T`

        `reward = F (.2+.8D) (.2+.8L) (.2+.8C) (.3+.7N) P`

        M — ямб по всем четырём строкам; R — обе пары рифм; T — тема по MiniLM;
        C — смысл и тема по замороженному Qwen 7B; D — отсутствие повторов;
        L — известные русские слова; N — новые 4-граммы относительно SFT train;
        F — формат. Формулы, ограничения и источники подробнее в `REPORT_IMPROVED.md`.
        """),
        code("""
        manifest = read_json('data/char/manifest.json')
        display(pd.DataFrame(manifest['splits']).T)
        display(pd.DataFrame(read_jsonl('data/char/train.jsonl'))[['topic', 'scheme']].head())
        calibration = read_json(run / 'reward_calibration.json')
        print('Reward предпочитает хорошую строфу перемешанной:', calibration['reward_pairwise_accuracy'])
        display(pd.DataFrame({'Исходные': calibration['gold_mean'],
                              'Перемешанные': calibration['shuffled_mean']}))
        """),
        md("""
        ## Настоящие логи и сравнение

        Сравниваю 72 ответа каждой политики: 24 темы × 3 seed. Параметры генерации
        одинаковы. Интервалы для прироста считаю bootstrap по темам (2000 повторов).
        Абсолютные метрики и интервалы не заменяют оценку читателем.
        """),
        code("""
        display(Image(filename=str(run / 'comparison/training.png')))
        display(Image(filename=str(run / 'comparison/validation.png')))
        metrics = read_json(run / 'comparison/metrics.json')
        keys = ['reward', 'meter', 'rhyme', 'joint_form_success', 'both_rhyme_pairs', 'all_lines_correct_syllables',
                'judge_coherence', 'judge_topic', 'strict_format', 'length_tokens', 'truncated', 'distinct_2', 'unique_poems']
        table = []
        for key in keys:
            rl = metrics['sft_to_grpo'][key]
            table.append({'Метрика': key, 'База': metrics['base_to_sft'][key]['before'],
                          'SFT': rl['before'], 'SFT + GRPO': rl['after'],
                          'Прирост GRPO': rl['delta'], '95% CI': rl.get('ci95')})
        display(pd.DataFrame(table).set_index('Метрика').round(3))
        """),
        md("""
        Первые три темы test и первый seed, без отбора по качеству.
        Все ответы, включая неудачные, лежат в `outputs/char13/*_test/generations.jsonl`.
        """),
        code("""
        saved = {stage: read_jsonl(run / f'{stage}_test/generations.jsonl')
                 for stage in ['base', 'sft', 'grpo']}
        for i in [0, 3, 6]:
            print('Тема:', saved['base'][i]['topic'])
            for stage in saved:
                print(stage.upper() + ':\\n' + saved[stage][i]['text'] + '\\n')
        """),
        md("""
        ## Своя тема

        Загрузка: база → слияние SFT-адаптера в памяти → подключение GRPO-адаптера.
        Отключение последнего даёт модель после SFT. Исходная база показана выше
        по сохранённому test. Генерирую ровно один ответ, без редактирования слов
        и выбора удачного кандидата. Из текста убираются только служебные символы
        и акценты, которые использовались при предобучении CharLlama.
        """),
        code("""
        from poetry_v2.model import load
        from poetry_v2.inference import write_poem
        model, tokenizer = load(config, stage='grpo')

        def poem(topic, seed=42, after_grpo=True):
            from contextlib import nullcontext
            context = nullcontext() if after_grpo else model.disable_adapter()
            with context:
                result = write_poem(model, tokenizer, topic, config, seed)
            print(result['text'])
            if result['truncated']:
                print('[Достигнут лимит длины]')
            return result

        result = poem('вечерний дождь в городе', seed=123)
        """),
        code("""
        import ipywidgets as widgets
        topic = widgets.Text(value='огонь в деревенской печи', description='Тема:',
                             layout=widgets.Layout(width='90%'))
        seed = widgets.IntText(value=42, description='Seed:')
        stage = widgets.Checkbox(value=True, description='После GRPO')
        button = widgets.Button(description='Написать стих', button_style='primary')
        out = widgets.Output()

        def click(_):
            button.disabled = True
            try:
                with out:
                    out.clear_output()
                    poem(topic.value, seed.value, stage.value)
            finally:
                button.disabled = False

        button.on_click(click)
        display(widgets.VBox([topic, seed, stage, button, out]))
        """),
        md("""
        Если виджеты не работают: `poem('твоя тема', seed=42)`.
        Повторное обучение описано в `README_IMPROVED.md`; ноутбук его не запускает
        автоматически. В архиве сохранены оба обученных адаптера, данные и логи.

        У метрик есть ограничения: автоматическая рифма не всегда звучит удачно,
        RUAccent ошибается на омографах, а оценщик иногда принимает странный образ.
        Я не выдаю автоматическую оценку за мнение людей. Для ручной проверки
        приложена пустая таблица с перемешанными обозначениями моделей.
        """),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}}
    path = Path("notebooks/GRPO_poetry_improved.ipynb")
    nbf.write(nb, path)
    print(path)


if __name__ == "__main__":
    main()
