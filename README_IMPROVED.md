# ДЗ 2: стихотворения через GRPO, уровень 3

Основной вариант — CharLlama 1.3B, LoRA-SFT и затем GRPO с собственной наградой.
Модель пишет четверостишие на русском языке по заданной теме: ямб, ABAB.
Сравнение включает исходную базу, SFT и SFT + GRPO. Подробные результаты
и ограничения находятся в `REPORT_IMPROVED.md`.

Первый слабый опыт Qwen 1.5B сохранён отдельно в `submission.zip`.
Он не является итоговой моделью этого варианта.

## Версия на GitHub

В репозитории находятся код, данные, выполненный ноутбук и небольшие файлы
результатов. Обученные веса и ZIP-комплект для сдачи хранятся отдельно.
Перед генерацией нужно взять из `submission_improved.zip` обе папки:

- `outputs/char13_strict/sft/best/` — SFT-адаптер;
- `outputs/char13_strict/grpo/best/` — GRPO-адаптер.

Скопируйте их в такие же пути в клоне репозитория. Точная базовая модель и
её revision закреплены в `configs/final.json`; база скачивается с Hugging Face
при первом запуске. Для просмотра сохранённых таблиц и графиков веса не нужны.

## Быстро попробовать

Нужны Python 3.11, зависимости и желательно NVIDIA GPU с 8+ GB памяти.
Первый запуск скачивает публичную базу с Hugging Face (~5.5 GB исходных весов).
В архиве находятся оба обученных LoRA-адаптера; базовые веса не дублируются.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r poetry_v2/requirements.txt
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m poetry_v2.inference --topic 'свет в деревенском окне' --seed 42
```

Ноутбук: **`notebooks/GRPO_poetry_improved.ipynb`**. Он показывает сохранённые
сравнения, графики и позволяет вводить свои темы. Обычная генерация не требует
вспомогательного LLM-оценщика. Отключение GRPO в виджете показывает SFT.
Исходную базу можно вызвать через CLI с `--stage base`.

Для сервера с собственным кэшем задайте `HF_HOME` перед запуском. Если публичная
модель выдаёт ошибку авторизации из-за старого локального токена, задайте
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`. Токен для этих открытых моделей не требуется.

Фактические пути к выбранным весам находятся в `configs/final.json`
(`output_dir`, `sft_dir`).

## Что сдавать

- Код: `poetry_v2/`, базовые функции в `src/`, итоговая конфигурация `configs/final.json`.
- Обученная модель: **обе** папки `outputs/char13_strict/sft/best/` и
  `outputs/char13_strict/grpo/best/`; GRPO-адаптер применяется поверх базы со слитым SFT.
- Выполненный `notebooks/GRPO_poetry_improved.ipynb` с интерактивной генерацией.
- Данные: `data/char/`; исходники, отбор, авторы, лицензии и калибровка — `data/v2/`.
- Логи: `outputs/char13_strict/grpo/training_log.jsonl` с reward, длиной, entropy;
  `validation_log.jsonl`, все три `*_test/`, результаты калибровки и логи оценщика.
- Описание reward и реальных результатов: `REPORT_IMPROVED.md`.

Архив для сдачи собирается командой `python -m poetry_v2.package` после
окончания обучения и выполнения ноутбука. В `MANIFEST_IMPROVED.json` записаны
SHA256 всех файлов, включённых в архив. Контрольная сумма самого ZIP лежит рядом.

## Повторить обучение

Основной запуск рассчитан на **две RTX 3090 24 GB**: поэт на GPU 0,
замороженный Qwen 7B в 4 битах на GPU 1. RUAccent и MiniLM работают на CPU.
Версии пакетов закреплены. Нужна CUDA-сборка torch 2.8.0, совместимая
с драйвером сервера. Для генерации двух GPU не требуется.

Существующий опыт скрипты не перезаписывают. Для нового опыта скопируйте
конфигурацию, задайте новый `output_dir` и соответствующий `sft_dir`.
Пример настройки перед всеми следующими командами:

```bash
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
```

Данные уже приложены. Их можно пересобрать из сохранённых исходников и меток:

```bash
python -m poetry_v2.corpus
python -m poetry_v2.char_data
CUDA_VISIBLE_DEVICES=0 python -m poetry_v2.char_sft --config configs/new_run.json
```

В отдельном терминале запустите оценщик, оставьте его работать:

```bash
CUDA_VISIBLE_DEVICES=1 python -m poetry_v2.judge_server --config configs/new_run.json
```

Перед запуском GRPO в отдельном терминале сохраните промежуточные кандидаты:

```bash
python -m poetry_v2.balanced_selection --watch --config configs/new_run.json
```

Далее на GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 python -m poetry_v2.calibrate --config configs/new_run.json
CUDA_VISIBLE_DEVICES=0 python -m poetry_v2.evaluate --config configs/new_run.json --stage sft --output outputs/new_run/initial_validation
CUDA_VISIBLE_DEVICES=0 python -m poetry_v2.train --config configs/new_run.json
```

Финальная конфигурация включает `strict_rhymes=true`: проверяются гласные
после ударения и опорный согласный открытой рифмы. Ранние прототипы с более
мягкой рифмой сохранены отдельно; их reward не сравнивается напрямую с новым.

После окончания обучения:

```bash
CUDA_VISIBLE_DEVICES=0 python -m poetry_v2.finish_run --config configs/new_run.json
```

Эта команда выбирает checkpoint с приростом reward без снижения средних
оценок смысла и темы относительно SFT, фиксирует веса и проводит test.
Файлы результата не перезаписываются.

После выбора checkpoint нужно зафиксировать конфигурацию, веса и test,
а затем оценить все три стадии одинаково. Эти шаги автоматизированы
в `poetry_v2/experiment_job.py`; он ожидает статус `sft_ready` от
`poetry_v2/char_job.py`. На использованном сервере оба запуска выполнялись
из локального диска, поскольку NFS периодически зависал. В job-файлах
заданы пути к рабочему кэшу этого сервера; для другой машины удобнее
запускать команды выше и пользоваться `poetry_v2.finish_run`. Для использованного сравнения кандидатов применяется
`python -m poetry_v2.select_run --evaluate`: он ждёт завершения всех кандидатов,
выбирает по validation, фиксирует `configs/final.json` и открывает общий test.

Проверки кода:

```bash
python -m unittest discover -s tests -q
```

Итоговый test нельзя использовать для подбора настроек. При новом подборе
после просмотра результатов потребуется новый набор тем. Bootstrap по темам
и замороженный оценщик помогают сравнивать политики, но не гарантируют
художественное качество или оценку преподавателя.
