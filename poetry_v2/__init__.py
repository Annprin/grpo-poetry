"""Второй эксперимент: примеры хороших стихов, затем GRPO."""

# На учебном сервере в системный Python добавлен чужой editable-проект
# на NFS. Поиск необязательных модулей там иногда зависает на минуты.
# Флаг действует только в наших серверных запусках, исходную среду не меняем.
import os
import sys

if os.environ.get("MMOT_ISOLATE_IMPORTS") == "1":
    sys.path[:] = [p for p in sys.path if not p.startswith(("/data/", "/home/admin/projects/"))]
