"""Выполнить демо в текущем Python-окружении и сохранить выводы ячеек."""
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    path = root / 'notebooks/GRPO_poetry.ipynb'
    nb = nbformat.read(path, as_version=4)
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(nb, km=km, timeout=600,
                            resources={'metadata': {'path': str(root)}})
    try:
        client.execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    nbformat.write(nb, path)
    print(f'Ноутбук выполнен и сохранён: {path}')
