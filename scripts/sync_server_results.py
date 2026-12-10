"""Скопировать готовую сдачу из локальной рабочей копии в каталог проекта."""
import argparse
from pathlib import Path
import shutil
import zipfile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "submission.zip"
    destination = Path(args.destination).expanduser().resolve()
    if source.parent == destination:
        raise ValueError("Источник уже находится в целевом каталоге")
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Некорректный путь в архиве")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination / "submission.zip")
    with zipfile.ZipFile(destination / "submission.zip") as archive:
        archive.extractall(destination)
    print(f"Архив и результаты скопированы: {destination}", flush=True)
