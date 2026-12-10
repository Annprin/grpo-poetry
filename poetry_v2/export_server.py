"""Сохранить проверенный архив и распакованный проект на постоянный диск."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import zipfile


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    source = Path("submission_improved.zip")
    digest = sha256(source)
    root = Path(args.destination).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"submission_improved-{digest[:10]}.zip"
    if target.exists():
        if sha256(target) != digest:
            raise FileExistsError(target)
    else:
        temporary = target.with_suffix(".zip.part")
        print("Копирую архив:", target, flush=True)
        with source.open("rb") as src, temporary.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        if sha256(temporary) != digest:
            raise RuntimeError("Контрольная сумма копии не совпала")
        temporary.rename(target)
    target.with_suffix(".sha256").write_text(f"{digest}  {target.name}\n")
    folder = root / f"improved_{digest[:10]}"
    folder.mkdir(exist_ok=False)
    print("Распаковываю:", folder, flush=True)
    with zipfile.ZipFile(source) as archive:
        for i, member in enumerate(archive.infolist()):
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Недопустимый путь в архиве")
            archive.extract(member, folder)
            if i % 30 == 0:
                print("Файлов распаковано:", i + 1, flush=True)
    (folder / "EXPORTED.ok").write_text(digest + "\n")
    (root / "LATEST_IMPROVED.txt").write_text(f"Проект: {folder}\nАрхив: {target}\nSHA256: {digest}\n")
    print("Готово:", folder, flush=True)
