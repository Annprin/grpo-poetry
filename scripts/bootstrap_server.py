"""Подготовка локального venv и запуск задания; файлы проекта остаются на NFS."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    runtime = Path("/tmp/mmot-task2-admin")
    runtime.mkdir(exist_ok=True, mode=0o700)
    if runtime.stat().st_uid != os.getuid():
        raise RuntimeError("Каталог runtime принадлежит другому пользователю")
    link = ROOT / ".runtime"
    if not link.exists():
        link.symlink_to(runtime, target_is_directory=True)
    if link.resolve() != runtime:
        raise RuntimeError(".runtime уже указывает на другой каталог")
    state = {"phase": "installing", "pid": os.getpid(),
             "runtime": str(runtime), "updated_utc": datetime.now(timezone.utc).isoformat()}
    (ROOT / "outputs/job_status.json").write_text(json.dumps(state, indent=2) + "\n")
    python = runtime / "venv/bin/python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(runtime / "venv")], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-cache-dir", "--no-compile",
                    "--disable-pip-version-check", "--progress-bar", "off", "-r", "requirements.txt"], check=True)
    subprocess.run([str(python), "-u", "scripts/server_job.py"], check=True)


if __name__ == "__main__":
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / "outputs/bootstrap.log").open("a", encoding="utf-8", buffering=1) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        try:
            main()
        except Exception:
            error = traceback.format_exc()
            (ROOT / "outputs/job_status.json").write_text(json.dumps({"phase": "failed", "error": error}, indent=2) + "\n")
            raise
