import argparse
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/grpo")
    parser.add_argument("--output", default="submission.zip")
    parser.add_argument("--source-only", action="store_true", help="Архив кода для переноса на сервер")
    args = parser.parse_args()
    root = Path(args.root)
    if not args.source_only:
        required = ["best/adapter_config.json", "best/adapter_model.safetensors", "best/run_config.json",
                    "training_log.jsonl", "before/generations.jsonl", "after/generations.jsonl",
                    "comparison/metrics.json", "comparison/training.png", "resolved_config.json"]
        missing = [str(root / name) for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError("Работа ещё не готова к сдаче. Нет файлов:\n" + "\n".join(missing))
    selected = [Path(p) for p in ["README.md", "REPORT.md", "requirements.txt", ".gitignore", "src", "scripts", "tests", "configs", "data", "notebooks", "artifacts"]]
    if not args.source_only:
        selected.append(root)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in selected:
            files = [entry] if entry.is_file() else entry.rglob("*")
            for path in files:
                if path.is_file() and "__pycache__" not in path.parts and not any(part.startswith("checkpoint-") for part in path.parts):
                    archive.write(path)
    print(Path(args.output).resolve())


if __name__ == "__main__":
    main()
