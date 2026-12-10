"""Комплект для сдачи: проверяю файлы, ячейки и обязательные логи."""
import hashlib
from pathlib import Path
import shutil
import zipfile
import nbformat
from src.common import read_json, read_jsonl, write_json, file_hash


def main():
    config = read_json("configs/final.json")
    root = Path(config["output_dir"])
    required = ["sft/best/adapter_model.safetensors", "sft/best/adapter_config.json",
                "grpo/best/adapter_model.safetensors", "grpo/best/adapter_config.json",
                "grpo/training_log.jsonl", "grpo/validation_log.jsonl", "grpo/best_score.json",
                "base_test/generations.jsonl", "sft_test/generations.jsonl", "grpo_test/generations.jsonl",
                "comparison/metrics.json", "comparison/training.png", "comparison/validation.png",
                "final_model_frozen.json", "reward_calibration.json"]
    missing = [str(root / name) for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Не хватает файлов: " + ", ".join(missing))
    notebook = Path("notebooks/GRPO_poetry_improved.ipynb")
    cells = [c for c in nbformat.read(notebook, as_version=4).cells if c.cell_type == "code"]
    if any(c.execution_count is None or any(o.output_type == "error" for o in c.outputs) for c in cells):
        raise RuntimeError("Сначала выполнить все ячейки ноутбука без ошибок")
    logs = read_jsonl(root / "grpo/training_log.jsonl")
    for key in ["reward", "completions/mean_length", "entropy"]:
        if not any(key in row for row in logs):
            raise ValueError(f"Нет обязательной метрики: {key}")
    for stem in ["README", "REPORT"]:
        source, target = Path(stem + "_IMPROVED.md"), Path(stem + ".md")
        backup = Path(stem + "_FIRST_RUN.md")
        if target.exists() and not backup.exists() and target.read_bytes() != source.read_bytes():
            shutil.copy2(target, backup)
        shutil.copy2(source, target)
    selected = [Path(p) for p in ["README.md", "REPORT.md", "README_IMPROVED.md", "REPORT_IMPROVED.md", "requirements.txt",
                                 "poetry_v2", "src", "scripts", "tests", "configs", "data", str(notebook), str(root)]]
    # Аудит замороженного оценщика запущен с config v3, это та же закреплённая 7B.
    selected += [Path("outputs/v3/judge_audit.jsonl")]
    selected += [Path("artifacts/reward_controls.json")]
    diagnostics = Path("artifacts/prior_validation")
    if diagnostics.exists():
        selected.append(diagnostics)
    diagnostics = Path("artifacts/grpo_candidates")
    if diagnostics.exists():
        selected.append(diagnostics)
    paths = set()
    for entry in selected:
        for path in ([entry] if entry.is_file() else entry.rglob("*")):
            if (path.is_file() and "__pycache__" not in path.parts
                    and not {"review_candidates", "reward_best_before_balance"}.intersection(path.parts)
                    and not any(p.startswith("checkpoint-") for p in path.parts)
                    and path.suffix not in {".pyc", ".sqlite"}
                    and "vendor_inspection" not in path.parts):
                paths.add(path)
    write_json("MANIFEST_IMPROVED.json", {str(p): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
                                          for p in sorted(paths)})
    paths.add(Path("MANIFEST_IMPROVED.json"))
    destination = Path("submission_improved.zip")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path)
    # Читаю потоково, чтобы не держать большой архив в памяти.
    with destination.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    Path("submission_improved.sha256").write_text(f"{digest}  {destination.name}\n")
    print(destination.resolve(), destination.stat().st_size, digest)


if __name__ == "__main__":
    main()
