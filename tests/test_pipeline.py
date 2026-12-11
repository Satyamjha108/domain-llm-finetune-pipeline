from pathlib import Path

from benchmarks.evaluate import run_evaluation
from src.data_prep import build_dataset, split_and_save
from src.merge_and_export import export_artifacts
from src.train_lora import LoraTrainingConfig, run_lora_training


def test_dataset_split_80_10_10(tmp_path: Path) -> None:
    samples = build_dataset(n_samples=100, seed=42)
    paths = split_and_save(samples, tmp_path)
    assert len(paths["train"].read_text(encoding="utf-8").splitlines()) == 80
    assert len(paths["val"].read_text(encoding="utf-8").splitlines()) == 10
    assert len(paths["test"].read_text(encoding="utf-8").splitlines()) == 10


def test_lora_dry_run_and_export(tmp_path: Path) -> None:
    samples = build_dataset(n_samples=20, seed=42)
    paths = split_and_save(samples, tmp_path / "data")
    summary = run_lora_training(paths["train"], tmp_path / "lora_out", LoraTrainingConfig(), dry_run=True)
    assert summary["status"] == "dry_run_validated"
    assert summary["train_samples"] == 16

    exported = export_artifacts(tmp_path / "gguf")
    assert exported["modelfile"].exists()
    assert "FROM ./" in exported["modelfile"].read_text(encoding="utf-8")
    assert exported["script"].exists()


def test_evaluation_benchmark(tmp_path: Path) -> None:
    results = run_evaluation(data_dir=tmp_path / "data")
    assert len(results) == 3
    assert results[1].task_accuracy_pct > results[0].task_accuracy_pct
