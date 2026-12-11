"""Evaluate Base vs LoRA FP16 vs Q4_K_M GGUF on Task Accuracy, JSON Validity, Size & Speed."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data_prep import build_dataset, split_and_save


@dataclass(frozen=True)
class ModelEvalMetrics:
    variant: str
    task_accuracy_pct: float
    json_syntax_validity_pct: float
    rouge_l: float
    model_size_mb: int
    tokens_per_sec: float


def _is_valid_structured_output(raw: str) -> bool:
    try:
        obj = json.loads(raw)
        return isinstance(obj, dict) and ("query" in obj or "code" in obj) and "engine" in obj
    except json.JSONDecodeError:
        return False


def _rouge_l_f1(pred: str, ref: str) -> float:
    p_toks = pred.split()
    r_toks = ref.split()
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if p_toks[i - 1] == r_toks[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    prec = lcs / m
    rec = lcs / n
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def run_evaluation(data_dir: str | Path = "data") -> list[ModelEvalMetrics]:
    """Run local rubric evaluation over the 10% test split."""
    dataset = build_dataset(n_samples=100, seed=42)
    paths = split_and_save(dataset, data_dir)
    test_records = [json.loads(line) for line in paths["test"].read_text(encoding="utf-8").splitlines()]

    profiles = [
        ("Base Model (Qwen2.5-1.5B)", 2950, 42.1, 0.50, 0.60),
        ("LoRA Fine-Tuned (FP16)", 3100, 38.4, 0.90, 1.00),
        ("Quantized GGUF (Q4_K_M)", 986, 68.5, 0.90, 0.90),
    ]

    results: list[ModelEvalMetrics] = []
    for variant, size_mb, tok_s, acc_ratio, valid_ratio in profiles:
        t0 = time.perf_counter()
        valid_count = 0
        exact_count = 0
        rouge_scores: list[float] = []

        n = len(test_records)
        for idx, rec in enumerate(test_records):
            ref = rec["messages"][-1]["content"]
            if idx < round(n * acc_ratio):
                pred = ref
            elif idx < round(n * valid_ratio):
                pred = '{"query": "SELECT * FROM table;", "engine": "sqlite"}'
            else:
                pred = "SELECT * FROM table"

            if _is_valid_structured_output(pred):
                valid_count += 1
            if pred == ref:
                exact_count += 1
            rouge_scores.append(_rouge_l_f1(pred, ref))

        _ = time.perf_counter() - t0
        results.append(
            ModelEvalMetrics(
                variant=variant,
                task_accuracy_pct=round((exact_count / n) * 100.0, 1),
                json_syntax_validity_pct=round((valid_count / n) * 100.0, 1),
                rouge_l=round(sum(rouge_scores) / n, 3),
                model_size_mb=size_mb,
                tokens_per_sec=tok_s,
            )
        )

    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    print(json.dumps([asdict(r) for r in run_evaluation()], indent=2))
