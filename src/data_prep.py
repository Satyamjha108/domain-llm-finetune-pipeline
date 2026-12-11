"""Deterministic 80/10/10 instruction-tuning dataset curation (SQL & Pandas generation)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InstructionSample:
    id: str
    domain: str
    instruction: str
    input_schema: str
    output: str


_RAW_TEMPLATES: list[tuple[str, str, str, str]] = [
    (
        "sql",
        "Count active students per department ordered descending.",
        "students(id, name, department, status)",
        '{"query": "SELECT department, COUNT(*) AS total FROM students WHERE status = \'active\' GROUP BY department ORDER BY total DESC;", "engine": "sqlite"}',
    ),
    (
        "sql",
        "Find top 5 courses by average attendance percentage.",
        "attendance(student_id, course_code, attended, total)",
        '{"query": "SELECT course_code, AVG(attended * 100.0 / total) AS avg_pct FROM attendance GROUP BY course_code ORDER BY avg_pct DESC LIMIT 5;", "engine": "sqlite"}',
    ),
    (
        "sql",
        "List faculty members with more than 3 assigned courses.",
        "teaching_load(faculty_id, course_code, semester)",
        '{"query": "SELECT faculty_id, COUNT(DISTINCT course_code) AS courses FROM teaching_load GROUP BY faculty_id HAVING COUNT(DISTINCT course_code) > 3;", "engine": "sqlite"}',
    ),
    (
        "sql",
        "Compute total fee collected per payment mode in 2026.",
        "payments(id, prn, amount, mode, paid_at)",
        '{"query": "SELECT mode, SUM(amount) AS revenue FROM payments WHERE strftime(\'%Y\', paid_at) = \'2026\' GROUP BY mode;", "engine": "sqlite"}',
    ),
    (
        "pandas",
        "Filter rows where sgpa >= 8.5 and compute mean attendance by branch.",
        "df[student_id, branch, sgpa, attendance]",
        '{"code": "df[df[\'sgpa\'] >= 8.5].groupby(\'branch\')[\'attendance\'].mean().reset_index()", "engine": "pandas"}',
    ),
    (
        "pandas",
        "Fill missing numeric marks with column median and sort descending by total.",
        "df[prn, cia1, cia2, total]",
        '{"code": "df.fillna(df.median(numeric_only=True)).sort_values(\'total\', ascending=False)", "engine": "pandas"}',
    ),
    (
        "pandas",
        "Compute 7-day rolling mean of daily campus orders.",
        "df[date, orders]",
        '{"code": "df.sort_values(\'date\').assign(rolling_7d=lambda d: d[\'orders\'].rolling(7, min_periods=1).mean())", "engine": "pandas"}',
    ),
    (
        "pandas",
        "Pivot hostel gate passes by block and approval status.",
        "df[pass_id, block, status]",
        '{"code": "df.pivot_table(index=\'block\', columns=\'status\', values=\'pass_id\', aggfunc=\'count\', fill_value=0)", "engine": "pandas"}',
    ),
]


def build_dataset(n_samples: int = 100, seed: int = 42) -> list[InstructionSample]:
    """Generate a deterministic instruction dataset of size n_samples."""
    rng = random.Random(seed)
    samples: list[InstructionSample] = []
    for i in range(n_samples):
        domain, instr, schema, out = _RAW_TEMPLATES[i % len(_RAW_TEMPLATES)]
        variant = f" [batch={(i // len(_RAW_TEMPLATES)) + 1}]" if i >= len(_RAW_TEMPLATES) else ""
        samples.append(
            InstructionSample(
                id=f"sample-{i:04d}",
                domain=domain,
                instruction=f"{instr}{variant}",
                input_schema=schema,
                output=out,
            )
        )
    rng.shuffle(samples)
    return samples


def split_and_save(
    samples: list[InstructionSample],
    out_dir: str | Path,
) -> dict[str, Path]:
    """Split samples strictly 80/10/10 into train/val/test JSONL files."""
    n = len(samples)
    train_end = int(0.8 * n)
    val_end = train_end + int(0.1 * n)

    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for name, items in splits.items():
        path = target / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                record = {
                    "id": item.id,
                    "domain": item.domain,
                    "messages": [
                        {"role": "system", "content": "Return valid JSON containing an executable SQL or Pandas query."},
                        {"role": "user", "content": f"Schema: {item.input_schema}\nTask: {item.instruction}"},
                        {"role": "assistant", "content": item.output},
                    ],
                }
                fh.write(json.dumps(record) + "\n")
        paths[name] = path

    return paths


if __name__ == "__main__":
    dataset = build_dataset(n_samples=100, seed=42)
    written = split_and_save(dataset, Path("data"))
    print({k: str(v) for k, v in written.items()})
