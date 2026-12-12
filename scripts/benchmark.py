"""Reproducible benchmark runner for Domain LLM Fine-Tune Pipeline."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.evaluate import run_evaluation as run_eval


def main() -> None:
    tracemalloc.start()
    t0 = time.perf_counter()
    run_eval()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    results_path = ROOT / "benchmarks" / "results.json"
    data = json.loads(results_path.read_text(encoding="utf-8"))
    print(json.dumps({"eval_latency_ms": elapsed_ms, "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3), "variants": data}, indent=2))


if __name__ == "__main__":
    main()
