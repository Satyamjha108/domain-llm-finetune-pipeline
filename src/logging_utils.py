"""Structured JSON logging and lightweight input validation for pipeline stages."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("finetune_pipeline")


def log_event(event: str, *, level: str = "INFO", **fields: Any) -> str:
    """Emit a structured JSON log record and return the serialized payload."""
    payload: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level.upper(),
        "event": event,
        **fields,
    }
    serialized = json.dumps(payload, separators=(",", ":"), default=str)
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(serialized)
    return serialized


def validate_jsonl_file(
    path: str | Path,
    *,
    required_keys: tuple[str, ...] = ("id", "messages"),
) -> int:
    """Validate that a JSONL dataset file exists and every non-empty line is well-formed JSON."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    count = 0
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {file_path}:{line_no}")
            missing = [key for key in required_keys if key not in record]
            if missing:
                raise ValueError(f"Missing required keys {missing} at {file_path}:{line_no}")
            count += 1

    if count == 0:
        raise ValueError(f"Dataset file contains no valid records: {file_path}")
    return count
