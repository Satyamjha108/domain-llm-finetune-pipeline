"""Production-readiness tests for structured logging and dataset/config validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.logging_utils import log_event, validate_jsonl_file
from src.train_lora import LoraTrainingConfig


def test_log_event_emits_valid_json() -> None:
    raw = log_event("unit_check", stage="data_prep", records=10)
    parsed = json.loads(raw)
    assert parsed["event"] == "unit_check"
    assert parsed["level"] == "INFO"
    assert parsed["stage"] == "data_prep"
    assert parsed["records"] == 10
    assert "timestamp" in parsed


def test_validate_jsonl_file_rejects_bad_records(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        validate_jsonl_file(bad_json)

    missing_keys = tmp_path / "missing.jsonl"
    missing_keys.write_text('{"id": "1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required keys"):
        validate_jsonl_file(missing_keys)


def test_lora_config_validation() -> None:
    LoraTrainingConfig().validate()
    with pytest.raises(ValueError, match="lora_r"):
        LoraTrainingConfig(lora_r=0).validate()
    with pytest.raises(ValueError, match="lora_dropout"):
        LoraTrainingConfig(lora_dropout=1.0).validate()
