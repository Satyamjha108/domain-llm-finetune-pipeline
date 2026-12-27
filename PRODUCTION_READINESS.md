# Production Readiness

## Stack Summary

- **Type**: Batch fine-tuning & quantization pipeline (non-API)
- **Modules**: `src/data_prep.py` (deterministic 80/10/10 split), `src/train_lora.py` (LoRA config + hardware detection), `src/merge_and_export.py` (GGUF + Ollama Modelfile export), `src/logging_utils.py` (structured JSON logging + validation)
- **Runtime Dependencies**: `pydantic` (core), optional `torch`/`peft`/`transformers` for non-dry-run training
- **Tests & CI**: `pytest` + `ruff` + `pip check` + `pip-audit` via `.github/workflows/ci.yml`

## Implemented

- Structured JSON event logging (`src/logging_utils.py:log_event`) integrated into `run_lora_training`.
- Pre-flight JSONL schema validation (`validate_jsonl_file`) and hyperparameter bounds checking (`LoraTrainingConfig.validate()`).
- Dedicated `security-audit` CI job running `pip-audit -r requirements.txt` alongside `python -m pip check`.
- Production-readiness test coverage in `tests/test_production_readiness.py`.

## Planned for Scale

- Reproducible container builds with pinned hashes for GPU training environments (`CUDA`/`MPS`).
- Automated experiment tracking (MLflow/W&B) with model registry promotion gates based on eval benchmarks.
- Checksum verification and provenance manifests for exported GGUF artifacts.
