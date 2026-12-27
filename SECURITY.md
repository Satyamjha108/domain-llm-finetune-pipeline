# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities in **Domain LLM Finetune Pipeline** privately via GitHub Security Advisories rather than opening a public issue. Include reproduction steps, affected scripts/configs, and impact.

## Implemented Controls

- **Dataset Validation**: `src/logging_utils.py:validate_jsonl_file` enforces strict JSONL syntax, object structure, and required schema keys (`id`, `messages`) before training begins.
- **Configuration Validation**: `LoraTrainingConfig.validate()` rejects invalid hyperparameters (non-positive LoRA rank/alpha, out-of-range dropout, non-positive learning rate/epochs/batch size).
- **CI Dependency Checks**: `.github/workflows/ci.yml` runs `python -m pip check` in the main test job and `pip-audit -r requirements.txt` in a dedicated `security-audit` job.
- **Deterministic Offline Pipeline**: Default dataset curation and dry-run validation execute locally without external network calls or credential handling.

## Out of Scope / Recommended for Production Training

- Scan untrusted training datasets for PII and prompt-injection patterns before fine-tuning.
- Verify checksums/signatures on downloaded base model weights and avoid loading untrusted pickle checkpoints (`safetensors` preferred).
- Pin exact dependency versions with hashes and sign released GGUF artifacts.
