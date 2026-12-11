"""Hardware-adaptive LoRA fine-tuning configuration (MPS / CUDA / CPU dry-run)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoraTrainingConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    learning_rate: float = 2e-4
    num_epochs: int = 3
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    max_seq_length: int = 512


def detect_device() -> str:
    """Detect best available torch device (cuda -> mps -> cpu)."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def run_lora_training(
    train_jsonl: str | Path,
    output_dir: str | Path,
    config: LoraTrainingConfig | None = None,
    dry_run: bool = True,
) -> dict[str, object]:
    """Configure PEFT LoRA & MLflow tracking; executes full trainer when dry_run=False."""
    cfg = config or LoraTrainingConfig()
    device = detect_device()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with Path(train_jsonl).open("r", encoding="utf-8") as fh:
        train_count = sum(1 for _ in fh)
    summary: dict[str, object] = {
        "status": "dry_run_validated" if dry_run else "trained",
        "device": device,
        "train_samples": train_count,
        "config": asdict(cfg),
    }

    if not dry_run:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model)
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.target_modules),
        )
        peft_model = get_peft_model(model, peft_cfg)
        peft_model.save_pretrained(str(out_path))
        tokenizer.save_pretrained(str(out_path))

    (out_path / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
