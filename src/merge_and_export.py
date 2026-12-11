"""Merge LoRA adapters, prepare GGUF quantization commands, and export Ollama Modelfile."""

from __future__ import annotations

from pathlib import Path


def generate_modelfile(
    gguf_filename: str = "qwen2.5-1.5b-sql-q4_k_m.gguf",
    temperature: float = 0.1,
    system_prompt: str = "Return valid JSON containing an executable SQL or Pandas query.",
) -> str:
    """Build an Ollama Modelfile pointing to the quantized GGUF weights."""
    return (
        f"FROM ./{gguf_filename}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER num_ctx 2048\n"
        f'SYSTEM "{system_prompt}"\n'
    )


def build_gguf_commands(
    merged_dir: str | Path,
    gguf_out_dir: str | Path,
    quant_type: str = "Q4_K_M",
) -> list[str]:
    """Return llama.cpp FP16 -> GGUF conversion and quantization commands."""
    merged = Path(merged_dir)
    out = Path(gguf_out_dir)
    fp16_path = out / "model-f16.gguf"
    quant_path = out / f"model-{quant_type.lower()}.gguf"
    return [
        f"python3 llama.cpp/convert_hf_to_gguf.py {merged} --outfile {fp16_path} --outtype f16",
        f"./llama.cpp/build/bin/llama-quantize {fp16_path} {quant_path} {quant_type}",
        f"ollama create domain-sql-coder -f {out / 'Modelfile'}",
    ]


def export_artifacts(
    out_dir: str | Path,
    gguf_filename: str = "qwen2.5-1.5b-sql-q4_k_m.gguf",
) -> dict[str, Path]:
    """Write Modelfile and quantization script into out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    modelfile_path = target / "Modelfile"
    modelfile_path.write_text(generate_modelfile(gguf_filename=gguf_filename), encoding="utf-8")

    cmds = build_gguf_commands("artifacts/merged_fp16", target, quant_type="Q4_K_M")
    script_path = target / "quantize_and_serve.sh"
    script_path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(cmds) + "\n", encoding="utf-8")

    return {"modelfile": modelfile_path, "script": script_path}
