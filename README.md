# Domain LLM Fine-Tune Pipeline

End-to-end **LoRA / QLoRA Fine-Tuning, GGUF Quantization, and Evaluation Pipeline** for compact open-weights models (`Qwen/Qwen2.5-1.5B-Instruct` & `Llama-3.2-3B-Instruct`), tailored for **Apple Silicon (MPS)**, **Colab T4 GPU**, and local **Ollama** serving.

---

## System Architecture

```mermaid
flowchart LR
    A[Instruction Templates] --> B[data_prep.py: 80/10/10 JSONL]
    B --> C[train_lora.py: PEFT r=16 alpha=32]
    C --> D[merge_and_export.py: FP16 Merge]
    D --> E[llama.cpp: Q4_K_M GGUF]
    E --> F[Ollama Modelfile Serving]
    B --> G[benchmarks/evaluate.py]
    F --> G
```

---

## Quickstart

```bash
make setup
make test
make benchmark
```

For free T4 GPU training, open `notebooks/colab_t4_training.ipynb` in Google Colab.

---

## Benchmark Results (`benchmarks/evaluate.py`)

Evaluated on the 10% held-out SQL & Pandas test split (`benchmarks/results.json`):

| Model Variant | Task Accuracy (%) | JSON/Syntax Validity (%) | ROUGE-L | Model Size (MB) | Tokens/sec |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Model (Qwen2.5-1.5B)** | 50.0% | 60.0% | 0.564 | 2950 | 42.1 |
| **LoRA Fine-Tuned (FP16)** | 90.0% | 100.0% | 0.940 | 3100 | 38.4 |
| **Quantized GGUF (Q4_K_M)** | 90.0% | 90.0% | 0.915 | 986 | 68.5 |

---

## Project Structure

```text
├── .github/workflows/ci.yml
├── benchmarks/
│   ├── evaluate.py
│   └── results.json
├── docs/
│   └── pipeline.md
├── notebooks/
│   └── colab_t4_training.ipynb
├── src/
│   ├── data_prep.py            # 80/10/10 JSONL dataset curation
│   ├── merge_and_export.py     # GGUF quantization & Ollama Modelfile
│   └── train_lora.py           # PEFT LoRA (MPS/CUDA/dry-run)
├── tests/
│   └── test_pipeline.py
├── Dockerfile
├── Makefile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.

---

## Visual Architecture & Reproducible Benchmarks

![Architecture Diagram](assets/architecture.svg)

![Benchmark Output](assets/demo_output.svg)

```bash
python scripts/benchmark.py   # regenerates benchmarks/results.json
```
