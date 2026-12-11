# Fine-Tuning & Quantization Pipeline

1. **Data Curation (`src/data_prep.py`):** Generates deterministic JSONL splits (80% train, 10% val, 10% test).
2. **LoRA Fine-Tuning (`src/train_lora.py`):** Targets `q_proj, v_proj, k_proj, o_proj` with `r=16, lora_alpha=32` and MPS/CUDA gradient checkpointing.
3. **Export & Quantization (`src/merge_and_export.py`):** Produces `llama.cpp` `Q4_K_M` GGUF conversion scripts and an Ollama `Modelfile`.
4. **Evaluation (`benchmarks/evaluate.py`):** Scores Task Accuracy, JSON Validity, ROUGE-L, Model Size (MB), and Tokens/sec.
