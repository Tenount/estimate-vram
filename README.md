# estimate-vram

Estimate VRAM/RAM requirements for GGUF models using `gguf-parser`.

## Features

- Accurate memory estimation based on model architecture
- KV cache calculation with different quantization types
- MoE offload recommendations (`-cmoe` / `-ncmoe`)
- Alternative quantization suggestions from HuggingFace repos
- Ready-to-use `llama-server` commands

## Requirements

- Python 3.10+
- [gguf-parser](https://github.com/gpustack/gguf-parser-go) in PATH


## Usage
```bash
# Basic (context 8192 by default)
estimate-vram -m ./model.gguf

# Custom context
estimate-vram -m ./model.gguf -c 32768

# From HuggingFace
estimate-vram \
    --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \
    --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf"

# Flash attention + quantized KV cache (saves VRAM)
estimate-vram \
    --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \
    --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf" \
    -c 16384 -fa -ctk q8_0 -ctv q8_0

# Find alternatives
estimate-vram \
    --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \
    --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf" \
    --suggest-quants

# MoE offload analysis
estimate-vram \
    --hf-repo "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF" \
    --hf-file "Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf" \
    --moe-offload
```

# Example

```txt

$ just run estimate-vram --hf-repo "unsloth/GLM-4.7-Flash-GGUF" --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf"

============================================================
 MODEL INFORMATION
============================================================
  Name:           Glm-4.7-Flash
  Architecture:   deepseek2
  Parameters:     29.94B
  BPW:            4.68
  Quantization:   Q4_K_M
  Max Context:    198K
  Embedding:      2048
  Attn Heads:     20
  KV Heads:       1
  Layers:         47
  File Size:      16.32 GiB

  [MoE Architecture]
    Experts:      64
    Active:       4

  [Estimate for context: 8K]

  [KV Cache: 799.00 MiB @ 8K ctx, f16/f16]

============================================================
 OPTIMAL CONFIGURATION
============================================================

[✓ OPTIMAL] Offload: ✓ FULL
  RAM Required:  279.34 MiB (minimal, model on GPU)

  [VRAM Breakdown]
    Model weights:   16.32 GiB
    KV cache:        799.00 MiB
    Compute buffer:  1.31 GiB
    ─────────────────────────
    Total:           18.40 GiB

------------------------------------------------------------
 RECOMMENDED COMMAND
------------------------------------------------------------
  llama-server -hfr unsloth/GLM-4.7-Flash-GGUF -hff GLM-4.7-Flash-UD-Q4_K_XL.gguf -ngl 48 -c 8192
```
