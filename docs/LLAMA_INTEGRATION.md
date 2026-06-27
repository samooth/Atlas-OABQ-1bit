# llama.cpp Integration Guide

## Overview

This guide explains how to integrate OABQ-1bit quantization into **llama.cpp**, enabling inference of OABQ-GGUF models through the standard llama.cpp API (`llama-cli`, `llama-server`, Python bindings).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    llama.cpp Inference                       │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ llama-cli   │  │ llama-server │  │ Python bindings     │  │
│  └──────┬──────┘  └──────┬───────┘  └──────────┬──────────┘  │
│         │                │                       │            │
│         └────────────────┴───────────────────────┘            │
│                          │                                    │
│                   ┌──────▼──────┐                             │
│                   │ llama_model │                             │
│                   │   (C API)   │                             │
│                   └──────┬──────┘                             │
│                          │                                    │
│         ┌────────────────┼────────────────┐                   │
│         ▼                ▼                ▼                   │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ ggml CPU    │  │ ggml CUDA    │  │ ggml Metal / Vulkan │  │
│  │ (reference) │  │ (GPU accel)  │  │ (Apple / AMD)       │  │
│  └─────────────┘  └──────┬───────┘  └─────────────────────┘  │
│                          │                                    │
│                   ┌──────▼──────┐                             │
│                   │ OABQ Plugin │ ←── NEW                    │
│                   │ (this dir)  │                             │
│                   └─────────────┘                             │
└─────────────────────────────────────────────────────────────┘
```

---

## File Placement

### Option A: Patch llama.cpp (recommended for production)

```bash
# 1. Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

# 2. Copy OABQ plugin
cp /path/to/llama_oabq_plugin.cpp ggml/src/ggml-oabq.cpp

# 3. Register in build system
# Add to ggml/src/CMakeLists.txt:
#   target_sources(ggml PRIVATE ggml-oabq.cpp)

# 4. Patch ggml.h to reserve type IDs
# In enum ggml_type, add:
#   GGML_TYPE_OABQ_BINARY = 1000,
#   GGML_TYPE_OABQ_PQ     = 1001,

# 5. Patch ggml.c to register compute functions
# In ggml_compute_forward() switch for GGML_OP_MUL_MAT:
#   if (src0->type == GGML_TYPE_OABQ_BINARY) {
#       ggml_compute_forward_oabq_mul_mat(params, dst);
#   }

# 6. Build
mkdir build && cd build
cmake .. -DLLAMA_CUDA=ON
make -j$(nproc)
```

### Option B: External Plugin (experimental)

Use llama.cpp's dynamic backend loading (if available in your version):

```bash
# Build as shared library
g++ -shared -fPIC ggml-oabq.cpp -o libggml-oabq.so \
    -I/path/to/llama.cpp/ggml/include

# Load at runtime
LLAMA_BACKEND_PATH=./libggml-oabq.so ./llama-cli -m model.oabq.gguf
```

---

## Model Conversion

### Step 1: Obtain base model

Download or convert your target model to standard GGUF (FP16):

```bash
# From HuggingFace
python convert_hf_to_gguf.py --outfile model-f16.gguf --outtype f16 model_dir/

# Or download pre-converted
wget https://huggingface.co/.../model-f16.gguf
```

### Step 2: Calibrate salience (optional but recommended)

```bash
# Generate calibration prompts
python -c "
import json
prompts = [
    {'text': 'The capital of France is Paris.'},
    {'text': 'def fibonacci(n): ...'},
    # ... 1000-5000 diverse prompts
]
with open('calibration.jsonl', 'w') as f:
    for p in prompts:
        f.write(json.dumps(p) + '\n')
"
```

### Step 3: Convert to OABQ-GGUF

```bash
python llama_oabq_quantize.py \
    --input model-f16.gguf \
    --output model-oabq.gguf \
    --calibration calibration.jsonl \
    --sparsity 0.92 \
    --group-size 128 \
    --compensation error_aware
```

**Output:**
```
Found 543 weight tensors
  token_embd.weight                  500.00 MB ->   12.50 MB (40.00x)
  output.weight                      500.00 MB ->   12.50 MB (40.00x)
  blk.0.attn_q.weight                 64.00 MB ->    7.50 MB ( 8.53x)
  blk.0.attn_k.weight                 16.00 MB ->    1.88 MB ( 8.53x)
  blk.0.attn_v.weight                 16.00 MB ->    1.88 MB ( 8.53x)
  blk.0.attn_o.weight                 64.00 MB ->   22.50 MB ( 2.84x)
  blk.0.ffn_gate.weight               32.00 MB ->    3.75 MB ( 8.53x)
  ...
  blk.39.ffn_down.weight              32.00 MB ->    3.75 MB ( 8.53x)

Overall compression: 12345.67 MB -> 2345.67 MB (5.26x)
```

### Step 4: Verify with llama.cpp

```bash
./llama-cli \
    -m model-oabq.gguf \
    -p "The theory of relativity states that" \
    -n 128 \
    --ctx-size 131072
```

---

## CUDA Acceleration

### Kernel Integration

The CUDA kernel from `oabq_cuda_kernels.cu` is integrated into llama.cpp's CUDA backend:

```cpp
// In ggml-cuda.cu, add:

#include "oabq_cuda_kernels.cu"  // or compile separately

void ggml_cuda_op_oabq_mul_mat(ggml_backend_cuda_context& ctx, ...) {
    // Dequantize on GPU, keep binary weights in device memory
    // Use oabq_binary_gemv kernel for matrix-vector multiplication
    // Handle KV cache in Q8_0 for long context
}
```

### Memory Layout on GPU

```
GPU Memory (RTX 4090, 24 GB):
┌────────────────────────────────────────┐
│ OABQ Model Weights      ~ 8.3 GB      │  ← Binary + FP8 salient
│ CUDA Context            ~ 0.5 GB      │
│ Activations (3B active) ~ 2.5 GB      │
│ KV Cache (262K, FP16)   ~ 5.0 GB      │  ← Q8_0 for 1M context
│ DeltaNet States         ~ 1.5 GB      │
│ Scratch / Overhead      ~ 1.2 GB      │
├────────────────────────────────────────┤
│ TOTAL                   ~ 19.0 GB     │
│ FREE                    ~  5.0 GB      │  ← Comfortable margin
└────────────────────────────────────────┘
```

---

## Performance Benchmarks

Run with llama.cpp's built-in benchmark:

```bash
# Perplexity
./llama-perplexity -m model-oabq.gguf -f wiki.test.raw -c 2048

# Token generation speed
./llama-bench -m model-oabq.gguf -p 512,1024,2048,4096,8192

# Long context stress test
./llama-cli -m model-oabq.gguf -c 1048576 -f 1M_token_file.txt
```

Expected results (Qwen-AgentWorld-35B-A3B on RTX 4090):

| Context | KV Format | Tok/s | VRAM | Status |
|---------|-----------|-------|------|--------|
| 4K      | FP16      | ~45   | 13 GB | Excellent |
| 32K     | FP16      | ~38   | 14 GB | Excellent |
| 128K    | FP16      | ~28   | 15 GB | Good |
| 262K    | FP16      | ~22   | 18 GB | Good |
| 524K    | Q8_0      | ~18   | 18 GB | Good |
| 1M      | Q8_0      | ~12   | 22 GB | Tight but viable |
| 1M      | Q4_0      | ~14   | 18 GB | Comfortable |

---

## Advanced: Custom Kernels

### Optimized OABQ GEMV (Shared Memory)

```cpp
// oabq_cuda_optimized.cu
// Uses shared memory for salient index lookup tables
// Vectorized loads for binary weights (uint4 = 128 bits)
// Warp-shuffle reduction

// Expected speedup: 2-3x over naive kernel
// Target: ~60% of cuBLAS FP16 performance
```

### MoE Router Optimization

```cpp
// Expert routing with FP16 router + binary expert dispatch
// Batch 9 experts per token, reuse dequantized scales
// Fuse router softmax + expert selection + GEMV
```

---

## Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| `GGML_TYPE_OABQ_BINARY undefined` | Type ID not registered | Patch ggml.h enum |
| `CUDA out of memory` | KV cache too large | Use `--kv-cache-type q8_0` or reduce context |
| `Perplexity > 2x baseline` | Salience masks too aggressive | Increase sparsity threshold (0.90 → 0.88) |
| `Slow inference on CPU` | No AVX-512 kernel | Use `--threads 16` or wait for optimized CPU kernel |
| `Model loads but outputs garbage` | GGUF version mismatch | Ensure OABQ_VERSION matches encoder/decoder |

---

## Roadmap

- [ ] AVX-512 CPU kernel for x86_64
- [ ] ARM NEON kernel for Apple Silicon / Raspberry Pi
- [ ] Metal Performance Shaders for macOS
- [ ] Vulkan compute shader for cross-platform
- [ ] Speculative decoding with OABQ draft model
- [ ] FlashAttention-3 integration for KV cache
- [ ] Multi-GPU tensor parallelism

---

## References

- llama.cpp: https://github.com/ggerganov/llama.cpp
- GGUF format: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
- OABQ-1bit Whitepaper: `OABQ-1bit_Whitepaper.md`
- CUDA Kernels: `oabq_cuda_kernels.cu`
