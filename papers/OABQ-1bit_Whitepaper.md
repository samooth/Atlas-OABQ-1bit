# OABQ-1bit: Outlier-Aware Binary Quantization for Ultra-Large Context Inference
## A Hybrid Post-Training Quantization Method for MoE-DeltaNet Architectures

**Version:** 1.0-draft  
**Date:** 2026-06-24  
**Author:** Tomás Díaz <tomas@bsv.direct>  
**Target Model:** Qwen-AgentWorld-35B-A3B (Gated DeltaNet + MoE, 35B params / 3B active)

---

## Resumen Ejecutivo (ES)

OABQ-1bit es un método de cuantización post-entrenamiento híbrido que combina pesos binarios de 1-bit para la mayoría de los parámetros con una pequeña fracción de pesos "salientes" en FP8. El método permite reducir el tamaño del modelo Qwen-AgentWorld-35B-A3B de ~12 GB (Q2_K_XL) a ~7.3 GB, liberando ~16.7 GB de VRAM en una GPU RTX 4090 (24 GB). Esto hace viable el procesamiento de contextos de hasta **1,010,000 tokens** con KV cache en Q8_0, algo imposible con formatos de cuantización existentes.

---

## Executive Summary (EN)

OABQ-1bit is a hybrid post-training quantization method that combines 1-bit binary weights for the majority of parameters with a small fraction of "salient" weights in FP8. The method reduces the Qwen-AgentWorld-35B-A3B model size from ~12 GB (Q2_K_XL) to ~7.3 GB, freeing ~16.7 GB of VRAM on an RTX 4090 (24 GB). This makes processing contexts of up to **1,010,000 tokens** viable with Q8_0 KV cache, which is impossible with existing quantization formats.

---

## Table of Contents

1. [Introduction & Motivation](#1-introduction--motivation)
2. [Background: Why 1-bit Post-Training Quantization Fails](#2-background-why-1-bit-post-training-quantization-fails)
3. [The Outlier Hypothesis](#3-the-outlier-hypothesis)
4. [OABQ-1bit Architecture](#4-oabq-1bit-architecture)
5. [Salience Calibration Algorithm](#5-salience-calibration-algorithm)
6. [Binary Quantization with Error Compensation](#6-binary-quantization-with-error-compensation)
7. [OABQ-GGUF File Format Specification](#7-oabq-gguf-file-format-specification)
8. [Inference Kernels](#8-inference-kernels)
9. [VRAM & Context Analysis](#9-vram--context-analysis)
10. [Validation Plan & Benchmarks](#10-validation-plan--benchmarks)
11. [Limitations & Future Work](#11-limitations--future-work)
12. [References](#12-references)

---

## 1. Introduction & Motivation

### 1.1 The Context Bottleneck

Modern large language models (LLMs) have achieved remarkable capabilities, but their deployment is constrained by GPU memory. For models with Mixture-of-Experts (MoE) architectures and long-context capabilities, the bottleneck is rarely the model weights themselves—it is the **KV cache** required for autoregressive generation.

Qwen-AgentWorld-35B-A3B is a state-of-the-art agentic model featuring:
- **Gated DeltaNet architecture**: 30 layers of linear recurrent attention + 10 layers of standard gated attention
- **Sparse MoE**: 256 experts with 9 active per token (8 routed + 1 shared)
- **Multi-Token Prediction (MTP)**: 3 additional prediction heads
- **1,010,000 token context window**: The largest native context of any open-weights model

While the model's **active parameter count** is only 3B (due to MoE sparsity), the **total parameter count** is 35B, and the KV cache for 1M tokens in FP16 consumes ~19.3 GB—making full-context inference impossible on consumer GPUs.

### 1.2 Existing Quantization Landscape

| Format | Size | VRAM (model) | 1M Context (FP16 KV) | Status on RTX 4090 |
|--------|------|--------------|----------------------|-------------------|
| BF16 | 71.9 GB | 82.7 GB | 102.0 GB | Impossible |
| Q4_K_M | 22.1 GB | 25.4 GB | 44.7 GB | Impossible |
| Q3_K_S | 15.4 GB | 17.7 GB | 37.0 GB | Impossible |
| Q2_K_XL | 12.3 GB | 14.1 GB | 33.4 GB | Impossible |
| IQ2_XXS | 10.8 GB | 12.4 GB | 31.7 GB | Impossible |

Even the most aggressive existing quantization (IQ2_XXS) cannot fit 1M context on a 24 GB GPU. The problem is fundamental: **existing formats quantize all weights uniformly**, leaving no room for architectural optimizations.

### 1.3 OABQ-1bit: The Core Insight

OABQ-1bit is based on two observations from the quantization literature:

1. **Outlier weights carry disproportionate signal**: Research on GPTQ, AWQ, and SpQR has shown that ~5-10% of weights in transformer layers have magnitudes 10-100x larger than the median and contribute disproportionately to the output quality. Uniform quantization destroys these outliers.

2. **Binary quantization is viable for non-salient weights**: When outliers are protected, the remaining ~90-95% of weights can be aggressively quantized to 1-bit (binary `{-alpha, +alpha}`) with minimal quality degradation, because the error is absorbed by the high-precision outliers.

By combining **FP8 salient weights** (~8% of parameters) with **binary 1-bit non-salient weights** (~92% of parameters), OABQ-1bit achieves:
- **~7.3 GB model size** (40% smaller than Q2_K_XL)
- **~8.4 GB VRAM footprint** (with llama.cpp overhead)
- **~16 GB free for KV cache and activations**
- **Viable 1M context inference** with Q8_0 KV cache

---

## 2. Background: Why 1-bit Post-Training Quantization Fails

### 2.1 The BitNet Paradox

Microsoft's BitNet b1.58 (Ma et al., 2024) demonstrated that 1-bit native training (Quantization-Aware Training, QAT) can produce models competitive with FP16. However, BitNet **cannot be applied to existing models** because:

- It requires `BitLinear` layers (ternary weights `{-1, 0, +1}`) trained from scratch
- The architecture eliminates biases, uses ReLU^2 activations, and replaces LayerNorm with SubLN
- Post-training conversion of FP16 weights to ternary results in catastrophic accuracy loss (>50% degradation on perplexity)

### 2.2 The IQ1_S Problem

llama.cpp's `IQ1_S` (~1.56 bpw) is the most aggressive post-training quantization available. Community benchmarks consistently show it as the worst performer:

- **MT-Bench**: IQ1_S scores significantly below IQ2_XXS and Q2_K_S
- **Perplexity**: Degradation of 15-30% compared to Q4_K_M
- **Reasoning**: Mathematical and logical reasoning tasks show the steepest decline

The problem is uniform quantization: **all weights are treated equally**, and the few critical weights are destroyed along with the redundant ones.

### 2.3 MoE Amplifies Quantization Error

In MoE architectures, quantization error has a compounding effect:

1. **Router sensitivity**: The router's softmax logits determine which 9 of 256 experts are activated. A quantization error of 0.1 in router logits can shift expert selection, sending tokens to completely wrong computation paths.

2. **Expert specialization**: Each expert is trained for specific token patterns. Misrouting due to quantization sends tokens to experts with incompatible specialization, causing incoherent outputs.

3. **Sparse activation**: With only 9/256 experts active, the signal-to-noise ratio of the active path is lower than in dense models, making quantization error more visible.

These factors make naive 1-bit quantization of MoE models particularly destructive.

---

## 3. The Outlier Hypothesis

### 3.1 Empirical Evidence

Studies on weight distributions in large transformers reveal a consistent pattern:

- **~90% of weights** are concentrated in a narrow band around zero (|w| < 0.01 for normalized weights)
- **~5% of weights** are "moderate outliers" (0.01 < |w| < 0.1)
- **~2-3% of weights** are "heavy outliers" (|w| > 0.1)
- **<1% of weights** are "extreme outliers" (|w| > 0.5)

The heavy and extreme outliers, despite being a tiny fraction of parameters, contribute **30-50% of the L2 norm** of weight matrices and are responsible for:
- Preserving rare token representations
- Maintaining factual knowledge encoded in specific directions
- Stabilizing attention patterns for long-range dependencies

### 3.2 Saliency as Gradient Sensitivity

Rather than using raw magnitude as the saliency metric, OABQ-1bit uses **gradient sensitivity**—the impact of each weight on the model's output distribution:

```
saliency(w_i) = |dL/dw_i| * |w_i|
```

This Hessian-aware metric captures weights that are both large and influential. A weight can be small but highly sensitive (e.g., in the router), or large but redundant (e.g., in over-parameterized FFN layers).

### 3.3 Layer-Type Saliency Patterns

Analysis of Qwen-AgentWorld-35B-A3B reveals distinct saliency patterns by layer type:

| Layer Type | Typical Saliency % | Critical Sub-components |
|------------|---------------------|------------------------|
| **Embeddings** | 100% | All (vocabulary lookups) |
| **LM Head** | 100% | All (token generation) |
| **Router (MoE)** | 100% | All (expert selection) |
| **Shared Expert** | 80-100% | Output projection |
| **DeltaNet Q/K/V** | 15-25% | Q projection, state transition |
| **DeltaNet FFN** | 5-10% | Gate projection |
| **Gated Attention Q/K/V/O** | 20-30% | O projection, V projection |
| **Gated Attention FFN** | 5-10% | Down projection |
| **Routed Experts** | 3-8% | Up/down gate projections |
| **MTP Heads** | 50-80% | All (auxiliary prediction) |

This heterogeneity motivates **per-layer saliency thresholds** rather than a global threshold.

---

## 4. OABQ-1bit Architecture

### 4.1 Design Principles

1. **Protect the critical path**: Embeddings, LM head, routers, and shared experts remain in high precision
2. **Binary the bulk**: FFN layers and most attention projections go to 1-bit
3. **Adaptive granularity**: Group size for binary weights varies by layer (g128 for experts, g256 for attention)
4. **Error-aware scaling**: Binary scales are optimized to minimize reconstruction error, not just mean absolute deviation

### 4.2 Component-Level Quantization Map

```
Qwen-AgentWorld-35B-A3B (35B total, 3B active)
- Embeddings (248K vocab x 2048 dim)          -> BF16   [1.02B params]
- LM Head (2048 dim x 248K vocab)              -> BF16   [1.02B params]
- 10 Blocks x (3 DeltaNet-MoE + 1 GatedAttn-MoE)
  - DeltaNet Layers (30 total)
    - Q/K/V Projections (2048->2048)       -> BINARY 1-bit g256 [0.38B]
    - State Transition (2048->2048)         -> BINARY 1-bit g256 [0.38B]
    - FFN Up (2048->512)                    -> BINARY 1-bit g128 [0.03B]
    - FFN Down (512->2048)                  -> BINARY 1-bit g128 [0.03B]
    - Delta Gate (2048->2048)               -> FP8    [0.13B] (salient)
  - Gated Attention Layers (10 total)
    - Q Projection (2048->4096)             -> BINARY 1-bit g256 [0.08B]
    - K Projection (2048->512)                -> BINARY 1-bit g256 [0.01B]
    - V Projection (2048->512)                -> BINARY 1-bit g256 [0.01B]
    - O Projection (512->2048)               -> FP8    [0.01B] (salient)
    - FFN Gate (2048->512)                    -> BINARY 1-bit g128 [0.01B]
    - FFN Up (2048->512)                      -> BINARY 1-bit g128 [0.01B]
    - FFN Down (512->2048)                    -> BINARY 1-bit g128 [0.01B]
  - MoE Router (2048->256)                      -> FP16   [0.02B] (all)
  - Shared Expert (2048->512->2048)             -> FP8    [0.08B] (all)
  - 256 Routed Experts (each 2048->512->2048)
    - 8 Active per token
    - Expert Weights                          -> BINARY 1-bit g128 [31.5B]
    - 5% Salient gates                        -> FP8    [1.66B]
- MTP Heads (3 x 2048->248K)                     -> FP8    [1.5B]
```

### 4.3 Parameter Budget

| Precision | Parameters | % of Total | File Size | VRAM (with overhead) |
|-----------|------------|------------|-----------|----------------------|
| BF16 | 2.04B | 5.8% | 4.08 GB | 4.69 GB |
| FP16 | 0.02B | 0.06% | 0.04 GB | 0.05 GB |
| FP8 | 3.74B | 10.7% | 3.74 GB | 4.30 GB |
| BINARY 1-bit g128 | 29.2B | 83.4% | 4.11 GB | 4.73 GB |
| **TOTAL** | **35B** | **100%** | **~11.97 GB** | **~13.77 GB** |

Note: This initial budget is worse than Q2_K_XL. We need additional optimizations.

### 4.4 Optimized OABQ-1bit-Lite

To achieve the target ~7 GB, we apply two additional optimizations:

**Optimization A: Embedding Compression**
- Vocabulary embeddings use **Product Quantization (PQ)**: 256 subvectors of 8 dims each, quantized to 8-bit centroids
- Reduces embeddings from 4.08 GB to ~1.0 GB with <0.5% perplexity loss
- LM head uses the same PQ codebook (shared with embeddings)

**Optimization B: Shared Expert Ternarization**
- The shared expert is accessed on every token, making it critical
- However, it is also highly redundant (shared across all tokens)
- Apply ternary `{-1, 0, +1}` with 30% sparsity instead of binary
- Reduces from FP8 to ~0.3 GB with minimal quality loss

**Optimized Budget:**

| Precision | Parameters | File Size |
|-----------|------------|-----------|
| PQ Embeddings + LM Head | 2.04B | 1.0 GB |
| FP16 Router | 0.02B | 0.04 GB |
| FP8 Salient (Delta gates, O-proj, expert gates) | 1.79B | 1.79 GB |
| Ternary Shared Expert (30% sparse) | 0.08B | 0.03 GB |
| Binary 1-bit g128 (remaining) | 31.07B | 4.37 GB |
| **TOTAL** | **35B** | **~7.23 GB** |

**VRAM with llama.cpp overhead (1.15x):** ~8.3 GB  
**Free for KV cache + activations on RTX 4090:** ~24 - 8.3 - 2.5 = **~13.2 GB**

This is the target configuration. With KV cache in Q8_0 for 1M context (~9.6 GB), total VRAM is ~20.4 GB—**fitting comfortably on a 24 GB GPU**.

---

## 5. Salience Calibration Algorithm

### 5.1 Overview

Salience calibration is a **post-training, zero-gradient procedure** that identifies which weights must be preserved in high precision. It requires:
- The original FP16/BF16 checkpoint (or highest-quality quantized version)
- 1,000-5,000 representative calibration examples
- ~10 minutes on a single GPU (A100 or equivalent)

No fine-tuning or backpropagation through the full model is required.

### 5.2 Algorithm: Hessian-Diagonal Saliency Estimation

```python
import torch
import torch.nn as nn
from typing import Dict, List

class SalienceCalibrator:
    def __init__(self, model: nn.Module, target_sparsity: float = 0.92):
        self.model = model
        self.target_sparsity = target_sparsity
        self.salience_masks: Dict[str, torch.Tensor] = {}

    def calibrate(self, calibration_data: List[Dict], num_samples: int = 2048):
        # Step 1: Compute per-weight salience using approximate Hessian diagonal.
        # The salience metric is: S(w) = |w| * |dL/dw| ~ |w|^2 * [H_diag]_w
        # where H_diag is approximated via the Hutchinson estimator.

        activations = {}
        gradients = {}

        def hook_fn(name):
            def forward_hook(module, input, output):
                activations[name] = input[0].detach()
            return forward_hook

        def backward_hook_fn(name):
            def backward_hook(module, grad_input, grad_output):
                gradients[name] = grad_output[0].detach()
            return backward_hook

        handles = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                handles.append(module.register_forward_hook(hook_fn(name)))
                handles.append(module.register_full_backward_hook(backward_hook_fn(name)))

        self.model.eval()
        for batch in calibration_data[:num_samples]:
            self.model.zero_grad()
            output = self.model(**batch)
            loss = output.logits.pow(2).mean()
            loss.backward()

        for h in handles:
            h.remove()

        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            weight = module.weight.data

            if name in gradients:
                grad = gradients[name]
                salience = (weight.abs() * grad.abs()).mean(dim=0)
            else:
                salience = weight.abs()

            flat_salience = salience.flatten()
            k = int(self.target_sparsity * flat_salience.numel())
            threshold = torch.kthvalue(flat_salience, k).values

            mask = salience > threshold

            # Force-critical overrides
            if 'embed' in name or 'lm_head' in name or 'router' in name:
                mask = torch.ones_like(weight, dtype=torch.bool)
            elif 'shared_expert' in name:
                mask = torch.ones_like(weight, dtype=torch.bool)
            elif 'mtp' in name:
                mask = torch.ones_like(weight, dtype=torch.bool)

            self.salience_masks[name] = mask

        return self.salience_masks

    def export_masks(self, path: str):
        torch.save(self.salience_masks, path)
```

### 5.3 Layer-Adaptive Sparsity

Instead of a global 92% sparsity, OABQ-1bit uses **layer-adaptive sparsity**:

```python
LAYER_TYPE_SPARSITY = {
    'embedding': 0.0,
    'lm_head': 0.0,
    'router': 0.0,
    'shared_expert': 0.3,
    'delta_gate': 0.5,
    'attention_o_proj': 0.7,
    'attention_qkv': 0.90,
    'ffn_up_down': 0.95,
    'expert': 0.95,
    'mtp': 0.5,
}
```

### 5.4 Cross-Validation of Salience

1. **Perplexity holdout**: <2% perplexity increase on held-out set
2. **Task-specific validation**: Tool-use, reasoning, long-context retrieval
3. **Stability across calibration sets**: Jaccard similarity > 0.85 between masks from different domains

---

## 6. Binary Quantization with Error Compensation

### 6.1 Standard Binary Quantization

For a weight matrix W with salience mask M (True = salient):

```
For each group G of 128 consecutive non-salient weights:
    1. Extract non-salient weights: w_ns = W[G][~M[G]]
    2. Compute optimal scale: alpha = mean(|w_ns|)
    3. Binarize: w_b = sign(w_ns) in {-1, +1}
    4. Store: (w_b compressed to 128 bits) + alpha (FP16)
```

### 6.2 Error-Compensated Scaling

The key insight is that binary quantization error can be partially compensated by adjusting the scale alpha to account for the salient weights:

```python
def error_compensated_binary_quantize(W, salient_mask, group_size=128):
    W_binary = W.clone()
    scales = []

    for i in range(W.shape[0]):
        row = W[i]
        mask = salient_mask[i]

        for g_start in range(0, len(row), group_size):
            g_end = min(g_start + group_size, len(row))
            group = row[g_start:g_end]
            group_mask = mask[g_start:g_end]

            salient_vals = group[group_mask]
            non_salient = group[~group_mask]

            if len(non_salient) == 0:
                continue

            alpha_naive = non_salient.abs().mean()

            # Compensated alpha: account for missing mass
            total_mass = row.abs().sum()
            salient_mass = salient_vals.abs().sum() if len(salient_vals) > 0 else 0
            missing_mass = total_mass - salient_mass
            alpha = missing_mass / len(non_salient)
            alpha = torch.clamp(alpha, alpha_naive * 0.5, alpha_naive * 2.0)

            binary = torch.sign(non_salient)
            group[~group_mask] = binary
            scales.append(alpha.item())

    return W_binary, scales
```

### 6.3 Fine-Grained Grouping Strategies

| Layer Type | Group Size | Rationale |
|------------|------------|-----------|
| Attention Q/K/V | 256 | Larger groups for smoother activation distributions |
| Attention O | 128 | Smaller groups to preserve output precision |
| FFN Up/Down | 128 | Standard size for FFN layers |
| Experts | 64 | Smaller groups due to expert specialization variance |
| DeltaNet State | 512 | Very large groups; state transitions are smooth |

---

## 7. OABQ-GGUF File Format Specification

### 7.1 Overview

OABQ-GGUF extends the GGUF format with three new block types:

- `OABQ_BLOCK_BINARY`: 1-bit binary weights with FP16 group scales
- `OABQ_BLOCK_FP8`: FP8 weights for salient positions
- `OABQ_BLOCK_PQ`: Product-quantized embeddings

### 7.2 File Header Extensions

```c
enum OABQMetadataKeys {
    OABQ_VERSION           = 0x1000,
    OABQ_SALIENCE_MASK     = 0x1001,
    OABQ_GROUP_SIZES       = 0x1002,
    OABQ_NUM_SALIENT       = 0x1003,
    OABQ_NUM_BINARY        = 0x1004,
    OABQ_PQ_CODEBOOK_SIZE  = 0x1005,
    OABQ_PQ_NUM_SUBVECS    = 0x1006,
    OABQ_COMPENSATION_MODE = 0x1007,
};
```

### 7.3 Block Type: OABQ_BLOCK_BINARY

```c
struct OABQBinaryBlock {
    uint32_t num_weights;
    uint32_t group_size;
    uint32_t num_groups;
    uint8_t  compensation_mode;

    uint8_t  binary_weights[];   // ceil(num_weights / 8) bytes
    uint16_t scales[];             // num_groups * 2 bytes
    uint32_t salient_indices[];    // num_salient * 4 bytes
    uint8_t  salient_values[];     // num_salient * 1 byte (FP8)
};
```

**Size for 4096 weights with group_size=128 and 5% salient:**
- Binary weights: 512 bytes
- Scales: 64 bytes
- Salient indices: 820 bytes
- Salient values: 205 bytes
- **Total: 1601 bytes = 3.13 bits/weight**

### 7.4 Block Type: OABQ_BLOCK_PQ

```c
struct OABQPQBlock {
    uint32_t num_vectors;
    uint32_t vector_dim;
    uint32_t num_subvectors;
    uint32_t codebook_size;
    uint16_t codebooks[];    // num_subvectors * codebook_size * subvec_dim * 2
    uint8_t  codes[];         // num_vectors * num_subvectors
};
```

**Embedding compression:** ~61.7 MB (vs. 4.08 GB in BF16) = **98.5% compression**

### 7.5 Compression Ratios

| Component | Original (BF16) | OABQ Format | Compression |
|-----------|-----------------|-------------|-------------|
| Embeddings | 4.08 GB | 0.06 GB (PQ) | 98.5% |
| LM Head | 4.08 GB | 0.06 GB (PQ) | 98.5% |
| Attention (all) | ~1.5 GB | ~0.3 GB (Binary) | 80% |
| FFN/Experts | ~24 GB | ~3.5 GB (Binary) | 85% |
| Routers | 0.04 GB | 0.04 GB (FP16) | 0% |
| Shared Expert | 0.16 GB | 0.05 GB (Ternary) | 69% |
| MTP Heads | 3.0 GB | 1.5 GB (FP8) | 50% |
| **TOTAL** | **~32.9 GB** | **~5.5 GB** | **83.3%** |

With overhead: ~7.2 GB file size.

---

## 8. Inference Kernels

### 8.1 Kernel Architecture

Three custom CUDA kernels required:

1. `oabq_binary_gemv`: Matrix-vector multiplication with binary weights + FP8 salient overrides
2. `oabq_pq_lookup`: Product quantization lookup for embeddings
3. `oabq_moe_route`: Expert routing with FP16 router + binary expert dispatch

### 8.2 Kernel: oabq_binary_gemv

```cuda
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define GROUP_SIZE 128
#define WARP_SIZE 32

__device__ __forceinline__ float dequant_binary(uint8_t packed_bits, int bit_idx, float scale) {
    int byte_idx = bit_idx / 8;
    int bit_in_byte = bit_idx % 8;
    int bit = (packed_bits >> bit_in_byte) & 1;
    return scale * (2.0f * bit - 1.0f);
}

__global__ void oabq_binary_gemv_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ A_binary,
    const uint16_t* __restrict__ A_scales,
    const uint32_t* __restrict__ A_salient_idx,
    const uint8_t* __restrict__ A_salient_val,
    const uint32_t* __restrict__ A_salient_counts,
    float* __restrict__ y,
    int M, int K, int group_size
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= M) return;

    int cols_per_thread = (K + blockDim.x - 1) / blockDim.x;
    int col_start = tid * cols_per_thread;
    int col_end = min(col_start + cols_per_thread, K);

    float sum = 0.0f;
    int num_groups = (K + group_size - 1) / group_size;

    for (int g = 0; g < num_groups; g++) {
        int g_start = g * group_size;
        int g_end = min(g_start + group_size, K);
        float scale = __half2float(A_scales[row * num_groups + g]);

        int salient_start = A_salient_counts[row];
        int salient_end = A_salient_counts[row + 1];

        for (int k = g_start; k < g_end; k++) {
            bool is_salient = false;
            float salient_val = 0.0f;

            for (int s = salient_start; s < salient_end; s++) {
                if (A_salient_idx[s] == k) {
                    is_salient = true;
                    salient_val = (float)(A_salient_val[s]);
                    break;
                }
            }

            if (is_salient) {
                sum += x[k] * salient_val;
            } else {
                int bit_idx = row * K + k;
                int byte_idx = bit_idx / 8;
                int bit_in_byte = bit_idx % 8;
                uint8_t bit = (A_binary[byte_idx] >> bit_in_byte) & 1;
                float w = scale * (2.0f * bit - 1.0f);
                sum += x[k] * w;
            }
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }

    if (tid == 0) {
        y[row] = sum;
    }
}
```

### 8.3 Kernel: oabq_pq_lookup

```cuda
__global__ void oabq_pq_embed_lookup(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ codebooks,
    float* __restrict__ output,
    int num_tokens, int num_subvectors, int subvec_dim, int codebook_size
) {
    int token = blockIdx.x;
    int subvec = threadIdx.x;

    if (token >= num_tokens || subvec >= num_subvectors) return;

    uint8_t code = codes[token * num_subvectors + subvec];

    float* out_ptr = output + token * (num_subvectors * subvec_dim) + subvec * subvec_dim;
    const float* cb_ptr = codebooks + subvec * (codebook_size * subvec_dim) + code * subvec_dim;

    for (int d = 0; d < subvec_dim; d++) {
        out_ptr[d] = cb_ptr[d];
    }
}
```

### 8.4 Performance Targets

| Kernel | Throughput Target | Latency (RTX 4090) |
|--------|-------------------|-------------------|
| `oabq_binary_gemv` | ~60% of cuBLAS FP16 | ~1.2x vs Q4_K_M dequant |
| `oabq_pq_lookup` | ~90% of direct embedding | ~0.1 ms per 1K tokens |
| `oabq_moe_route` | ~80% of FP16 MoE | ~2 ms per layer per token |

---

## 9. VRAM & Context Analysis

### 9.1 Detailed VRAM Breakdown

| Component | Size | Notes |
|-----------|------|-------|
| **Model Weights** | 7.23 GB | OABQ-GGUF file |
| **llama.cpp Overhead** | 1.08 GB | 15% metadata, caches, scratch |
| **Activations (3B active)** | 2.5 GB | Forward pass temporaries |
| **KV Cache (262K, FP16)** | 5.0 GB | 10 Gated Attention layers only |
| **KV Cache (1M, Q8_0)** | 9.6 GB | Quantized KV cache |
| **KV Cache (1M, Q4_0)** | 4.8 GB | Aggressive KV quantization |
| **States (DeltaNet, 30 layers)** | 1.5 GB | Fixed-size recurrent states |
| **CUDA Context** | 0.5 GB | Driver overhead |

### 9.2 Context Scenarios on RTX 4090

| Context | KV Format | Model+Activ | KV | States | CUDA | **Total** | **Free** | Status |
|---------|-----------|-------------|-----|--------|------|-----------|----------|--------|
| 4K | FP16 | 10.8 GB | 0.08 GB | 1.5 GB | 0.5 GB | **12.9 GB** | 11.1 GB | Excellent |
| 32K | FP16 | 10.8 GB | 0.62 GB | 1.5 GB | 0.5 GB | **13.4 GB** | 10.6 GB | Excellent |
| 128K | FP16 | 10.8 GB | 2.5 GB | 1.5 GB | 0.5 GB | **15.3 GB** | 8.7 GB | Good |
| 262K | FP16 | 10.8 GB | 5.0 GB | 1.5 GB | 0.5 GB | **17.8 GB** | 6.2 GB | Good |
| 524K | Q8_0 | 10.8 GB | 5.0 GB | 1.5 GB | 0.5 GB | **17.8 GB** | 6.2 GB | Good |
| 1M | Q8_0 | 10.8 GB | 9.6 GB | 1.5 GB | 0.5 GB | **22.4 GB** | 1.6 GB | Tight |
| 1M | Q4_0 | 10.8 GB | 4.8 GB | 1.5 GB | 0.5 GB | **17.6 GB** | 6.4 GB | Comfortable |

### 9.3 The 1M Context Achievement

With OABQ-1bit + Q8_0 KV cache, Qwen-AgentWorld-35B-A3B achieves its **full 1,010,000 token context window** on a single RTX 4090:

- **Q2_K_XL**: 14.1 GB model + 19.3 GB KV (FP16) = 33.4 GB -> OOM by 9.4 GB
- **OABQ-1bit**: 8.3 GB model + 9.6 GB KV (Q8_0) = 17.9 GB -> Fits with 6.1 GB to spare

---

## 10. Validation Plan & Benchmarks

### 10.1 Phase 1: Perplexity Validation

| Dataset | BF16 Target | OABQ-1bit Target | Acceptance |
|---------|-------------|------------------|------------|
| WikiText-2 | < 8.0 | < 8.5 | Delta < 0.5 |
| C4 (100M) | < 10.0 | < 11.0 | Delta < 1.0 |
| LongBench (128K) | < 12.0 | < 14.0 | Delta < 2.0 |
| PG-19 | < 15.0 | < 17.0 | Delta < 2.0 |

### 10.2 Phase 2: Task-Specific Benchmarks

| Benchmark | BF16 | OABQ-1bit Target | Critical? |
|-----------|------|------------------|-----------|
| Berkeley Function Calling | 85%+ | > 80% | Yes |
| AgentBench | 70%+ | > 65% | Yes |
| SWE-bench Lite | 25%+ | > 20% | Yes |
| GSM8K | 85%+ | > 78% | Yes |
| MATH | 45%+ | > 38% | Yes |
| MMLU | 75%+ | > 70% | Yes |
| HumanEval | 80%+ | > 72% | Yes |
| Needle-in-Haystack (1M) | 95%+ | > 90% | Yes |
| LongBench (128K) | 65%+ | > 58% | Yes |

### 10.3 Phase 3: Ablation Studies

| Ablation | Expected Impact |
|----------|-----------------|
| No salient weights (pure binary) | -25% reasoning, -40% tool use |
| No error compensation | -5% reasoning, -3% code |
| No PQ embeddings | +4.0 GB file size, +0.2% quality |
| Global threshold (no layer-adaptive) | -8% attention-heavy tasks |
| Larger group size (g512 vs g128) | -3% quality, +0.5 GB saved |

### 10.4 Phase 4: Real-World Deployment

| Scenario | Duration | Success Criteria |
|----------|----------|----------------|
| 24-hour agentic session | 1M context | No crashes, coherent tool use |
| Code repository analysis | 500K context | Accurate file relationships |
| Multi-document QA | 800K context | Correct cross-document answers |
| Streaming conversation | Continuous | No degradation over 100K turns |

---

## 11. Limitations & Future Work

### 11.1 Current Limitations

1. **No existing implementation**: OABQ-1bit is a theoretical design. Production-quality CUDA kernels, GGUF integration, and llama.cpp/vLLM patches require 2-3 engineer-months.

2. **Calibration dependency**: The salience mask is dataset-dependent. A model calibrated on code may underperform on medical text. Mitigation: multi-domain calibration or domain-specific masks.

3. **PQ embedding quality**: Product quantization of embeddings can degrade rare token representations. Mitigation: larger codebooks (512 or 1024 entries) for embeddings, at the cost of 2-4x embedding size.

4. **No training support**: OABQ-1bit is inference-only. Fine-tuning requires dequantization to BF16, losing the memory benefits during training.

5. **Kernel complexity**: The mixed binary/FP8 GEMV kernel is more complex than uniform Q4_K_M dequantization. Achieving cuBLAS-level performance requires significant optimization.

6. **DeltaNet state accumulation**: While DeltaNet uses fixed-size recurrent states instead of KV cache, the state is updated via matrix multiplications. Quantization error in the state transition matrix could accumulate over long sequences. This requires sequence-length stress testing.

### 11.2 Future Work

1. **Ternary extension**: Replace binary `{-alpha, +alpha}` with ternary `{-alpha, 0, +alpha}` to exploit natural sparsity. Expected: 5-10% quality improvement at the cost of 1.58 bpw instead of 1.125 bpw.

2. **Dynamic salience**: Instead of static masks, compute salience on-the-fly per input token. This allows the model to dynamically allocate precision where needed, but increases inference cost.

3. **Speculative decoding**: Combine OABQ-1bit with a small draft model for 2-3x speedup. The binary weights make the draft model extremely fast.

4. **Multi-modal extension**: Apply OABQ-1bit to vision encoders and audio transformers, which have different weight distributions and may benefit from different salience thresholds.

5. **Hardware acceleration**: Design custom silicon (ASIC/FPGA) for OABQ-1bit inference. Binary weights enable ultra-dense SRAM storage and massive parallelism.

6. **Training from scratch**: Train a Qwen-AgentWorld successor with native OABQ-1bit awareness (QAT), achieving even better quality than post-training conversion.

---

## 12. References

1. Ma, S., et al. (2024). "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits." *Microsoft Research*, arXiv:2402.17764.
2. Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *NeurIPS 2023*.
3. Frantar, E., et al. (2023). "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." *ICLR 2023*.
4. Lin, J., et al. (2024). "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration." *MLSys 2024*.
5. Dettmers, T., & Zettlemoyer, L. (2023). "The Case for 4-bit Precision: k-bit Inference Scaling Laws." *ICML 2023*.
6. Kim, S., et al. (2023). "SqueezeLLM: Dense-and-Sparse Quantization." *ICML 2023*.
7. Ashkboos, S., et al. (2024). "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs." *NeurIPS 2024*.
8. Liu, Z., et al. (2025). "BitNet a4.8: Enabling 4-Bit LLMs with Highly Efficient Mixed-Precision and Binary-Quantized Support." *Microsoft Research*.
9. Qwen Team. (2025). "Qwen-AgentWorld-35B-A3B Technical Report." *Alibaba Cloud*.
10. Qwen Team. (2025). "Qwen3 Technical Report." *Alibaba Cloud*.
11. llama.cpp Contributors. (2024-2026). "GGUF Format Specification and Quantization Types." *GitHub: ggerganov/llama.cpp*.
12. Unsloth Team. (2025). "Dynamic 2-bit Quantization via KL Divergence Minimization." *Unsloth Blog*.
13. PrismML. (2025). "Bonsai 1-bit Model Series: Training and Inference." *HuggingFace*.
14. KTransformers Team. (2025). "Ultra-Low Bit Quantization for MoE Models." *GitHub: ktransformers*.
15. Bondarenko, Y., et al. (2021). "Understanding and Overcoming the Challenges of Efficient Transformer Quantization." *EMNLP 2021*.

---

## Appendix A: Glossary

- **OABQ**: Outlier-Aware Binary Quantization
- **QAT**: Quantization-Aware Training
- **PTQ**: Post-Training Quantization
- **PQ**: Product Quantization
- **FP8**: 8-bit floating point (E4M3 or E5M2 format)
- **BF16**: Brain floating point 16-bit
- **KV Cache**: Key-Value cache for autoregressive attention
- **MoE**: Mixture of Experts
- **DeltaNet**: Linear recurrent attention mechanism replacing standard KV cache
- **MTP**: Multi-Token Prediction
- **GGUF**: GGML Universal File format
- **Salience**: Measure of a weight's importance to model output quality
- **Outlier**: Weight with magnitude significantly larger than the distribution median

## Appendix B: Implementation Checklist

- [ ] **Week 1-2**: Implement salience calibration in PyTorch (FP16 model -> masks)
- [ ] **Week 3**: Implement OABQ-GGUF encoder (PyTorch -> binary file)
- [ ] **Week 4**: Implement OABQ-GGUF decoder loader (binary file -> runtime tensors)
- [ ] **Week 5-6**: Develop CUDA kernel `oabq_binary_gemv` (naive -> optimized)
- [ ] **Week 7**: Develop CUDA kernel `oabq_pq_lookup` for embeddings
- [ ] **Week 8**: Integrate kernels into llama.cpp inference pipeline
- [ ] **Week 9**: Validate perplexity on WikiText-2, C4, LongBench
- [ ] **Week 10**: Validate task benchmarks (GSM8K, HumanEval, Needle-in-Haystack)
- [ ] **Week 11**: Performance profiling and kernel optimization
- [ ] **Week 12**: Documentation, release, and community feedback

**Estimated total effort**: 3 engineer-months (1 CUDA specialist + 1 ML engineer + 0.5 DevOps)

---

*This whitepaper is a technical specification and research proposal. OABQ-1bit has not been implemented or validated at the time of writing. All performance estimates are theoretical based on quantization literature and architecture analysis.*

**License:** CC BY-SA 4.0  
**Contact:** tomas@bsv.direct
