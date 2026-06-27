/**
 * llama.cpp OABQ-1bit Quantization Plugin
 * 
 * Integration of Outlier-Aware Binary Quantization into llama.cpp.
 * This file defines the OABQ block type, dequantization kernels,
 * and matrix multiplication wrappers for llama.cpp's ggml backend.
 * 
 * Place in: llama.cpp/ggml/src/ggml-oabq.cpp
 * Register in: llama.cpp/ggml/src/ggml.c (ggml_init_quantization)
 * 
 * Author: Tomas Diaz <tomas@bsv.direct>
 * License: CC0 1.0 Universal
 */

#include "ggml.h"
#include "ggml-quants.h"
#include <cmath>
#include <cstring>

// ============================================================================
// OABQ Block Header (matches oabq_quantizer.py OABQGGUFEncoder format)
// ============================================================================

#define GGML_TYPE_OABQ_BINARY 1000  // Custom type ID (reserve in ggml.h)
#define GGML_TYPE_OABQ_PQ     1001  // Product Quantization for embeddings

struct oabq_binary_block {
    uint32_t num_weights;
    uint32_t group_size;
    uint32_t num_groups;
    uint32_t salient_count;
    uint8_t  compensation_mode;  // 0=naive, 1=error_aware

    // Variable-length data follows:
    // uint8_t  binary_weights[ceil(num_weights / 8)];
    // uint16_t scales[num_groups];           // FP16 per group
    // uint32_t salient_indices[salient_count];
    // uint8_t  salient_values[salient_count]; // FP8 (E4M3-ish)
};

struct oabq_pq_block {
    uint32_t num_vectors;
    uint32_t vector_dim;
    uint32_t num_subvectors;
    uint32_t codebook_size;
    // uint16_t codebooks[num_subvectors * codebook_size * subvec_dim];
    // uint8_t  codes[num_vectors * num_subvectors];
};

// ============================================================================
// Dequantization: OABQ Binary -> FP32
// ============================================================================

static inline float oabq_fp8_to_fp32(uint8_t val) {
    // E4M3-ish: val * (448.0 / 127.0)
    return (float)val * (448.0f / 127.0f);
}

static inline float oabq_dequant_binary(
    const uint8_t* binary_weights,
    const uint16_t* scales,
    const uint32_t* salient_indices,
    const uint8_t* salient_values,
    int row, int col, int K, int group_size, int num_groups, int salient_count
) {
    // Check if this weight is salient (linear search — naive but correct)
    int global_idx = row * K + col;
    for (int s = 0; s < salient_count; ++s) {
        if (salient_indices[s] == global_idx) {
            return oabq_fp8_to_fp32(salient_values[s]);
        }
    }

    // Binary weight
    int group = col / group_size;
    float scale = GGML_FP16_TO_FP32(scales[row * num_groups + group]);

    int bit_idx = global_idx;
    int byte_idx = bit_idx >> 3;
    int bit_in_byte = bit_idx & 7;
    uint8_t byte = binary_weights[byte_idx];
    int bit = (byte >> bit_in_byte) & 1;

    return scale * (2.0f * bit - 1.0f);
}

// ============================================================================
// ggml_compute_forward_oabq_mul_mat
// ============================================================================

static void ggml_compute_forward_oabq_mul_mat(
    const struct ggml_compute_params* params,
    struct ggml_tensor* dst
) {
    const struct ggml_tensor* src0 = dst->src[0];  // OABQ weights (M x K)
    const struct ggml_tensor* src1 = dst->src[1];  // Input x (K)

    const int64_t M = src0->ne[1];  // rows
    const int64_t K = src0->ne[0];  // cols

    // Parse OABQ block header from src0 data
    const uint8_t* data = (const uint8_t*)src0->data;

    uint32_t num_weights   = *(const uint32_t*)(data + 0);
    uint32_t group_size    = *(const uint32_t*)(data + 4);
    uint32_t num_groups    = *(const uint32_t*)(data + 8);
    uint32_t salient_count = *(const uint32_t*)(data + 12);
    uint8_t  comp_mode     = *(data + 16);
    (void)comp_mode;

    size_t header_size = 17;

    const uint8_t*  binary_weights = data + header_size;
    const uint16_t* scales       = (const uint16_t*)(binary_weights + ((num_weights + 7) >> 3));
    const uint32_t* salient_idx   = (const uint32_t*)((const uint8_t*)scales + num_groups * 2);
    const uint8_t*  salient_vals  = (const uint8_t*)salient_idx + salient_count * 4;

    const float* x = (const float*)src1->data;
    float* y = (float*)dst->data;

    // Parallelize over rows
    const int64_t i1 = params->ith;
    const int64_t i2 = params->nth;

    for (int64_t i = i1; i < M; i += i2) {
        float sum = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            float w = oabq_dequant_binary(
                binary_weights, scales, salient_idx, salient_vals,
                (int)i, (int)k, (int)K, (int)group_size, (int)num_groups, (int)salient_count
            );
            sum += x[k] * w;
        }
        y[i] = sum;
    }
}

// ============================================================================
// ggml_compute_forward_oabq_pq_lookup
// Product Quantization embedding lookup
// ============================================================================

static void ggml_compute_forward_oabq_pq_lookup(
    const struct ggml_compute_params* params,
    struct ggml_tensor* dst
) {
    const struct ggml_tensor* src0 = dst->src[0];  // PQ codebooks + codes
    const struct ggml_tensor* src1 = dst->src[1];  // Token indices (N)

    const uint8_t* data = (const uint8_t*)src0->data;
    uint32_t num_vectors     = *(const uint32_t*)(data + 0);
    uint32_t vector_dim      = *(const uint32_t*)(data + 4);
    uint32_t num_subvectors  = *(const uint32_t*)(data + 8);
    uint32_t codebook_size   = *(const uint32_t*)(data + 12);
    (void)num_vectors;

    size_t header_size = 16;

    const uint16_t* codebooks = (const uint16_t*)(data + header_size);
    const uint8_t*  codes      = (const uint8_t*)((const uint8_t*)codebooks + 
                                  num_subvectors * codebook_size * (vector_dim / num_subvectors) * 2);

    const int32_t* tokens = (const int32_t*)src1->data;
    const int64_t N = src1->ne[0];
    float* output = (float*)dst->data;

    int subvec_dim = vector_dim / num_subvectors;

    for (int64_t n = 0; n < N; ++n) {
        int32_t token = tokens[n];
        const uint8_t* token_codes = codes + token * num_subvectors;

        for (uint32_t s = 0; s < num_subvectors; ++s) {
            uint8_t code = token_codes[s];
            const uint16_t* cb = codebooks + s * codebook_size * subvec_dim + code * subvec_dim;

            for (int d = 0; d < subvec_dim; ++d) {
                output[n * vector_dim + s * subvec_dim + d] = GGML_FP16_TO_FP32(cb[d]);
            }
        }
    }
}

// ============================================================================
// Registration (add to ggml.c ggml_init_quantization)
// ============================================================================

/*
 * In ggml.c, add to ggml_init_quantization():
 * 
 * case GGML_TYPE_OABQ_BINARY:
 *     type_traits[i].blck_size = 1;  // per-weight
 *     type_traits[i].type_size = 1;  // variable, computed at runtime
 *     type_traits[i].is_quantized = true;
 *     break;
 * 
 * In ggml.c, add to ggml_compute_forward() switch:
 * 
 * case GGML_OP_MUL_MAT:
 *     if (src0->type == GGML_TYPE_OABQ_BINARY) {
 *         ggml_compute_forward_oabq_mul_mat(params, dst);
 *     } else {
 *         // existing path
 *     }
 *     break;
 */

// ============================================================================
// CUDA Kernel Registration (add to ggml-cuda.cu)
// ============================================================================

/*
 * In ggml-cuda.cu, add:
 * 
 * void ggml_cuda_op_oabq_mul_mat(...)
 * {
 *     // Wrap oabq_binary_gemv CUDA kernel from oabq_cuda_kernels.cu
 *     // Handle dequantization on GPU, keep weights in device memory
 * }
 * 
 * Register in ggml_cuda_compute_forward():
 * case GGML_OP_MUL_MAT:
 *     if (src0->type == GGML_TYPE_OABQ_BINARY) {
 *         ggml_cuda_op_oabq_mul_mat(...);
 *     }
 *     break;
 * */
