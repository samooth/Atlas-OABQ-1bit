/**
 * OABQ-1bit Product Quantization (PQ) CUDA Kernel v0.1
 * Embedding lookup via subvector codebook quantization.
 * 
 * Reduces embeddings from BF16 (4GB for 248K vocab x 2048 dim)
 * to ~60MB (256 subvectors x 8 dims x 256 centroids x 1 byte).
 * 
 * Compile: nvcc -O3 -arch=sm_89 oabq_pq_cuda.cu
 * 
 * Author: Tomas Diaz <tomas@bsv.direct>
 * License: CC0 1.0 Universal
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// PQ Parameters (tuned for Qwen-AgentWorld-35B-A3B embeddings)
// ============================================================================

#define PQ_NUM_SUBVECTORS   256     // 2048 dim / 8 dims per subvector
#define PQ_SUBVEC_DIM       8       // Dimensions per subvector
#define PQ_CODEBOOK_SIZE    256     // Centroids per subvector (8-bit codes)
#define PQ_MAX_VOCAB        248000  // Vocabulary size

// ============================================================================
// Kernel: PQ Embedding Lookup
// ============================================================================
//
// Input:  token_ids [N] (int32), codebooks [num_subvectors * codebook_size * subvec_dim] (uint8)
//         codes [num_vectors * num_subvectors] (uint8)
// Output: embeddings [N * vector_dim] (float32)
//
// Each thread handles one subvector of one token.
// Coalesced loads: token codes are contiguous, codebook access is broadcast.

__global__ void __launch_bounds__(256)
oabq_pq_lookup_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ codebooks,    // [num_subvectors][codebook_size][subvec_dim]
    const uint8_t* __restrict__ codes,        // [num_vectors][num_subvectors]
    float* __restrict__ output,
    int num_tokens,
    int num_subvectors,
    int subvec_dim,
    int codebook_size,
    int vector_dim
) {
    // Grid: (num_tokens, ceil(num_subvectors / blockDim.x))
    const int token = blockIdx.x;
    const int subvec = blockIdx.y * blockDim.x + threadIdx.x;

    if (token >= num_tokens || subvec >= num_subvectors) return;

    const int32_t vocab_id = token_ids[token];
    if (vocab_id < 0 || vocab_id >= PQ_MAX_VOCAB) return;

    // Load code (1 byte) — coalesced if threads process same token
    const uint8_t code = codes[vocab_id * num_subvectors + subvec];

    // Codebook pointer for this subvector
    const uint8_t* cb = codebooks + subvec * codebook_size * subvec_dim + code * subvec_dim;

    // Write subvector to output — each thread writes `subvec_dim` floats
    float* out_ptr = output + token * vector_dim + subvec * subvec_dim;

    #pragma unroll
    for (int d = 0; d < subvec_dim; ++d) {
        // Codebook stores centroids as uint8 (0-255), dequant to float
        // Scale: centroid values are normalized to [-1, 1] during training
        out_ptr[d] = float(cb[d]) * (2.0f / 255.0f) - 1.0f;
    }
}

// ============================================================================
// Kernel: PQ Embedding Lookup (FP16 Codebook — higher precision)
// ============================================================================
//
// If codebook centroids need more precision, store as FP16.
// Memory: 256 subvectors * 256 centroids * 8 dims * 2 bytes = 1.0 MB per codebook
// Still negligible compared to 4GB BF16 embeddings.

__global__ void __launch_bounds__(256)
oabq_pq_lookup_fp16_kernel(
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ codebooks,   // FP16 centroids
    const uint8_t* __restrict__ codes,
    float* __restrict__ output,
    int num_tokens,
    int num_subvectors,
    int subvec_dim,
    int codebook_size,
    int vector_dim
) {
    const int token = blockIdx.x;
    const int subvec = blockIdx.y * blockDim.x + threadIdx.x;

    if (token >= num_tokens || subvec >= num_subvectors) return;

    const int32_t vocab_id = token_ids[token];
    if (vocab_id < 0 || vocab_id >= PQ_MAX_VOCAB) return;

    const uint8_t code = codes[vocab_id * num_subvectors + subvec];
    const uint16_t* cb = codebooks + subvec * codebook_size * subvec_dim + code * subvec_dim;
    float* out_ptr = output + token * vector_dim + subvec * subvec_dim;

    #pragma unroll
    for (int d = 0; d < subvec_dim; ++d) {
        // FP16 to FP32 conversion
        uint16_t h = cb[d];
        // Simplified half-to-float (proper __half2float in production)
        uint32_t sign = (h >> 15) & 0x1;
        uint32_t exp = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;
        float f;
        if (exp == 0) {
            f = (mant / 1024.0f) * ((exp == 0) ? 1.0f : powf(2.0f, (int)exp - 15));
        } else if (exp == 31) {
            f = (mant != 0) ? NAN : ((sign != 0) ? -INFINITY : INFINITY);
        } else {
            f = (1.0f + mant / 1024.0f) * powf(2.0f, (int)exp - 15);
        }
        out_ptr[d] = (sign != 0) ? -f : f;
    }
}

// ============================================================================
// Kernel: PQ Embedding Lookup (Batched + Shared Memory Codebook Cache)
// ============================================================================
//
// For high-throughput inference, cache the codebook in shared memory
// and process multiple tokens per block.

#define PQ_SMEM_CODEBOOK_SIZE  (PQ_NUM_SUBVECTORS * PQ_CODEBOOK_SIZE * PQ_SUBVEC_DIM)
// 256 * 256 * 8 = 524,288 bytes = 512 KB (fits in 48KB? No — too large)
// Instead: cache one subvector's codebook per block (256 * 8 = 2KB)

__global__ void __launch_bounds__(256)
oabq_pq_lookup_cached_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ codebooks,
    const uint8_t* __restrict__ codes,
    float* __restrict__ output,
    int num_tokens,
    int num_subvectors,
    int subvec_dim,
    int codebook_size,
    int vector_dim
) {
    // Each block processes one subvector across all tokens
    const int subvec = blockIdx.x;
    const int token = blockIdx.y * blockDim.x + threadIdx.x;

    if (subvec >= num_subvectors || token >= num_tokens) return;

    // Load codebook for this subvector into shared memory
    __shared__ uint8_t s_codebook[PQ_CODEBOOK_SIZE * PQ_SUBVEC_DIM];

    const int cb_base = subvec * codebook_size * subvec_dim;
    for (int i = threadIdx.x; i < codebook_size * subvec_dim; i += blockDim.x) {
        s_codebook[i] = codebooks[cb_base + i];
    }
    __syncthreads();

    const int32_t vocab_id = token_ids[token];
    if (vocab_id < 0 || vocab_id >= PQ_MAX_VOCAB) return;

    const uint8_t code = codes[vocab_id * num_subvectors + subvec];
    const uint8_t* cb = s_codebook + code * subvec_dim;
    float* out_ptr = output + token * vector_dim + subvec * subvec_dim;

    #pragma unroll
    for (int d = 0; d < subvec_dim; ++d) {
        out_ptr[d] = float(cb[d]) * (2.0f / 255.0f) - 1.0f;
    }
}

// ============================================================================
// PyTorch Bindings
// ============================================================================

torch::Tensor oabq_pq_lookup(
    torch::Tensor token_ids,
    torch::Tensor codebooks,
    torch::Tensor codes,
    int num_subvectors,
    int subvec_dim,
    int codebook_size,
    int vector_dim
) {
    const int num_tokens = token_ids.size(0);

    auto output = torch::zeros({num_tokens, vector_dim}, 
                               torch::TensorOptions().dtype(torch::kFloat32).device(token_ids.device()));

    if (token_ids.is_cuda()) {
        dim3 blocks(num_tokens, (num_subvectors + 255) / 256);
        dim3 threads(256);

        oabq_pq_lookup_kernel<<<blocks, threads>>>(
            token_ids.data_ptr<int32_t>(),
            codebooks.data_ptr<uint8_t>(),
            codes.data_ptr<uint8_t>(),
            output.data_ptr<float>(),
            num_tokens, num_subvectors, subvec_dim, codebook_size, vector_dim
        );
    } else {
        // CPU fallback
        const int32_t* ids = token_ids.data_ptr<int32_t>();
        const uint8_t* cb = codebooks.data_ptr<uint8_t>();
        const uint8_t* cd = codes.data_ptr<uint8_t>();
        float* out = output.data_ptr<float>();

        for (int t = 0; t < num_tokens; ++t) {
            int32_t vocab_id = ids[t];
            for (int s = 0; s < num_subvectors; ++s) {
                uint8_t code = cd[vocab_id * num_subvectors + s];
                const uint8_t* centroid = cb + s * codebook_size * subvec_dim + code * subvec_dim;
                for (int d = 0; d < subvec_dim; ++d) {
                    out[t * vector_dim + s * subvec_dim + d] = float(centroid[d]) * (2.0f / 255.0f) - 1.0f;
                }
            }
        }
    }

    return output;
}

torch::Tensor oabq_pq_lookup_cached(
    torch::Tensor token_ids,
    torch::Tensor codebooks,
    torch::Tensor codes,
    int num_subvectors,
    int subvec_dim,
    int codebook_size,
    int vector_dim
) {
    const int num_tokens = token_ids.size(0);
    auto output = torch::zeros({num_tokens, vector_dim},
                               torch::TensorOptions().dtype(torch::kFloat32).device(token_ids.device()));

    if (token_ids.is_cuda()) {
        dim3 blocks(num_subvectors, (num_tokens + 255) / 256);
        dim3 threads(256);

        oabq_pq_lookup_cached_kernel<<<blocks, threads>>>(
            token_ids.data_ptr<int32_t>(),
            codebooks.data_ptr<uint8_t>(),
            codes.data_ptr<uint8_t>(),
            output.data_ptr<float>(),
            num_tokens, num_subvectors, subvec_dim, codebook_size, vector_dim
        );
    } else {
        // CPU fallback delegates to non-cached version
        return oabq_pq_lookup(token_ids, codebooks, codes, num_subvectors, subvec_dim, codebook_size, vector_dim);
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("oabq_pq_lookup", &oabq_pq_lookup,
          "OABQ Product Quantization embedding lookup (uint8 codebooks)");
    m.def("oabq_pq_lookup_cached", &oabq_pq_lookup_cached,
          "OABQ PQ lookup with shared-memory codebook cache");
}
