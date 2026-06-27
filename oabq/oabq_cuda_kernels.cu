#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#define WARP_SIZE 32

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
    int salient_start = A_salient_counts[row];
    int salient_end = A_salient_counts[row + 1];
    for (int k = col_start; k < col_end; ++k) {
        bool is_salient = false;
        float salient_val = 0.0f;
        for (int s = salient_start; s < salient_end; ++s) {
            if (A_salient_idx[s] == k) {
                is_salient = true;
                salient_val = float(A_salient_val[s]) * (448.0f / 127.0f);
                break;
            }
        }
        if (is_salient) {
            sum += x[k] * salient_val;
        } else {
            int g = k / group_size;
            float scale = __half2float(A_scales[row * num_groups + g]);
            int bit_idx = row * K + k;
            int byte_idx = bit_idx >> 3;
            int bit_in_byte = bit_idx & 7;
            uint8_t byte = A_binary[byte_idx];
            int bit = (byte >> bit_in_byte) & 1;
            float w = scale * (2.0f * bit - 1.0f);
            sum += x[k] * w;
        }
    }
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    if (tid == 0) y[row] = sum;
}

torch::Tensor oabq_binary_gemv_cpu(
    torch::Tensor x, torch::Tensor A_binary, torch::Tensor A_scales,
    torch::Tensor A_salient_idx, torch::Tensor A_salient_val,
    torch::Tensor A_salient_counts, int M, int K, int group_size
) {
    auto y = torch::zeros({M}, x.options());
    const float* x_ptr = x.data_ptr<float>();
    const uint8_t* bin_ptr = A_binary.data_ptr<uint8_t>();
    const uint16_t* scale_ptr = A_scales.data_ptr<uint16_t>();
    const uint32_t* idx_ptr = A_salient_idx.data_ptr<uint32_t>();
    const uint8_t* val_ptr = A_salient_val.data_ptr<uint8_t>();
    const uint32_t* count_ptr = A_salient_counts.data_ptr<uint32_t>();
    float* y_ptr = y.data_ptr<float>();
    int num_groups = (K + group_size - 1) / group_size;
    for (int row = 0; row < M; ++row) {
        float sum = 0.0f;
        int salient_start = count_ptr[row];
        int salient_end = count_ptr[row + 1];
        for (int k = 0; k < K; ++k) {
            bool is_salient = false;
            float salient_val = 0.0f;
            for (int s = salient_start; s < salient_end; ++s) {
                if (idx_ptr[s] == k) {
                    is_salient = true;
                    salient_val = float(val_ptr[s]) * (448.0f / 127.0f);
                    break;
                }
            }
            if (is_salient) sum += x_ptr[k] * salient_val;
            else {
                int g = k / group_size;
                float scale = float(scale_ptr[row * num_groups + g]);
                int bit_idx = row * K + k;
                int byte_idx = bit_idx >> 3;
                int bit_in_byte = bit_idx & 7;
                uint8_t byte = bin_ptr[byte_idx];
                int bit = (byte >> bit_in_byte) & 1;
                float w = scale * (2.0f * bit - 1.0f);
                sum += x_ptr[k] * w;
            }
        }
        y_ptr[row] = sum;
    }
    return y;
}

torch::Tensor oabq_binary_gemv(
    torch::Tensor x, torch::Tensor A_binary, torch::Tensor A_scales,
    torch::Tensor A_salient_idx, torch::Tensor A_salient_val,
    torch::Tensor A_salient_counts, int M, int K, int group_size, bool optimized
) {
    if (!x.is_cuda()) throw std::runtime_error("Use oabq_binary_gemv_cpu for CPU");
    auto y = torch::zeros({M}, x.options());
    int threads = optimized ? 256 : 32;
    oabq_binary_gemv_kernel<<<M, threads>>>(
        x.data_ptr<float>(), A_binary.data_ptr<uint8_t>(),
        A_scales.data_ptr<uint16_t>(), A_salient_idx.data_ptr<uint32_t>(),
        A_salient_val.data_ptr<uint8_t>(), A_salient_counts.data_ptr<uint32_t>(),
        y.data_ptr<float>(), M, K, group_size);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("oabq_binary_gemv_cpu", &oabq_binary_gemv_cpu, "CPU fallback");
    m.def("oabq_binary_gemv", &oabq_binary_gemv, "CUDA kernel");
}
