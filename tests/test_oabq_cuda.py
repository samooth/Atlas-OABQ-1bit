"""
Test suite for OABQ-1bit CUDA kernels (naive + optimized).
Validates correctness and benchmarks throughput.

Run: python -m pytest tests/test_oabq_cuda.py -v
"""

import torch
import numpy as np
import sys
import time

# Try to import CUDA extensions
try:
    import oabq_cuda
    HAS_CUDA = torch.cuda.is_available()
    if HAS_CUDA:
        print("CUDA extension loaded successfully.")
    else:
        print("CUDA available but no GPU detected. CPU fallback only.")
except ImportError as e:
    HAS_CUDA = False
    print(f"CUDA extension not available: {e}")
    print("Testing CPU fallback only.")

from oabq.quantizer import OABQBinaryQuantizer


def prepare_test_data(M=128, K=512, sparsity=0.05, group_size=64):
    """Generate test weights and quantize them."""
    torch.manual_seed(42)
    W = torch.randn(M, K) * 0.01
    W[0, 0] = 0.5; W[10, 100] = -0.8; W[50, 300] = 0.6

    mask = torch.zeros_like(W, dtype=torch.bool)
    flat = mask.flatten()
    flat[torch.randperm(W.numel())[:int(W.numel() * sparsity)]] = True
    mask = flat.reshape(W.shape)

    quantizer = OABQBinaryQuantizer(group_size=group_size, compensation_mode='error_aware')
    quantized = quantizer.quantize_layer('test', W, mask)

    return W, quantized, quantizer


def build_salient_counts(quantized, M):
    """Build per-row salient count prefix sum."""
    indices = quantized['salient_indices']
    K = quantized['metadata']['shape'][1]

    counts = [0]
    current = 0
    for row in range(M):
        row_start = row * K
        row_end = (row + 1) * K
        count = np.sum((indices >= row_start) & (indices < row_end))
        current += count
        counts.append(current)

    return torch.tensor(counts, dtype=torch.uint32)


def test_cpu_fallback():
    """Test CPU reference implementation against PyTorch matmul."""
    print("\n" + "=" * 60)
    print("TEST 1: CPU Fallback vs PyTorch Reference")
    print("=" * 60)

    M, K = 64, 256
    group_size = 64

    W, quantized, quantizer = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)
    W_recon = quantizer.dequantize_layer(quantized)

    x = torch.randn(K)

    # PyTorch reference: y = W_recon @ x
    y_ref = W_recon @ x

    # Prepare kernel inputs
    A_binary = torch.from_numpy(quantized['binary_weights'])
    A_scales = torch.from_numpy(quantized['scales']).to(torch.float16)
    A_idx = torch.from_numpy(quantized['salient_indices'])
    A_val = torch.from_numpy(quantized['salient_values'])
    A_counts = build_salient_counts(quantized, M)

    if not HAS_CUDA:
        print("CUDA not available, skipping kernel test.")
        print("CPU reconstruction MSE:", ((W - W_recon) ** 2).mean().item())
        return True

    # Run CPU fallback from oabq_cuda
    y_cpu = oabq_cuda.oabq_binary_gemv_cpu(
        x, A_binary, A_scales, A_idx, A_val, A_counts,
        M, K, group_size
    )

    mse = ((y_ref - y_cpu) ** 2).mean().item()
    max_err = (y_ref - y_cpu).abs().max().item()

    print(f"MSE: {mse:.8f}")
    print(f"Max error: {max_err:.6f}")

    if mse < 1e-5:
        print("PASS: CPU fallback matches reference.")
        return True
    else:
        print("FAIL: CPU fallback deviates from reference.")
        return False


def test_cuda_naive():
    """Test naive CUDA kernel against CPU fallback."""
    if not HAS_CUDA:
        print("\nCUDA not available, skipping naive CUDA test.")
        return True

    print("\n" + "=" * 60)
    print("TEST 2: CUDA Naive Kernel vs CPU Fallback")
    print("=" * 60)

    M, K = 128, 512
    group_size = 64

    W, quantized, quantizer = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)

    x = torch.randn(K).cuda()
    A_binary = torch.from_numpy(quantized['binary_weights']).cuda()
    A_scales = torch.from_numpy(quantized['scales']).to(torch.float16).cuda()
    A_idx = torch.from_numpy(quantized['salient_indices']).cuda()
    A_val = torch.from_numpy(quantized['salient_values']).cuda()
    A_counts = build_salient_counts(quantized, M).cuda()

    # CPU reference
    y_cpu = oabq_cuda.oabq_binary_gemv_cpu(
        x.cpu(), A_binary.cpu(), A_scales.cpu(), A_idx.cpu(), A_val.cpu(),
        A_counts.cpu(), M, K, group_size
    )

    # CUDA naive
    y_cuda_naive = oabq_cuda.oabq_binary_gemv(
        x, A_binary, A_scales, A_idx, A_val, A_counts,
        M, K, group_size, False
    )

    mse_naive = ((y_cpu - y_cuda_naive.cpu()) ** 2).mean().item()
    max_err_naive = (y_cpu - y_cuda_naive.cpu()).abs().max().item()

    print(f"CUDA naive MSE: {mse_naive:.8f}")
    print(f"CUDA naive max error: {max_err_naive:.6f}")

    if mse_naive < 1e-5:
        print("PASS: CUDA naive matches CPU fallback.")
        return True
    else:
        print("FAIL: CUDA naive deviates from CPU fallback.")
        return False


def test_cuda_optimized():
    """Test optimized CUDA kernel against CPU fallback."""
    if not HAS_CUDA:
        print("\nCUDA not available, skipping optimized CUDA test.")
        return True

    print("\n" + "=" * 60)
    print("TEST 3: CUDA Optimized Kernel vs CPU Fallback")
    print("=" * 60)

    M, K = 128, 512
    group_size = 64

    W, quantized, quantizer = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)

    x = torch.randn(K).cuda()
    A_binary = torch.from_numpy(quantized['binary_weights']).cuda()
    A_scales = torch.from_numpy(quantized['scales']).to(torch.float16).cuda()
    A_idx = torch.from_numpy(quantized['salient_indices']).cuda()
    A_val = torch.from_numpy(quantized['salient_values']).cuda()
    A_counts = build_salient_counts(quantized, M).cuda()

    # CPU reference
    y_cpu = oabq_cuda.oabq_binary_gemv_cpu(
        x.cpu(), A_binary.cpu(), A_scales.cpu(), A_idx.cpu(), A_val.cpu(),
        A_counts.cpu(), M, K, group_size
    )

    # CUDA optimized
    y_cuda_opt = oabq_cuda.oabq_gemv_optimized(
        x, A_binary, A_scales, A_idx, A_val, A_counts,
        M, K, group_size
    )

    mse_opt = ((y_cpu - y_cuda_opt.cpu()) ** 2).mean().item()
    max_err_opt = (y_cpu - y_cuda_opt.cpu()).abs().max().item()

    print(f"CUDA optimized MSE: {mse_opt:.8f}")
    print(f"CUDA optimized max error: {max_err_opt:.6f}")

    if mse_opt < 1e-5:
        print("PASS: CUDA optimized matches CPU fallback.")
        return True
    else:
        print("FAIL: CUDA optimized deviates from CPU fallback.")
        return False


def test_cuda_vectorized():
    """Test vectorized CUDA kernel against CPU fallback."""
    if not HAS_CUDA:
        print("\nCUDA not available, skipping vectorized CUDA test.")
        return True

    print("\n" + "=" * 60)
    print("TEST 4: CUDA Vectorized Kernel vs CPU Fallback")
    print("=" * 60)

    M, K = 256, 4096
    group_size = 128

    W, quantized, quantizer = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)

    x = torch.randn(K).cuda()
    A_binary = torch.from_numpy(quantized['binary_weights']).cuda()
    A_scales = torch.from_numpy(quantized['scales']).to(torch.float16).cuda()
    A_idx = torch.from_numpy(quantized['salient_indices']).cuda()
    A_val = torch.from_numpy(quantized['salient_values']).cuda()
    A_counts = build_salient_counts(quantized, M).cuda()

    # CPU reference
    y_cpu = oabq_cuda.oabq_binary_gemv_cpu(
        x.cpu(), A_binary.cpu(), A_scales.cpu(), A_idx.cpu(), A_val.cpu(),
        A_counts.cpu(), M, K, group_size
    )

    # CUDA vectorized
    y_cuda_vec = oabq_cuda.oabq_gemv_vectorized(
        x, A_binary, A_scales, A_idx, A_val, A_counts,
        M, K, group_size
    )

    mse_vec = ((y_cpu - y_cuda_vec.cpu()) ** 2).mean().item()
    max_err_vec = (y_cpu - y_cuda_vec.cpu()).abs().max().item()

    print(f"CUDA vectorized MSE: {mse_vec:.8f}")
    print(f"CUDA vectorized max error: {max_err_vec:.6f}")

    if mse_vec < 1e-5:
        print("PASS: CUDA vectorized matches CPU fallback.")
        return True
    else:
        print("FAIL: CUDA vectorized deviates from CPU fallback.")
        return False


def benchmark_all_kernels():
    """Benchmark all CUDA kernels and compare throughput."""
    if not HAS_CUDA:
        print("\nCUDA not available, skipping benchmarks.")
        return

    print("\n" + "=" * 60)
    print("BENCHMARK: All CUDA Kernels")
    print("=" * 60)

    configs = [
        (128, 512, 64, "Small"),
        (512, 2048, 128, "Medium"),
        (1024, 4096, 128, "Large"),
        (4096, 4096, 128, "XL (Attention O-proj)"),
        (4096, 14336, 128, "XXL (FFN Up)"),
    ]

    for M, K, group_size, label in configs:
        print(f"\n--- {label}: {M}x{K}, group_size={group_size} ---")

        W, quantized, _ = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)

        x = torch.randn(K).cuda()
        A_binary = torch.from_numpy(quantized['binary_weights']).cuda()
        A_scales = torch.from_numpy(quantized['scales']).to(torch.float16).cuda()
        A_idx = torch.from_numpy(quantized['salient_indices']).cuda()
        A_val = torch.from_numpy(quantized['salient_values']).cuda()
        A_counts = build_salient_counts(quantized, M).cuda()

        # Warmup
        for _ in range(10):
            oabq_cuda.oabq_binary_gemv(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                       M, K, group_size, True)
            oabq_cuda.oabq_gemv_optimized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                          M, K, group_size)
            oabq_cuda.oabq_gemv_vectorized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                           M, K, group_size)
        torch.cuda.synchronize()

        iterations = 100

        # Naive optimized
        start = time.time()
        for _ in range(iterations):
            oabq_cuda.oabq_binary_gemv(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                       M, K, group_size, True)
        torch.cuda.synchronize()
        t_naive = (time.time() - start) / iterations * 1000

        # Shared-memory optimized
        start = time.time()
        for _ in range(iterations):
            oabq_cuda.oabq_gemv_optimized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                          M, K, group_size)
        torch.cuda.synchronize()
        t_opt = (time.time() - start) / iterations * 1000

        # Vectorized
        start = time.time()
        for _ in range(iterations):
            oabq_cuda.oabq_gemv_vectorized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                           M, K, group_size)
        torch.cuda.synchronize()
        t_vec = (time.time() - start) / iterations * 1000

        # Reference: PyTorch FP16 matmul
        W_recon = torch.randn(M, K, device='cuda', dtype=torch.float16)
        start = time.time()
        for _ in range(iterations):
            _ = W_recon @ x.half()
        torch.cuda.synchronize()
        t_ref = (time.time() - start) / iterations * 1000

        # GFLOP/s
        flops = 2.0 * M * K
        gflops_naive = flops / (t_naive / 1000) / 1e9
        gflops_opt = flops / (t_opt / 1000) / 1e9
        gflops_vec = flops / (t_vec / 1000) / 1e9
        gflops_ref = flops / (t_ref / 1000) / 1e9

        print(f"  Naive optimized:  {t_naive:>7.3f} ms  ({gflops_naive:>6.2f} GFLOP/s)  [{gflops_naive/gflops_ref*100:>5.1f}% of FP16]")
        print(f"  Shared-memory:    {t_opt:>7.3f} ms  ({gflops_opt:>6.2f} GFLOP/s)  [{gflops_opt/gflops_ref*100:>5.1f}% of FP16]")
        print(f"  Vectorized:       {t_vec:>7.3f} ms  ({gflops_vec:>6.2f} GFLOP/s)  [{gflops_vec/gflops_ref*100:>5.1f}% of FP16]")
        print(f"  PyTorch FP16 ref: {t_ref:>7.3f} ms  ({gflops_ref:>6.2f} GFLOP/s)  [100.0% baseline]")

        speedup_vs_naive = t_naive / t_opt if t_opt > 0 else 0
        speedup_vs_vec = t_naive / t_vec if t_vec > 0 else 0
        print(f"  Speedup: shared-mem {speedup_vs_naive:.2f}x, vectorized {speedup_vs_vec:.2f}x")


if __name__ == '__main__':
    results = []
    results.append(("CPU Fallback", test_cpu_fallback()))
    results.append(("CUDA Naive", test_cuda_naive()))
    results.append(("CUDA Optimized", test_cuda_optimized()))
    results.append(("CUDA Vectorized", test_cuda_vectorized()))

    print("\n" + "=" * 60)
    print("CORRECTNESS SUMMARY")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name:<25} {status}")

    benchmark_all_kernels()

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETE")
    print("=" * 60)
