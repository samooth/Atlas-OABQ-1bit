"""
OABQ-1bit Benchmark Suite v0.2
Perplexity, throughput, memory, and kernel benchmarks.

Run: python -m scripts.benchmark_oabq
"""

import torch
import time
import numpy as np
from oabq.quantizer import OABQBinaryQuantizer, OABQGGUFEncoder, OABQGGUFDecoder
from oabq.salience import SalienceCalibrator


def benchmark_quantization_speed(M=4096, K=4096, sparsity=0.05, group_size=128, iterations=10):
    """Benchmark quantization + dequantization throughput."""
    torch.manual_seed(42)
    W = torch.randn(M, K) * 0.01
    mask = torch.zeros_like(W, dtype=torch.bool)
    flat = mask.flatten()
    flat[torch.randperm(W.numel())[:int(W.numel() * sparsity)]] = True
    mask = flat.reshape(W.shape)

    quantizer = OABQBinaryQuantizer(group_size=group_size, compensation_mode='error_aware')

    for _ in range(3):
        qt = quantizer.quantize_layer('bench', W, mask)
        quantizer.dequantize_layer(qt)

    times = []
    for _ in range(iterations):
        t0 = time.time()
        qt = quantizer.quantize_layer('bench', W, mask)
        W_recon = quantizer.dequantize_layer(qt)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        times.append(time.time() - t0)

    avg_ms = np.mean(times) * 1000
    params_per_sec = (M * K) / np.mean(times) / 1e6
    print(f"Quantize+Dequantize {M}x{K}: {avg_ms:.2f} ms ({params_per_sec:.1f} M params/s)")
    return avg_ms


def benchmark_compression_ratio(sizes=[(512, 512), (1024, 2048), (4096, 4096)]):
    """Benchmark compression ratios for different matrix sizes."""
    print("\n" + "=" * 60)
    print("COMPRESSION RATIO BENCHMARK")
    print("=" * 60)
    for M, K in sizes:
        torch.manual_seed(42)
        W = torch.randn(M, K) * 0.01
        mask = torch.zeros_like(W, dtype=torch.bool)
        flat = mask.flatten()
        flat[torch.randperm(W.numel())[:int(W.numel() * 0.05)]] = True
        mask = flat.reshape(W.shape)

        quantizer = OABQBinaryQuantizer(group_size=128)
        qt = quantizer.quantize_layer('bench', W, mask)
        ratio = quantizer.compute_compression_ratio(qt)
        print(f"  {M}x{K}: {ratio:.2f}x compression")


def benchmark_gguf_roundtrip(M=1024, K=2048):
    """Benchmark GGUF encode/decode roundtrip."""
    print("\n" + "=" * 60)
    print("GGUF ROUNDTRIP BENCHMARK")
    print("=" * 60)
    torch.manual_seed(42)
    W = torch.randn(M, K) * 0.01
    mask = torch.zeros_like(W, dtype=torch.bool)
    flat = mask.flatten()
    flat[torch.randperm(W.numel())[:int(W.numel() * 0.05)]] = True
    mask = flat.reshape(W.shape)

    quantizer = OABQBinaryQuantizer(group_size=128)
    qt = quantizer.quantize_layer('bench', W, mask)

    encoder = OABQGGUFEncoder()
    encoder.add_tensor('bench', qt)
    encoder.add_metadata('oabq_version', 1)

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.oabq.gguf', delete=False) as f:
        path = f.name

    t0 = time.time()
    encoder.encode(path)
    encode_ms = (time.time() - t0) * 1000

    decoder = OABQGGUFDecoder()
    t0 = time.time()
    decoded = decoder.decode(path)
    decode_ms = (time.time() - t0) * 1000

    W_rt = quantizer.dequantize_layer(decoded['bench'])
    mse = ((W - W_rt) ** 2).mean().item()
    size_kb = os.path.getsize(path) / 1024

    print(f"  Encode: {encode_ms:.2f} ms")
    print(f"  Decode: {decode_ms:.2f} ms")
    print(f"  File size: {size_kb:.1f} KB")
    print(f"  Round-trip MSE: {mse:.2e}")

    os.unlink(path)


def benchmark_memory_footprint():
    """Estimate VRAM footprint for Qwen-AgentWorld-35B-A3B."""
    print("\n" + "=" * 60)
    print("VRAM FOOTPRINT ESTIMATE (Qwen-AgentWorld-35B-A3B)")
    print("=" * 60)

    components = [
        ("PQ Embeddings + LM Head", 1.0),
        ("FP16 Router", 0.04),
        ("FP8 Salient", 1.79),
        ("Ternary Shared Expert", 0.03),
        ("Binary 1-bit g128 (remaining)", 4.37),
        ("llama.cpp Overhead (15%)", 1.08),
        ("Activations (3B active)", 2.5),
        ("KV Cache 1M Q8_0", 9.6),
        ("DeltaNet States", 1.5),
        ("CUDA Context", 0.5),
    ]

    total = 0
    for name, gb in components:
        total += gb
        print(f"  {name:<35} {gb:>6.2f} GB")
    print("-" * 60)
    print(f"  {'TOTAL':<35} {total:>6.2f} GB")
    print(f"  {'RTX 4090 (24 GB) — Free':<35} {24 - total:>6.2f} GB")


def benchmark_cuda_kernels():
    """Benchmark CUDA kernels if available."""
    try:
        import oabq_cuda
        HAS_CUDA = torch.cuda.is_available()
    except ImportError:
        HAS_CUDA = False

    if not HAS_CUDA:
        print("\nCUDA not available, skipping kernel benchmarks.")
        return

    print("\n" + "=" * 60)
    print("CUDA KERNEL BENCHMARK")
    print("=" * 60)

    from tests.test_oabq_cuda import prepare_test_data, build_salient_counts

    configs = [
        (128, 512, 64, "Small"),
        (512, 2048, 128, "Medium"),
        (1024, 4096, 128, "Large"),
        (4096, 4096, 128, "XL"),
        (4096, 14336, 128, "XXL (FFN)"),
    ]

    for M, K, group_size, label in configs:
        W, quantized, _ = prepare_test_data(M, K, sparsity=0.05, group_size=group_size)

        x = torch.randn(K).cuda()
        A_binary = torch.from_numpy(quantized['binary_weights']).cuda()
        A_scales = torch.from_numpy(quantized['scales']).to(torch.float16).cuda()
        A_idx = torch.from_numpy(quantized['salient_indices']).cuda()
        A_val = torch.from_numpy(quantized['salient_values']).cuda()
        A_counts = build_salient_counts(quantized, M).cuda()

        # Warmup
        for _ in range(10):
            oabq_cuda.oabq_gemv_optimized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                          M, K, group_size)
            oabq_cuda.oabq_gemv_vectorized(x, A_binary, A_scales, A_idx, A_val, A_counts,
                                           M, K, group_size)
        torch.cuda.synchronize()

        iterations = 100

        # Optimized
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

        # Reference FP16
        W_ref = torch.randn(M, K, device='cuda', dtype=torch.float16)
        start = time.time()
        for _ in range(iterations):
            _ = W_ref @ x.half()
        torch.cuda.synchronize()
        t_ref = (time.time() - start) / iterations * 1000

        flops = 2.0 * M * K
        gflops_opt = flops / (t_opt / 1000) / 1e9
        gflops_vec = flops / (t_vec / 1000) / 1e9
        gflops_ref = flops / (t_ref / 1000) / 1e9

        print(f"\n{label} ({M}x{K}):")
        print(f"  Shared-mem:  {t_opt:>7.3f} ms  {gflops_opt:>6.2f} GFLOP/s  [{gflops_opt/gflops_ref*100:>5.1f}% FP16]")
        print(f"  Vectorized:  {t_vec:>7.3f} ms  {gflops_vec:>6.2f} GFLOP/s  [{gflops_vec/gflops_ref*100:>5.1f}% FP16]")
        print(f"  PyTorch FP16:{t_ref:>7.3f} ms  {gflops_ref:>6.2f} GFLOP/s  [100.0% baseline]")


if __name__ == '__main__':
    print("=" * 60)
    print("OABQ-1bit Benchmark Suite v0.2")
    print("=" * 60)

    benchmark_quantization_speed(M=4096, K=4096, iterations=10)
    benchmark_compression_ratio()
    benchmark_gguf_roundtrip()
    benchmark_memory_footprint()
    benchmark_cuda_kernels()

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
