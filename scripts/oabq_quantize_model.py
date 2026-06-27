#!/usr/bin/env python3
"""
llama.cpp OABQ-1bit Quantization Converter
Converts standard GGUF models to OABQ-GGUF format.

Usage:
    python -m scripts.oabq_quantize_model \
        --input model-f16.gguf \
        --output model-oabq.gguf \
        --calibration calibration.jsonl \
        --sparsity 0.92 \
        --group-size 128

Dependencies:
    pip install gguf torch numpy

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import argparse
import sys
import json
from pathlib import Path

try:
    import torch
    import numpy as np
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install gguf torch numpy")
    sys.exit(1)

from oabq.quantizer import OABQBinaryQuantizer, OABQGGUFEncoder
from oabq.salience import SalienceCalibrator


# Layer-type mapping for llama.cpp architecture names
LLAMA_LAYER_MAP = {
    'token_embd': 'embedding',
    'output': 'lm_head',
    'output_norm': 'norm',
    'attn_q': 'attention_qkv',
    'attn_k': 'attention_qkv',
    'attn_v': 'attention_qkv',
    'attn_o': 'attention_o_proj',
    'attn_norm': 'norm',
    'ffn_gate': 'ffn_up_down',
    'ffn_up': 'ffn_up_down',
    'ffn_down': 'ffn_up_down',
    'ffn_norm': 'norm',
    'layer_out': 'attention_o_proj',
    'expert_gate': 'router',
    'expert_up': 'expert',
    'expert_down': 'expert',
    'shared_expert_up': 'shared_expert',
    'shared_expert_down': 'shared_expert',
    'router': 'router',
    'mtp_head': 'mtp',
}


def classify_llama_tensor(name: str) -> str:
    """Map llama.cpp tensor name to OABQ layer type."""
    name_lower = name.lower()

    for key, ltype in LLAMA_LAYER_MAP.items():
        if key in name_lower:
            return ltype

    # Heuristics for MoE models
    if 'expert' in name_lower:
        return 'expert'
    if 'router' in name_lower or 'gate' in name_lower:
        if 'ffn' in name_lower or 'expert' in name_lower:
            return 'expert'
        return 'router'

    return 'ffn_up_down'


def load_calibration_data(path: str, max_samples: int = 2048) -> list:
    """Load calibration prompts from JSONL."""
    samples = []
    with open(path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'text' in data:
                samples.append(data['text'])
            elif 'prompt' in data:
                samples.append(data['prompt'])
            if len(samples) >= max_samples:
                break
    return samples


def quantize_llama_model(
    input_path: str,
    output_path: str,
    calibration_path: str = None,
    sparsity: float = 0.92,
    group_size: int = 128,
    compensation: str = 'error_aware',
    device: str = 'cuda',
    verbose: bool = True,
):
    """
    Convert a llama.cpp GGUF model to OABQ-1bit format.

    Args:
        input_path: Path to input GGUF (FP16/BF16)
        output_path: Path to output OABQ-GGUF
        calibration_path: Path to calibration JSONL (optional)
        sparsity: Target fraction of weights to binarize
        group_size: Binary quantization group size
        compensation: 'error_aware' or 'naive'
        device: 'cuda' or 'cpu'
    """

    print(f"Loading GGUF: {input_path}")
    reader = GGUFReader(input_path)

    # Collect all weight tensors
    tensors = {}
    for tensor in reader.tensors:
        if tensor.name.endswith('.weight') or 'weight' in tensor.name.lower():
            tensors[tensor.name] = tensor

    print(f"Found {len(tensors)} weight tensors")

    # Initialize quantizer
    quantizer = OABQBinaryQuantizer(
        group_size=group_size,
        compensation_mode=compensation,
    )

    # Build salience masks if calibration data provided
    salience_masks = {}
    if calibration_path and Path(calibration_path).exists():
        print(f"Loading calibration data: {calibration_path}")
        # Note: Full calibration requires model forward pass.
        # For standalone conversion, we use magnitude-based fallback.
        print("Note: Full calibration requires model loaded in PyTorch.")
        print("Using magnitude-based salience as fallback.")

        for name, tensor in tensors.items():
            weight = torch.from_numpy(tensor.data)
            ltype = classify_llama_tensor(name)

            # Apply layer-type adaptive sparsity
            from salience_calibrator import SalienceCalibrator
            target = SalienceCalibrator.LAYER_TYPE_SPARSITY.get(ltype, 0.95)

            # Magnitude-based salience (fallback)
            salience = weight.abs()
            flat = salience.flatten()
            k = int((1.0 - target) * flat.numel())
            k = max(1, min(k, flat.numel() - 1))
            threshold = torch.kthvalue(flat, k).values
            mask = salience > threshold

            # Force-critical overrides
            if ltype in ('embedding', 'lm_head', 'router'):
                mask = torch.ones_like(weight, dtype=torch.bool)

            salience_masks[name] = mask
    else:
        print("No calibration data. Using uniform magnitude threshold.")
        for name, tensor in tensors.items():
            weight = torch.from_numpy(tensor.data)
            ltype = classify_llama_tensor(name)
            target = 1.0 - sparsity

            salience = weight.abs()
            flat = salience.flatten()
            k = int(target * flat.numel())
            k = max(1, min(k, flat.numel() - 1))
            threshold = torch.kthvalue(flat, k).values
            mask = salience > threshold

            if ltype in ('embedding', 'lm_head', 'router'):
                mask = torch.ones_like(weight, dtype=torch.bool)

            salience_masks[name] = mask

    # Quantize each tensor
    encoder = OABQGGUFEncoder()

    total_original = 0
    total_compressed = 0

    for name, tensor in tensors.items():
        weight = torch.from_numpy(tensor.data).float()
        mask = salience_masks[name]

        ltype = classify_llama_tensor(name)

        # Adjust group size by layer type
        gs = group_size
        if ltype in ('attention_qkv', 'delta_gate'):
            gs = 256
        elif ltype == 'expert':
            gs = 64
        elif ltype == 'delta_state':
            gs = 512

        quantizer.group_size = gs

        qt = quantizer.quantize_layer(name, weight, mask)
        encoder.add_tensor(name, qt)

        orig_bytes = weight.numel() * 2  # FP16
        comp_bytes = (
            len(qt['binary_weights']) +
            len(qt['scales']) * 2 +
            len(qt['salient_indices']) * 4 +
            len(qt['salient_values'])
        )

        total_original += orig_bytes
        total_compressed += comp_bytes

        if verbose:
            ratio = orig_bytes / comp_bytes if comp_bytes > 0 else 0
            print(f"  {name:<40} {orig_bytes/1024/1024:>6.2f} MB -> {comp_bytes/1024/1024:>6.2f} MB ({ratio:.2f}x)")

    # Add metadata
    encoder.add_metadata('general.architecture', reader.metadata.get('general.architecture', 'unknown'))
    encoder.add_metadata('general.name', reader.metadata.get('general.name', 'oabq_model'))
    encoder.add_metadata('oabq.version', 1)
    encoder.add_metadata('oabq.sparsity', sparsity)
    encoder.add_metadata('oabq.group_size', group_size)
    encoder.add_metadata('oabq.compensation', compensation)
    encoder.add_metadata('oabq.total_original_bytes', total_original)
    encoder.add_metadata('oabq.total_compressed_bytes', total_compressed)

    # Write output
    print(f"\nWriting OABQ-GGUF: {output_path}")
    encoder.encode(output_path)

    overall_ratio = total_original / total_compressed if total_compressed > 0 else 0
    print(f"\nOverall compression: {total_original/1024/1024:.1f} MB -> {total_compressed/1024/1024:.1f} MB ({overall_ratio:.2f}x)")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Convert GGUF to OABQ-1bit format')
    parser.add_argument('--input', '-i', required=True, help='Input GGUF file')
    parser.add_argument('--output', '-o', required=True, help='Output OABQ-GGUF file')
    parser.add_argument('--calibration', '-c', help='Calibration JSONL file')
    parser.add_argument('--sparsity', '-s', type=float, default=0.92, help='Target sparsity (fraction to binarize)')
    parser.add_argument('--group-size', '-g', type=int, default=128, help='Binary group size')
    parser.add_argument('--compensation', choices=['error_aware', 'naive'], default='error_aware')
    parser.add_argument('--device', '-d', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress progress output')

    args = parser.parse_args()

    quantize_llama_model(
        input_path=args.input,
        output_path=args.output,
        calibration_path=args.calibration,
        sparsity=args.sparsity,
        group_size=args.group_size,
        compensation=args.compensation,
        device=args.device,
        verbose=not args.quiet,
    )


if __name__ == '__main__':
    main()
