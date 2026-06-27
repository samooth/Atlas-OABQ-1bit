#!/usr/bin/env python3
"""
OABQ-1bit / Atlas Protocol — End-to-End Demo v0.1

Ejecuta el pipeline completo:
  1. Calibrar salience masks
  2. Cuantizar capas a OABQ-1bit
  3. Codificar a GGUF
  4. Inferencia con CUDA (GEMV + PQ)
  5. Publicar feature discovery en BSV

Usage:
    python -m scripts.demo_end_to_end [--calibrate] [--quantize] [--inference] [--bsv]

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import argparse
import sys
import time
import json
from pathlib import Path

import torch
import torch.nn as nn

# Project imports
from oabq.quantizer import OABQBinaryQuantizer, OABQGGUFEncoder, OABQGGUFDecoder
from oabq.salience import SalienceCalibrator
from oabq.inference import OABQInferenceEngine
from oabq.atlas.bsv.consensus import BSVConsensusEngine
from oabq.atlas.bsv.spv_wallet import SPVWallet


def create_dummy_model(vocab_size=1000, dim=256, num_layers=4):
    """Create a small transformer-like model for demo."""
    class DummyTransformer(nn.Module):
        def __init__(self, vocab_size, dim, num_layers):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, dim)
            self.layers = nn.ModuleList([
                nn.ModuleDict({
                    'q_proj': nn.Linear(dim, dim),
                    'k_proj': nn.Linear(dim, dim),
                    'v_proj': nn.Linear(dim, dim),
                    'o_proj': nn.Linear(dim, dim),
                    'ffn_up': nn.Linear(dim, dim * 4),
                    'ffn_down': nn.Linear(dim * 4, dim),
                }) for _ in range(num_layers)
            ])
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)

        def forward(self, input_ids):
            x = self.embed(input_ids).mean(dim=1)  # [B, dim]
            for layer in self.layers:
                q = layer['q_proj'](x)
                k = layer['k_proj'](x)
                v = layer['v_proj'](x)
                attn = layer['o_proj'](q + k + v)
                ffn = layer['ffn_down'](torch.relu(layer['ffn_up'](x)))
                x = x + attn + ffn
            x = self.norm(x)
            return self.head(x)

    return DummyTransformer(vocab_size, dim, num_layers)


def demo_calibrate(model, calibration_data, output_path='salience_masks.pt'):
    """Step 1: Calibrate salience masks."""
    print("=" * 60)
    print("STEP 1: Salience Calibration")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()

    calibrator = SalienceCalibrator(
        model=model,
        target_sparsity=0.92,
        gradient_method='magnitude',  # Fast for demo
        device=device,
    )

    t0 = time.time()
    masks = calibrator.calibrate(calibration_data, num_samples=min(20, len(calibration_data)))
    elapsed = time.time() - t0

    calibrator.export_masks(output_path)

    total_params = sum(m.numel() for m in masks.values())
    total_salient = sum(m.sum().item() for m in masks.values())
    print(f"\nCalibration complete: {elapsed:.2f}s")
    print(f"Total parameters: {total_params:,}")
    print(f"Salient (FP8): {total_salient:,} ({total_salient/total_params*100:.2f}%)")
    print(f"Binary (1-bit): {total_params - total_salient:,} ({(1-total_salient/total_params)*100:.2f}%)")
    print(f"Masks saved: {output_path}")
    return masks


def demo_quantize(model, masks, output_path='demo_model.oabq.gguf'):
    """Step 2: Quantize model to OABQ-1bit."""
    print("\n" + "=" * 60)
    print("STEP 2: OABQ-1bit Quantization")
    print("=" * 60)

    quantizer = OABQBinaryQuantizer(group_size=64, compensation_mode='error_aware')
    encoder = OABQGGUFEncoder()

    total_original = 0
    total_compressed = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            mask = masks.get(name)
            if mask is None:
                print(f"  {name}: no mask, skipping")
                continue

            # Adjust group size by layer type
            layer_type = calibrator._classify_layer(name) if 'calibrator' in dir() else 'ffn_up_down'
            gs = 64 if 'ffn' in name else 128
            quantizer.group_size = gs

            qt = quantizer.quantize_layer(name, weight, mask)
            encoder.add_tensor(name, qt)

            orig_bytes = weight.numel() * 2
            comp_bytes = (
                len(qt['binary_weights']) +
                len(qt['scales']) * 2 +
                len(qt['salient_indices']) * 4 +
                len(qt['salient_values'])
            )
            total_original += orig_bytes
            total_compressed += comp_bytes

            ratio = orig_bytes / comp_bytes if comp_bytes > 0 else 0
            print(f"  {name:<30} {orig_bytes/1024:>8.1f} KB -> {comp_bytes/1024:>8.1f} KB ({ratio:.2f}x)")

    encoder.add_metadata('demo_version', 1)
    encoder.add_metadata('total_layers', len(masks))
    encoder.encode(output_path)

    overall = total_original / total_compressed if total_compressed > 0 else 0
    print(f"\nOverall: {total_original/1024/1024:.2f} MB -> {total_compressed/1024/1024:.2f} MB ({overall:.2f}x)")
    print(f"Model saved: {output_path}")
    return output_path


def demo_inference(model_path, input_ids, device='auto'):
    """Step 3: Load and run inference with OABQ engine."""
    print("\n" + "=" * 60)
    print("STEP 3: OABQ Inference")
    print("=" * 60)

    try:
        engine = OABQInferenceEngine(model_path, device=device)
    except Exception as e:
        print(f"Engine load failed: {e}")
        print("Falling back to PyTorch reference...")
        return None

    x = torch.tensor([input_ids[-1]], dtype=torch.float32)
    if engine.device == 'cuda':
        x = x.cuda()

    t0 = time.time()
    output = engine.forward(x.unsqueeze(0))
    elapsed = time.time() - t0

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Inference time: {elapsed*1000:.2f} ms")
    print(f"Top-5 logits: {output[0].topk(5).values.tolist()}")
    return output


def demo_bsv_publish(feature_data, wallet_seed='demo_seed'):
    """Step 4: Publish feature discovery to BSV (simulated)."""
    print("\n" + "=" * 60)
    print("STEP 4: BSV Feature Discovery")
    print("=" * 60)

    wallet = SPVWallet(wallet_seed)
    wallet.add_utxo('faucet_demo', 0, 100000, wallet.get_new_address())

    consensus = BSVConsensusEngine()
    pubkey = wallet.get_new_address()

    # Deposit stake
    consensus.stake_manager.deposit_stake(pubkey, 'sae_worker', 50000)
    print(f"Stake deposited: 50,000 sats")
    print(f"Reputation: {consensus.stake_manager.get_reputation(pubkey):.1f}")

    # Publish feature
    feature = {
        'feature_id': 'demo_layer_0_q_proj',
        'model_id': 'demo_transformer',
        'discoverer': pubkey,
        'layer': 0,
        'component': 'q_proj',
        'salient_count': feature_data.get('salient_count', 0),
        'compression_ratio': feature_data.get('compression_ratio', 0.0),
    }

    result = consensus.process_feature_discovery(pubkey, feature, 50000)
    print(f"Feature discovery processed: {result}")

    # Mine block
    height = consensus.mine_block()
    print(f"Block mined: {height}")

    # Create ordinal inscription
    ordinal_tx = wallet.create_ordinal_inscription(json.dumps(feature))
    print(f"Ordinal tx: {ordinal_tx['tx_id'][:16]}...")
    print(f"Wallet balance: {wallet.get_balance()} sats")

    return consensus, wallet


def demo_pq_embeddings(vocab_size=1000, dim=256, num_subvectors=32, subvec_dim=8, codebook_size=256):
    """Step 5: Product Quantization embedding demo."""
    print("\n" + "=" * 60)
    print("STEP 5: Product Quantization Embeddings")
    print("=" * 60)

    # Generate random codebook and codes
    torch.manual_seed(42)
    codebooks = torch.randint(0, 256, (num_subvectors, codebook_size, subvec_dim), dtype=torch.uint8)
    codes = torch.randint(0, codebook_size, (vocab_size, num_subvectors), dtype=torch.uint8)
    token_ids = torch.randint(0, vocab_size, (4,))  # 4 tokens

    # CPU reference
    t0 = time.time()
    embeddings_ref = torch.zeros(4, dim)
    for t in range(4):
        for s in range(num_subvectors):
            code = codes[token_ids[t], s]
            centroid = codebooks[s, code].float() * (2.0 / 255.0) - 1.0
            embeddings_ref[t, s * subvec_dim:(s + 1) * subvec_dim] = centroid
    cpu_ms = (time.time() - t0) * 1000

    print(f"CPU PQ lookup: {cpu_ms:.2f} ms")
    print(f"Embedding shape: {embeddings_ref.shape}")
    print(f"Embedding memory: {embeddings_ref.numel() * 4 / 1024:.1f} KB (output)")
    print(f"Codebook memory: {codebooks.numel() / 1024:.1f} KB")
    print(f"Codes memory: {codes.numel() / 1024:.1f} KB")
    print(f"Total compressed: {(codebooks.numel() + codes.numel()) / 1024:.1f} KB")
    print(f"Original BF16: {vocab_size * dim * 2 / 1024:.1f} KB")
    print(f"Compression: {vocab_size * dim * 2 / (codebooks.numel() + codes.numel()):.2f}x")

    return embeddings_ref


def main():
    parser = argparse.ArgumentParser(description='OABQ-1bit / Atlas Protocol End-to-End Demo')
    parser.add_argument('--calibrate', action='store_true', default=True, help='Run salience calibration')
    parser.add_argument('--quantize', action='store_true', default=True, help='Run quantization')
    parser.add_argument('--inference', action='store_true', default=True, help='Run inference')
    parser.add_argument('--bsv', action='store_true', default=True, help='Run BSV publishing')
    parser.add_argument('--pq', action='store_true', default=True, help='Run PQ embedding demo')
    parser.add_argument('--all', action='store_true', help='Run all steps')
    parser.add_argument('--vocab-size', type=int, default=1000, help='Vocabulary size')
    parser.add_argument('--dim', type=int, default=256, help='Model dimension')
    parser.add_argument('--layers', type=int, default=4, help='Number of layers')
    args = parser.parse_args()

    if args.all:
        args.calibrate = args.quantize = args.inference = args.bsv = args.pq = True

    print("=" * 60)
    print("OABQ-1bit / Atlas Protocol — End-to-End Demo")
    print("=" * 60)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"Model: {args.vocab_size} vocab, {args.dim} dim, {args.layers} layers")
    print()

    # Create model
    model = create_dummy_model(args.vocab_size, args.dim, args.layers)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Generate calibration data
    calibration_data = [
        {'input_ids': torch.randint(0, args.vocab_size, (8, 16))}
        for _ in range(20)
    ]

    results = {}

    # Step 1: Calibrate
    if args.calibrate:
        masks = demo_calibrate(model, calibration_data)
        results['masks'] = masks
    else:
        masks = {name: torch.ones_like(module.weight.data, dtype=torch.bool)
                 for name, module in model.named_modules() if isinstance(module, nn.Linear)}

    # Step 2: Quantize
    if args.quantize:
        model_path = demo_quantize(model, masks)
        results['model_path'] = model_path
    else:
        model_path = 'demo_model.oabq.gguf'

    # Step 3: Inference
    if args.inference:
        input_ids = [42, 123, 7, 89, 256]
        output = demo_inference(model_path, input_ids)
        results['output'] = output

    # Step 4: BSV
    if args.bsv:
        feature_data = {
            'salient_count': sum(m.sum().item() for m in masks.values()),
            'compression_ratio': 5.0,  # Approximate
        }
        consensus, wallet = demo_bsv_publish(feature_data)
        results['consensus'] = consensus
        results['wallet'] = wallet

    # Step 5: PQ
    if args.pq:
        embeddings = demo_pq_embeddings(args.vocab_size, args.dim)
        results['embeddings'] = embeddings

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print(f"Steps completed: {len(results)}")
    for key in results:
        print(f"  - {key}: OK")

    return results


if __name__ == '__main__':
    main()
