"""
OABQ-1bit Inference Engine v0.4
Minimal inference engine for OABQ-quantized models.
Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path

from oabq.quantizer import OABQGGUFDecoder

try:
    import oabq_cuda
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False
    oabq_cuda = None


class OABQLinear(nn.Module):
    """Linear layer with OABQ-1bit quantized weights."""

    def __init__(self, quantized: Dict, use_cuda: bool = True):
        super().__init__()
        self.q = quantized
        self.meta = quantized['metadata']
        self.shape = tuple(self.meta['shape'])
        self.group_size = self.meta['group_size']
        self.use_cuda = use_cuda and HAS_CUDA
        self._build_lut()

    def _build_lut(self):
        rows = self.shape[0]
        K = self.shape[1]
        self.lut = [[] for _ in range(rows)]
        for idx, val in zip(self.q['salient_indices'], self.q['salient_values']):
            self.lut[idx // K].append((idx % K, val))

    def _dequantize(self) -> torch.Tensor:
        M, K = self.shape
        W = torch.zeros(M, K, dtype=torch.float32)
        bw = self.q['binary_weights']
        sc = self.q['scales']
        ng = self.meta['num_groups']

        # Salient weights
        for r in range(M):
            for col, val in self.lut[r]:
                W[r, col] = float(val) * (448.0 / 127.0)

        # Binary weights
        si = 0
        for r in range(M):
            for g in range(ng):
                gs = g * self.group_size
                ge = min(gs + self.group_size, K)
                alpha = float(sc[si]); si += 1
                nb = (ge - gs + 7) // 8
                bs = (r * ng + g) * nb
                bd = bw[bs:bs + nb]
                for i in range(ge - gs):
                    bit = (bd[i // 8] >> (i % 8)) & 1
                    w = alpha * (2.0 * bit - 1.0)
                    if W[r, gs + i] == 0:
                        W[r, gs + i] = w
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self._dequantize().to(x.device)
        return F.linear(x, W)


class OABQInferenceEngine:
    """Minimal inference engine loading OABQ-GGUF models."""

    def __init__(self, model_path: str, device: str = 'auto'):
        if device == 'auto':
            device = 'cuda' if HAS_CUDA else 'cpu'
        self.device = device

        # Load GGUF
        decoder = OABQGGUFDecoder()
        self.tensors = decoder.decode(model_path)
        print(f"Loaded {len(self.tensors)} tensors from {model_path}")

        self.layers: Dict[str, OABQLinear] = {}
        for name, qt in self.tensors.items():
            self.layers[name] = OABQLinear(qt, use_cuda=HAS_CUDA).to(device)
            print(f"  {name}: {qt['metadata']['shape']} -> {qt['metadata']['compensation_mode']}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        # Simple sequential forward through all layers
        for name, layer in self.layers.items():
            x = layer(x)
            if 'norm' not in name.lower() and 'embed' not in name.lower():
                x = F.relu(x)  # simplified activation
        return x

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 10) -> List[int]:
        """Greedy generation (simplified)."""
        tokens = input_ids.tolist()
        for _ in range(max_new_tokens):
            x = torch.tensor([tokens[-1]], dtype=torch.float32).to(self.device)
            logits = self.forward(x)
            next_token = int(torch.argmax(logits))
            tokens.append(next_token)
        return tokens


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m oabq.inference <model.oabq.gguf>")
        sys.exit(1)

    model_path = sys.argv[1]
    engine = OABQInferenceEngine(model_path)

    # Test forward pass
    x = torch.randn(1, engine.layers[list(engine.layers.keys())[0]].shape[1])
    y = engine.forward(x)
    print(f"Output shape: {y.shape}")
    print(f"Output sample: {y[0, :5].tolist()}")
