"""
OABQ-1bit Binary Quantizer + GGUF Encoder/Decoder v0.2
Outlier-Aware Binary Quantization for LLMs

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import torch
import struct
import numpy as np
from typing import Dict, List
from pathlib import Path


class OABQBinaryQuantizer:
    """
    Outlier-Aware Binary Quantizer.

    Takes salience masks and produces:
    - Binary weights (1-bit, packed in uint8)
    - FP8 salient weights (sparse)
    - Group scales (FP16 per group)
    - Error-compensated scaling
    """

    def __init__(self, group_size=128, compensation_mode='error_aware'):
        self.group_size = group_size
        self.compensation_mode = compensation_mode

    def _fp32_to_fp8(self, x):
        max_val = 448.0
        x = torch.clamp(x, -max_val, max_val)
        return torch.round(x / (max_val / 127.0)).to(torch.int8)

    def _fp8_to_fp32(self, x):
        return x.float() * (448.0 / 127.0)

    def quantize_layer(self, name, weight, salience_mask):
        W = weight.float()
        mask = salience_mask
        rows, cols = W.shape
        num_groups = (cols + self.group_size - 1) // self.group_size

        binary_weights = []
        scales = []
        salient_indices = []
        salient_values = []

        for r in range(rows):
            row = W[r]
            row_mask = mask[r]
            for g in range(num_groups):
                g_start = g * self.group_size
                g_end = min(g_start + self.group_size, cols)
                group = row[g_start:g_end]
                group_mask = row_mask[g_start:g_end]
                salient_vals = group[group_mask]
                non_salient = group[~group_mask]

                if self.compensation_mode == 'error_aware':
                    total_mass = row.abs().sum()
                    salient_mass = salient_vals.abs().sum() if len(salient_vals) > 0 else 0
                    missing_mass = total_mass - salient_mass
                    if len(non_salient) > 0:
                        alpha = missing_mass / len(non_salient)
                        alpha_naive = non_salient.abs().mean()
                        alpha = torch.clamp(alpha, alpha_naive * 0.5, alpha_naive * 2.0)
                    else:
                        alpha = torch.tensor(0.0)
                else:
                    alpha = non_salient.abs().mean() if len(non_salient) > 0 else torch.tensor(0.0)

                scales.append(alpha.item())

                group_binary = torch.zeros(g_end - g_start, dtype=torch.int8)
                if len(non_salient) > 0:
                    binary = torch.sign(non_salient).to(torch.int8)
                    binary_packed = ((binary + 1) / 2).to(torch.int8)
                    non_salient_pos = torch.nonzero(~group_mask, as_tuple=False).flatten()
                    for i, pos in enumerate(non_salient_pos[:len(binary_packed)]):
                        group_binary[pos] = binary_packed[i]

                bits = group_binary.to(torch.uint8)
                for i in range(0, len(bits), 8):
                    byte = 0
                    for j in range(8):
                        if i + j < len(bits):
                            byte |= (bits[i + j].item() << j)
                    binary_weights.append(byte)

                if len(salient_vals) > 0:
                    salient_pos = torch.nonzero(group_mask, as_tuple=False).flatten()
                    for i, pos in enumerate(salient_pos):
                        global_idx = r * cols + g_start + pos.item()
                        salient_indices.append(global_idx)
                        salient_values.append(self._fp32_to_fp8(salient_vals[i].unsqueeze(0)).item())

        return {
            'binary_weights': np.array(binary_weights, dtype=np.uint8),
            'scales': np.array(scales, dtype=np.float16),
            'salient_indices': np.array(salient_indices, dtype=np.uint32),
            'salient_values': np.array(salient_values, dtype=np.int8),
            'metadata': {
                'name': name, 'shape': list(W.shape), 'group_size': self.group_size,
                'compensation_mode': self.compensation_mode, 'num_groups': num_groups,
                'total_params': W.numel(), 'salient_count': len(salient_indices),
                'binary_count': W.numel() - len(salient_indices),
            }
        }

    def dequantize_layer(self, quantized):
        meta = quantized['metadata']
        rows, cols = meta['shape']
        group_size = meta['group_size']
        num_groups = meta['num_groups']
        W = torch.zeros(rows, cols, dtype=torch.float32)

        for idx, val in zip(quantized['salient_indices'], quantized['salient_values']):
            W.view(-1)[idx] = self._fp8_to_fp32(torch.tensor(val)).item()

        binary_weights = quantized['binary_weights']
        scales = quantized['scales']
        scale_idx = 0
        for r in range(rows):
            for g in range(num_groups):
                g_start = g * group_size
                g_end = min(g_start + group_size, cols)
                alpha = scales[scale_idx]; scale_idx += 1
                num_bits = g_end - g_start
                num_bytes = (num_bits + 7) // 8
                byte_start = (r * num_groups + g) * num_bytes
                bytes_data = binary_weights[byte_start:byte_start + num_bytes]
                for i in range(num_bits):
                    bit = (bytes_data[i // 8] >> (i % 8)) & 1
                    w = alpha * (2.0 * bit - 1.0)
                    idx = r * cols + g_start + i
                    if W.view(-1)[idx] == 0:
                        W.view(-1)[idx] = w
        return W

    def compute_compression_ratio(self, quantized):
        meta = quantized['metadata']
        total = meta['total_params']
        original_bytes = total * 2
        compressed = (len(quantized['binary_weights']) + 
                     len(quantized['scales']) * 2 + 
                     len(quantized['salient_indices']) * 4 + 
                     len(quantized['salient_values']))
        return original_bytes / compressed


class OABQGGUFEncoder:
    """OABQ-GGUF File Format Encoder"""

    GGUF_MAGIC = b'GGUF'
    GGUF_VERSION = 3
    BLOCK_TYPE_BINARY = 0x01

    def __init__(self):
        self.tensors = []
        self.metadata = {}

    def add_tensor(self, name, quantized):
        self.tensors.append((name, quantized))

    def add_metadata(self, key, value):
        self.metadata[key] = value

    def encode(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(self.GGUF_MAGIC)
            f.write(struct.pack('<I', self.GGUF_VERSION))
            f.write(struct.pack('<I', len(self.metadata)))

            for key, value in self.metadata.items():
                kb = key.encode('utf-8')
                f.write(struct.pack('<I', len(kb)) + kb)
                if isinstance(value, int):
                    f.write(struct.pack('<B', 0) + struct.pack('<i', value))
                elif isinstance(value, float):
                    f.write(struct.pack('<B', 1) + struct.pack('<f', value))
                elif isinstance(value, str):
                    vb = value.encode('utf-8')
                    f.write(struct.pack('<B', 2) + struct.pack('<I', len(vb)) + vb)

            f.write(struct.pack('<I', len(self.tensors)))

            tensor_data = []
            for name, quantized in self.tensors:
                meta = quantized['metadata']
                nb = name.encode('utf-8')
                f.write(struct.pack('<I', len(nb)) + nb)
                shape = meta['shape']
                f.write(struct.pack('<I', len(shape)))
                for dim in shape:
                    f.write(struct.pack('<I', dim))
                f.write(struct.pack('<B', self.BLOCK_TYPE_BINARY))
                offset_pos = f.tell()
                f.write(struct.pack('<Q', 0))
                data = self._pack_tensor_data(quantized)
                f.write(struct.pack('<Q', len(data)))
                tensor_data.append((offset_pos, data))

            for offset_pos, data in tensor_data:
                current = f.tell()
                f.seek(offset_pos)
                f.write(struct.pack('<Q', current))
                f.seek(current)
                f.write(data)
        print(f"Encoded GGUF: {path} ({path.stat().st_size / 1024**2:.3f} MB)")

    def _pack_tensor_data(self, quantized):
        meta = quantized['metadata']
        header = struct.pack('<IIII', meta['total_params'], meta['group_size'], 
                             meta['num_groups'], meta['salient_count'])
        mb = meta['compensation_mode'].encode('utf-8')
        header += struct.pack('<I', len(mb)) + mb
        bd = quantized['binary_weights'].tobytes()
        header += struct.pack('<I', len(bd)) + bd
        sd = quantized['scales'].tobytes()
        header += struct.pack('<I', len(sd)) + sd
        id = quantized['salient_indices'].tobytes()
        header += struct.pack('<I', len(id)) + id
        vd = quantized['salient_values'].tobytes()
        header += struct.pack('<I', len(vd)) + vd
        return header


class OABQGGUFDecoder:
    """Decode OABQ-GGUF files back to quantized tensors."""

    def decode(self, path):
        tensors = {}
        with open(path, 'rb') as f:
            assert f.read(4) == b'GGUF'
            struct.unpack('<I', f.read(4))[0]
            meta_count = struct.unpack('<I', f.read(4))[0]
            for _ in range(meta_count):
                kl = struct.unpack('<I', f.read(4))[0]
                key = f.read(kl).decode('utf-8')
                tid = struct.unpack('<B', f.read(1))[0]
                if tid == 0: f.read(4)
                elif tid == 1: f.read(4)
                elif tid == 2: f.read(struct.unpack('<I', f.read(4))[0])

            tc = struct.unpack('<I', f.read(4))[0]
            for _ in range(tc):
                nl = struct.unpack('<I', f.read(4))[0]
                name = f.read(nl).decode('utf-8')
                nd = struct.unpack('<I', f.read(4))[0]
                shape = [struct.unpack('<I', f.read(4))[0] for _ in range(nd)]
                f.read(1)
                offset = struct.unpack('<Q', f.read(8))[0]
                size = struct.unpack('<Q', f.read(8))[0]
                cur = f.tell()
                f.seek(offset)
                data = f.read(size)
                f.seek(cur)
                tensors[name] = self._unpack(data, shape)
        return tensors

    def _unpack(self, data, shape):
        idx = 0
        tp = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        gs = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        ng = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        sc = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        ml = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        cm = data[idx:idx+ml].decode('utf-8'); idx += ml
        bl = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        bw = np.frombuffer(data[idx:idx+bl], dtype=np.uint8); idx += bl
        sl = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        scs = np.frombuffer(data[idx:idx+sl], dtype=np.float16); idx += sl
        il = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        si = np.frombuffer(data[idx:idx+il], dtype=np.uint32); idx += il
        vl = struct.unpack('<I', data[idx:idx+4])[0]; idx += 4
        sv = np.frombuffer(data[idx:idx+vl], dtype=np.int8); idx += vl
        return {'binary_weights': bw, 'scales': scs, 'salient_indices': si, 
                'salient_values': sv, 'metadata': {'shape': shape, 'group_size': gs, 
                'num_groups': ng, 'total_params': tp, 'salient_count': sc, 'compensation_mode': cm}}


if __name__ == '__main__':
    torch.manual_seed(42)
    W = torch.randn(64, 512) * 0.01
    W[0, 0] = 0.5; W[0, 1] = -0.4; W[30, 100] = 0.8; W[50, 200] = -0.6

    mask = torch.zeros_like(W, dtype=torch.bool)
    flat = mask.flatten()
    flat[torch.randperm(W.numel())[:int(W.numel() * 0.05)]] = True
    mask = flat.reshape(W.shape)

    quantizer = OABQBinaryQuantizer(group_size=64, compensation_mode='error_aware')
    quantized = quantizer.quantize_layer('test_layer', W, mask)

    W_recon = quantizer.dequantize_layer(quantized)
    mse = ((W - W_recon) ** 2).mean().item()
    print(f"MSE: {mse:.8f}")
    print(f"Compression: {quantizer.compute_compression_ratio(quantized):.2f}x")

    encoder = OABQGGUFEncoder()
    encoder.add_tensor('test_layer', quantized)
    encoder.add_metadata('oabq_version', 1)
    encoder.encode('test_model.oabq.gguf')

    decoder = OABQGGUFDecoder()
    decoded = decoder.decode('test_model.oabq.gguf')
    W_rt = quantizer.dequantize_layer(decoded['test_layer'])
    rt_mse = ((W_recon - W_rt) ** 2).mean().item()
    print(f"Round-trip MSE: {rt_mse:.2e}")
