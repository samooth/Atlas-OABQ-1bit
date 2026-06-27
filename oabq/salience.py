"""
OABQ-1bit SalienceCalibrator v0.1
Outlier-Aware Binary Quantization for LLMs

Identifies which weights must be preserved in FP8 vs. quantized to 1-bit binary.
Uses Hessian-aware gradient sensitivity estimation with layer-adaptive sparsity.

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
import json
from pathlib import Path


class SalienceCalibrator:
    """
    Outlier-Aware Binary Quantization (OABQ) Salience Calibrator.

    Identifies which weights must be preserved in high precision (FP8)
    and which can be aggressively quantized to 1-bit binary, using
    Hessian-aware gradient sensitivity estimation.

    Usage:
        calibrator = SalienceCalibrator(model, target_sparsity=0.92)
        masks = calibrator.calibrate(calibration_data, num_samples=2048)
        calibrator.export_masks("salience_masks.pt")
    """

    # Layer-type adaptive sparsity: fraction of weights to BINARIZE
    LAYER_TYPE_SPARSITY = {
        'embedding': 0.0,
        'lm_head': 0.0,
        'router': 0.0,
        'shared_expert': 0.30,
        'delta_gate': 0.50,
        'attention_o_proj': 0.70,
        'attention_qkv': 0.90,
        'ffn_up_down': 0.95,
        'expert': 0.95,
        'mtp': 0.50,
    }

    def __init__(
        self,
        model: nn.Module,
        target_sparsity: float = 0.92,
        use_layer_adaptive: bool = True,
        gradient_method: str = 'fisher',
        fisher_samples: int = 2048,
        device: str = 'cuda'
    ):
        self.model = model
        self.target_sparsity = target_sparsity
        self.use_layer_adaptive = use_layer_adaptive
        self.gradient_method = gradient_method
        self.fisher_samples = fisher_samples
        self.device = device
        self.salience_masks: Dict[str, torch.Tensor] = {}
        self.salience_scores: Dict[str, torch.Tensor] = {}
        self.layer_stats: Dict[str, Dict] = {}

    def _classify_layer(self, name: str) -> str:
        """Classify layer by name to determine its type and sparsity target."""
        name_lower = name.lower()

        if 'embed' in name_lower or 'token' in name_lower:
            return 'embedding'
        elif 'lm_head' in name_lower or 'output' in name_lower:
            return 'lm_head'
        elif 'router' in name_lower or 'gate' in name_lower:
            if 'ffn' in name_lower or 'expert' in name_lower:
                return 'expert'
            return 'router'
        elif 'shared_expert' in name_lower:
            return 'shared_expert'
        elif 'mtp' in name_lower or 'multi_token' in name_lower:
            return 'mtp'
        elif 'delta' in name_lower:
            if 'gate' in name_lower:
                return 'delta_gate'
            return 'attention_qkv'
        elif 'o_proj' in name_lower or 'out_proj' in name_lower:
            return 'attention_o_proj'
        elif any(x in name_lower for x in ['q_proj', 'k_proj', 'v_proj', 'query', 'key', 'value']):
            return 'attention_qkv'
        elif 'expert' in name_lower:
            return 'expert'
        elif any(x in name_lower for x in ['up_proj', 'down_proj', 'gate_proj', 'fc1', 'fc2']):
            return 'ffn_up_down'
        else:
            return 'ffn_up_down'

    def _compute_fisher_salience(
        self,
        weight: torch.Tensor,
        module: nn.Module,
        calibration_batches: List[Dict],
        num_samples: int
    ) -> torch.Tensor:
        """Compute salience via Fisher Information approximation."""
        fisher_acc = torch.zeros_like(weight)
        sample_count = 0

        original_requires_grad = weight.requires_grad
        weight.requires_grad = True

        for batch in calibration_batches[:num_samples]:
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(self.device)

            self.model.zero_grad()

            try:
                if 'input_ids' in batch:
                    output = self.model(**batch)
                    logits = output.logits if hasattr(output, 'logits') else output[0]
                else:
                    output = self.model(batch)
                    logits = output

                rademacher = torch.randint(0, 2, logits.shape, device=logits.device) * 2 - 1
                loss = (logits * rademacher).pow(2).mean()
                loss.backward()

                if weight.grad is not None:
                    fisher_acc += weight.grad.pow(2)
                    sample_count += 1

            except Exception as e:
                print(f"  Warning: batch failed ({e}), skipping...")
                continue

        weight.requires_grad = original_requires_grad

        if sample_count > 0:
            fisher_acc /= sample_count

        salience = weight.abs() * fisher_acc.sqrt()
        return salience

    def _compute_magnitude_salience(self, weight: torch.Tensor) -> torch.Tensor:
        """Simple magnitude-based salience (fallback)."""
        return weight.abs()

    def _compute_activation_salience(
        self,
        weight: torch.Tensor,
        module: nn.Module,
        calibration_batches: List[Dict],
        num_samples: int
    ) -> torch.Tensor:
        """Activation-based salience."""
        activations = []

        def hook_fn(module, input, output):
            if isinstance(input, tuple):
                activations.append(input[0].detach().clone())
            else:
                activations.append(input.detach().clone())

        handle = module.register_forward_hook(hook_fn)

        for batch in calibration_batches[:num_samples]:
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(self.device)

            with torch.no_grad():
                try:
                    self.model(**batch) if 'input_ids' in batch else self.model(batch)
                except:
                    pass

        handle.remove()

        if not activations:
            return weight.abs()

        avg_act = torch.stack(activations).abs().mean(dim=0).mean(dim=0)

        if avg_act.numel() == weight.shape[1]:
            salience = weight.abs() * avg_act.unsqueeze(0)
        else:
            salience = weight.abs()

        return salience

    def calibrate(
        self,
        calibration_data: List[Dict],
        num_samples: Optional[int] = None,
        progress: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Main calibration loop. Computes salience masks for all Linear layers."""
        if num_samples is None:
            num_samples = self.fisher_samples

        num_samples = min(num_samples, len(calibration_data))

        if progress:
            print(f"[SalienceCalibrator] Starting calibration...")
            print(f"  Model: {self.model.__class__.__name__}")
            print(f"  Method: {self.gradient_method}")
            print(f"  Samples: {num_samples}")
            print(f"  Device: {self.device}")
            print(f"  Layer-adaptive: {self.use_layer_adaptive}")
            print()

        linear_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                linear_layers.append((name, module))

        if progress:
            print(f"Found {len(linear_layers)} Linear layers to calibrate.")
            print()

        for idx, (name, module) in enumerate(linear_layers):
            weight = module.weight.data
            layer_type = self._classify_layer(name)

            if self.use_layer_adaptive:
                target_sparsity = self.LAYER_TYPE_SPARSITY.get(layer_type, 0.95)
            else:
                target_sparsity = self.target_sparsity

            if progress:
                print(f"[{idx+1}/{len(linear_layers)}] {name}")
                print(f"    Type: {layer_type}, Target sparsity: {target_sparsity:.2%}")

            if self.gradient_method == 'fisher':
                salience = self._compute_fisher_salience(
                    weight, module, calibration_data, num_samples
                )
            elif self.gradient_method == 'activation':
                salience = self._compute_activation_salience(
                    weight, module, calibration_data, num_samples
                )
            else:
                salience = self._compute_magnitude_salience(weight)

            flat_salience = salience.flatten()
            k = int((1.0 - target_sparsity) * flat_salience.numel())
            k = max(1, min(k, flat_salience.numel() - 1))

            if k >= flat_salience.numel():
                threshold = flat_salience.max() + 1.0
            else:
                threshold = torch.kthvalue(flat_salience, k).values

            mask = salience > threshold

            if layer_type in ('embedding', 'lm_head', 'router'):
                mask = torch.ones_like(weight, dtype=torch.bool)

            self.salience_masks[name] = mask
            self.salience_scores[name] = salience

            salient_count = mask.sum().item()
            total_count = mask.numel()
            actual_sparsity = 1.0 - (salient_count / total_count)

            self.layer_stats[name] = {
                'layer_type': layer_type,
                'target_sparsity': target_sparsity,
                'actual_sparsity': actual_sparsity,
                'salient_count': salient_count,
                'total_count': total_count,
                'threshold': threshold.item(),
                'salience_mean': salience.mean().item(),
                'salience_max': salience.max().item(),
            }

            if progress:
                print(f"    Salient: {salient_count}/{total_count} ({actual_sparsity:.2%} binary)")
                print(f"    Threshold: {threshold:.6f}, Mean salience: {salience.mean():.6f}")
                print()

        if progress:
            self._print_summary()

        return self.salience_masks

    def _print_summary(self):
        """Print calibration summary statistics."""
        print("=" * 60)
        print("CALIBRATION SUMMARY")
        print("=" * 60)

        total_params = 0
        total_salient = 0

        by_type = {}
        for name, stats in self.layer_stats.items():
            ltype = stats['layer_type']
            if ltype not in by_type:
                by_type[ltype] = {'params': 0, 'salient': 0}
            by_type[ltype]['params'] += stats['total_count']
            by_type[ltype]['salient'] += stats['salient_count']
            total_params += stats['total_count']
            total_salient += stats['salient_count']

        print(f"\nTotal parameters: {total_params:,}")
        print(f"Salient (FP8): {total_salient:,} ({total_salient/total_params:.2%})")
        print(f"Binary (1-bit): {total_params - total_salient:,} ({1 - total_salient/total_params:.2%})")
        print()

        print("By layer type:")
        print(f"{'Type':<20} {'Params':>12} {'Salient':>12} {'Binary %':>10}")
        print("-" * 60)
        for ltype in sorted(by_type.keys()):
            p = by_type[ltype]['params']
            s = by_type[ltype]['salient']
            b = 1.0 - s/p
            print(f"{ltype:<20} {p:>12,} {s:>12,} {b:>10.2%}")

        print()
        print("=" * 60)

    def export_masks(self, path: str, format: str = 'torch'):
        """Export salience masks to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == 'torch':
            torch.save({
                'masks': self.salience_masks,
                'scores': self.salience_scores,
                'stats': self.layer_stats,
                'config': {
                    'target_sparsity': self.target_sparsity,
                    'use_layer_adaptive': self.use_layer_adaptive,
                    'gradient_method': self.gradient_method,
                }
            }, path)
            print(f"Exported to {path} ({path.stat().st_size / 1024**2:.1f} MB)")

        elif format == 'json':
            export_data = {
                'config': {
                    'target_sparsity': self.target_sparsity,
                    'use_layer_adaptive': self.use_layer_adaptive,
                    'gradient_method': self.gradient_method,
                },
                'layers': {}
            }
            for name, stats in self.layer_stats.items():
                mask = self.salience_masks[name]
                export_data['layers'][name] = {
                    'stats': stats,
                    'mask_shape': list(mask.shape),
                    'mask_density': mask.float().mean().item(),
                }
            with open(path, 'w') as f:
                json.dump(export_data, f, indent=2)
            print(f"Exported metadata to {path}")

        else:
            raise ValueError(f"Unknown format: {format}")

    def load_masks(self, path: str):
        """Load previously exported masks."""
        data = torch.load(path, map_location='cpu')
        self.salience_masks = data['masks']
        self.salience_scores = data.get('scores', {})
        self.layer_stats = data.get('stats', {})
        print(f"Loaded {len(self.salience_masks)} masks from {path}")

    def get_binary_mask(self, name: str) -> torch.Tensor:
        """Get the binary mask (False = binarize, True = keep) for a layer."""
        return ~self.salience_masks[name]

    def get_salient_indices(self, name: str) -> torch.Tensor:
        """Get flat indices of salient weights for efficient sparse storage."""
        mask = self.salience_masks[name]
        return torch.nonzero(mask.flatten(), as_tuple=False).flatten()


if __name__ == '__main__':
    # Quick test with a simple model
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(100, 64)
            self.fc1 = nn.Linear(64, 128)
            self.fc2 = nn.Linear(128, 64)
            self.head = nn.Linear(64, 10)

        def forward(self, x):
            x = self.embed(x).mean(dim=1)
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.head(x)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TestModel().to(device).eval()

    # Generate dummy data
    batches = [{'input_ids': torch.randint(0, 100, (8, 16))} for _ in range(20)]

    calibrator = SalienceCalibrator(model, gradient_method='magnitude', device=device)
    masks = calibrator.calibrate(batches, num_samples=20)
    calibrator.export_masks('salience_masks.pt')

    print("\nDone! Test successful.")
