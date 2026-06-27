"""
Atlas Feature Exporter for SAE-Lens

Converts SAE-Lens trained sparse autoencoders into Atlas Protocol
feature records with automated labeling, activation statistics,
and causal validation metadata.

Usage:
    from atlas_sae_lens import AtlasFeatureExporter
    from sae_lens import SAE

    sae = SAE.load_from_pretrained("path/to/sae")
    exporter = AtlasFeatureExporter(model, tokenizer)

    records = exporter.export_features(sae, layer_id=20)
    exporter.save_atlas_json(records, "features_layer_20.json")
"""

import json
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import numpy as np
from transformers import PreTrainedTokenizer


try:
    from sae_lens import SAE
    HAS_SAE_LENS = True
except ImportError:
    HAS_SAE_LENS = False
    SAE = None


try:
    from transformer_lens import HookedTransformer
    HAS_TL = True
except ImportError:
    HAS_TL = False
    HookedTransformer = None


@dataclass
class AtlasFeatureRecord:
    """
    Single feature record in Atlas Protocol format.

    Maps to Hypercore feature-dict-v1 feed block and BSV
    FEATURE_DISCOVERY ordinal transaction.
    """
    feature_id: str           # "layer_{L}_feature_{N}"
    layer_id: int
    feature_index: int
    model_id: str

    # Decoder direction (the feature vector)
    decoder_direction: List[float]  # Normalized direction vector
    decoder_norm: float

    # Activation statistics
    max_activation: float
    mean_activation: float
    activation_frequency: float  # fraction of tokens that activate

    # Top activating contexts
    top_contexts: List[Dict[str, Any]]  # [{"context": str, "activation": float, "token_position": int}]

    # Automated label (from LLM or heuristic)
    auto_label: Optional[str] = None
    auto_label_confidence: float = 0.0

    # Causal validation status
    causally_validated: bool = False
    validation_score: float = 0.0  # degradation score from ablation

    # Atlas metadata
    discoverer_pubkey: str = ""
    discovery_timestamp: float = 0.0
    sae_checkpoint_hash: str = ""

    # Cross-layer circuit links (populated by CircuitMapper)
    upstream_features: List[str] = None  # feature_ids that causally influence this one
    downstream_features: List[str] = None  # feature_ids this one causally influences

    def __post_init__(self):
        if self.upstream_features is None:
            self.upstream_features = []
        if self.downstream_features is None:
            self.downstream_features = []
        if self.discovery_timestamp == 0.0:
            self.discovery_timestamp = time.time()

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_hypercore_block(self) -> Dict:
        """Format for Hypercore feature-dict-v1 feed."""
        return {
            "header": {
                "block_version": 1,
                "feature_id": self.feature_id,
                "layer_id": self.layer_id,
                "feature_index": self.feature_index,
                "discoverer_pubkey": self.discoverer_pubkey,
                "discovery_timestamp": int(self.discovery_timestamp),
            },
            "payload": {
                "decoder_direction": self.decoder_direction,
                "decoder_norm": self.decoder_norm,
                "max_activation": self.max_activation,
                "mean_activation": self.mean_activation,
                "activation_frequency": self.activation_frequency,
                "top_activations": self.top_contexts[:10],  # Top 10
                "auto_label": self.auto_label,
                "auto_label_confidence": self.auto_label_confidence,
                "causally_validated": self.causally_validated,
                "validation_score": self.validation_score,
            },
            "proof": {
                "sae_checkpoint_hash": self.sae_checkpoint_hash,
                "signature": "",  # To be filled by node
            }
        }

    def to_bsv_payload(self) -> Dict:
        """Format for BSV FEATURE_DISCOVERY ordinal inscription."""
        return {
            "type": "feature_discovery",
            "model_id": self.model_id,
            "feature_id": self.feature_id,
            "layer": self.layer_id,
            "index": self.feature_index,
            "label": self.auto_label or "",
            "confidence": self.auto_label_confidence,
            "validated": self.causally_validated,
            "discoverer": self.discoverer_pubkey,
            "timestamp": int(self.discovery_timestamp),
        }


class AtlasFeatureExporter:
    """
    Export SAE-Lens features to Atlas Protocol format.

    Supports:
      - Automated feature labeling via LLM (optional)
      - Activation statistics computation
      - Top-context extraction
      - Batch export with progress tracking
    """

    def __init__(
        self,
        model,
        tokenizer: PreTrainedTokenizer,
        model_id: str = "unknown",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.device = device

        if not HAS_SAE_LENS:
            raise ImportError("sae-lens is required. Install: pip install sae-lens")

    def compute_feature_statistics(
        self,
        sae,
        activation_store,
        num_batches: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute per-feature activation statistics.

        Returns:
            max_activations: [n_features]
            mean_activations: [n_features]
            frequencies: [n_features] (fraction of samples where feature > 0)
        """
        n_features = sae.cfg.d_sae
        max_acts = np.zeros(n_features, dtype=np.float32)
        sum_acts = np.zeros(n_features, dtype=np.float32)
        count_acts = np.zeros(n_features, dtype=np.int64)
        total_samples = 0

        for i in range(num_batches):
            batch = activation_store.next_batch()
            _, feature_acts, _, _, _ = sae(batch)

            # feature_acts: [batch_size, n_features]
            acts = feature_acts.detach().cpu().numpy()

            max_acts = np.maximum(max_acts, acts.max(axis=0))
            sum_acts += acts.sum(axis=0)
            count_acts += (acts > 0).sum(axis=0)
            total_samples += acts.shape[0]

        mean_acts = sum_acts / total_samples
        frequencies = count_acts / total_samples

        return max_acts, mean_acts, frequencies

    def extract_top_contexts(
        self,
        sae,
        activation_store,
        feature_indices: List[int],
        num_examples: int = 100,
        max_context_length: int = 128,
    ) -> Dict[int, List[Dict]]:
        """
        Extract top-activating contexts for specific features.

        Returns:
            {feature_index: [{"context": str, "activation": float, "token_position": int}, ...]}
        """
        n_features = sae.cfg.d_sae
        feature_indices = set(feature_indices)

        # Collect top activations per feature
        top_acts = {idx: [] for idx in feature_indices}  # List of (activation, context, pos)

        for _ in range(num_examples):
            batch_tokens = activation_store.next_batch()

            # Get model activations and SAE features
            with torch.no_grad():
                _, cache = self.model.run_with_cache(batch_tokens)
                # Assuming SAE is hooked at specific layer
                # This is simplified — actual implementation depends on SAE-Lens hooking

                # Get SAE activations
                _, feature_acts, _, _, _ = sae(cache)

                # For each feature of interest, find max activating tokens
                for idx in feature_indices:
                    acts = feature_acts[:, idx].cpu().numpy()
                    max_pos = acts.argmax()
                    max_val = acts[max_pos]

                    # Decode context around max_pos
                    tokens = batch_tokens[max_pos].cpu().tolist()
                    context = self.tokenizer.decode(tokens, skip_special_tokens=True)

                    top_acts[idx].append({
                        "activation": float(max_val),
                        "context": context[:max_context_length],
                        "token_position": int(max_pos),
                    })

        # Sort by activation and keep top N
        result = {}
        for idx in feature_indices:
            sorted_acts = sorted(top_acts[idx], key=lambda x: x["activation"], reverse=True)
            result[idx] = sorted_acts[:20]  # Top 20

        return result

    def auto_label_feature(
        self,
        top_contexts: List[Dict],
        llm_labeler = None,
    ) -> Tuple[str, float]:
        """
        Generate automated label for a feature based on top contexts.

        If llm_labeler is provided (a callable that takes contexts and returns label),
        uses it. Otherwise uses simple heuristic.

        Returns: (label, confidence)
        """
        if llm_labeler is not None:
            try:
                label = llm_labeler(top_contexts)
                return label, 0.8  # High confidence for LLM labels
            except Exception:
                pass

        # Heuristic: extract common tokens / patterns
        contexts = [ctx["context"] for ctx in top_contexts[:5]]

        # Simple heuristic: look for repeated words
        words = []
        for ctx in contexts:
            words.extend(ctx.lower().split())

        from collections import Counter
        word_counts = Counter(words)
        common = word_counts.most_common(3)

        if common and common[0][1] >= 2:
            label = f"Related to: {', '.join([w for w, c in common])}"
            confidence = min(0.7, common[0][1] / len(contexts))
        else:
            label = "Unlabeled"
            confidence = 0.0

        return label, confidence

    def export_features(
        self,
        sae,
        layer_id: int,
        activation_store,
        num_features: Optional[int] = None,
        num_batches_stats: int = 100,
        num_examples_contexts: int = 100,
        llm_labeler = None,
        discoverer_pubkey: str = "",
        checkpoint_hash: str = "",
    ) -> List[AtlasFeatureRecord]:
        """
        Export all (or top N) features from an SAE to Atlas records.

        Args:
            sae: Trained SAE from sae-lens
            layer_id: Layer index this SAE was trained on
            activation_store: SAE-Lens activation store for sampling
            num_features: Number of features to export (None = all)
            num_batches_stats: Batches for statistics computation
            num_examples_contexts: Examples for top-context extraction
            llm_labeler: Optional callable for automated labeling
            discoverer_pubkey: BSV pubkey of discoverer
            checkpoint_hash: Hash of SAE checkpoint

        Returns:
            List of AtlasFeatureRecord
        """
        n_features = sae.cfg.d_sae
        if num_features is None or num_features > n_features:
            num_features = n_features

        print(f"[AtlasExporter] Exporting {num_features} features from layer {layer_id}...")

        # 1. Compute statistics for all features
        print("  Computing activation statistics...")
        max_acts, mean_acts, freqs = self.compute_feature_statistics(
            sae, activation_store, num_batches_stats
        )

        # 2. Select top features by max activation (or all)
        top_indices = np.argsort(max_acts)[::-1][:num_features]

        # 3. Extract top contexts for selected features
        print(f"  Extracting top contexts for {len(top_indices)} features...")
        top_contexts = self.extract_top_contexts(
            sae, activation_store, top_indices.tolist(), num_examples_contexts
        )

        # 4. Get decoder directions
        decoder_weights = sae.W_dec.detach().cpu().numpy()  # [n_features, d_model]
        decoder_norms = np.linalg.norm(decoder_weights, axis=1)

        # 5. Build records
        records = []
        for idx in top_indices:
            idx = int(idx)

            # Auto-label
            contexts = top_contexts.get(idx, [])
            label, confidence = self.auto_label_feature(contexts, llm_labeler)

            # Normalize decoder direction
            direction = decoder_weights[idx]
            if decoder_norms[idx] > 0:
                direction = direction / decoder_norms[idx]

            record = AtlasFeatureRecord(
                feature_id=f"layer_{layer_id}_feature_{idx}",
                layer_id=layer_id,
                feature_index=idx,
                model_id=self.model_id,
                decoder_direction=direction.tolist(),
                decoder_norm=float(decoder_norms[idx]),
                max_activation=float(max_acts[idx]),
                mean_activation=float(mean_acts[idx]),
                activation_frequency=float(freqs[idx]),
                top_contexts=contexts,
                auto_label=label,
                auto_label_confidence=confidence,
                discoverer_pubkey=discoverer_pubkey,
                sae_checkpoint_hash=checkpoint_hash,
            )
            records.append(record)

        print(f"[AtlasExporter] Exported {len(records)} features.")
        return records

    def save_atlas_json(self, records: List[AtlasFeatureRecord], path: str):
        """Save records to JSON file."""
        data = {
            "metadata": {
                "model_id": self.model_id,
                "exported_at": time.time(),
                "num_features": len(records),
                "format_version": "atlas-v1",
            },
            "features": [r.to_dict() for r in records],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[AtlasExporter] Saved {len(records)} features to {path}")

    def save_hypercore_blocks(self, records: List[AtlasFeatureRecord], path: str):
        """Save records as Hypercore feed blocks (JSONL)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for record in records:
                block = record.to_hypercore_block()
                f.write(json.dumps(block) + "\n")
        print(f"[AtlasExporter] Saved {len(records)} Hypercore blocks to {path}")

    def filter_dead_features(
        self,
        records: List[AtlasFeatureRecord],
        min_frequency: float = 0.001,
        min_max_activation: float = 0.1,
    ) -> List[AtlasFeatureRecord]:
        """Filter out dead / rarely activating features."""
        filtered = [
            r for r in records
            if r.activation_frequency >= min_frequency
            and r.max_activation >= min_max_activation
        ]
        print(f"[AtlasExporter] Filtered: {len(records)} -> {len(filtered)} (removed {len(records) - len(filtered)} dead)")
        return filtered
