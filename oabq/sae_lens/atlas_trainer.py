"""
Atlas Trainer: SAE-Lens + Atlas Protocol Auto-Export

Wraps SAE-Lens training pipeline to automatically export features
to Atlas Protocol format after training completes.

Usage:
    from atlas_sae_lens import AtlasTrainer, AtlasPublishConfig
    from sae_lens import LanguageModelSAERunnerConfig

    sae_config = LanguageModelSAERunnerConfig(
        model_name="gpt2",
        hook_point="blocks.10.hook_resid_pre",
        ...
    )

    publish_config = AtlasPublishConfig(
        node_id="sae_worker_1",
        pubkey="pk1",
        model_id="gpt2",
    )

    trainer = AtlasTrainer(sae_config, publish_config)
    trainer.train_and_export()
"""

import time
from typing import Optional, Dict, Any
from pathlib import Path

import torch

from .atlas_exporter import AtlasFeatureExporter
from .atlas_circuit_mapper import AtlasCircuitMapper
from .atlas_bridge import AtlasBridge, AtlasPublishConfig


try:
    from sae_lens import LanguageModelSAERunner, LanguageModelSAERunnerConfig
    from sae_lens import ActivationsStore
    HAS_SAE_LENS = True
except ImportError:
    HAS_SAE_LENS = False
    LanguageModelSAERunner = None
    LanguageModelSAERunnerConfig = None
    ActivationsStore = None


try:
    from transformer_lens import HookedTransformer
    HAS_TL = True
except ImportError:
    HAS_TL = False
    HookedTransformer = None


class AtlasTrainer:
    """
    End-to-end trainer that:
      1. Trains SAE using SAE-Lens
      2. Exports features to Atlas format
      3. Publishes to Atlas network (optional)

    This is a high-level orchestrator. For custom training loops,
    use AtlasFeatureExporter + AtlasBridge directly.
    """

    def __init__(
        self,
        sae_config,
        publish_config: Optional[AtlasPublishConfig] = None,
        model = None,
        tokenizer = None,
    ):
        if not HAS_SAE_LENS:
            raise ImportError(
                "sae-lens is required. Install: pip install sae-lens\n"
                "Also: pip install transformer-lens"
            )

        self.sae_config = sae_config
        self.publish_config = publish_config
        self.model = model
        self.tokenizer = tokenizer

        self.sae = None
        self.exporter = None
        self.bridge = None
        self.activation_store = None

    def _load_model(self):
        """Load model if not provided."""
        if self.model is not None:
            return

        if not HAS_TL:
            raise ImportError("transformer-lens required for auto model loading")

        print(f"[AtlasTrainer] Loading model: {self.sae_config.model_name}")
        self.model = HookedTransformer.from_pretrained(
            self.sae_config.model_name,
            device=self.sae_config.device,
        )
        self.tokenizer = self.model.tokenizer

    def train(self) -> Any:
        """
        Train SAE using SAE-Lens.

        Returns:
            Trained SAE object
        """
        self._load_model()

        print("[AtlasTrainer] Starting SAE training...")
        t0 = time.time()

        # Use SAE-Lens runner
        runner = LanguageModelSAERunner(self.sae_config)
        self.sae = runner.run()

        elapsed = time.time() - t0
        print(f"[AtlasTrainer] Training complete: {elapsed:.1f}s")

        # Build activation store for export
        self.activation_store = ActivationsStore.from_config(
            self.model, self.sae_config
        )

        return self.sae

    def export(self, num_features: Optional[int] = None) -> list:
        """
        Export trained SAE features to Atlas format.

        Args:
            num_features: Number of features to export (None = all)

        Returns:
            List of AtlasFeatureRecord
        """
        if self.sae is None:
            raise RuntimeError("Train SAE first with .train()")

        self._load_model()

        # Determine layer_id from hook_point
        hook_point = self.sae_config.hook_point
        # Parse: "blocks.10.hook_resid_pre" -> layer 10
        try:
            layer_id = int(hook_point.split(".")[1])
        except (IndexError, ValueError):
            layer_id = 0
            print(f"[AtlasTrainer] Warning: Could not parse layer from {hook_point}, using 0")

        # Initialize exporter
        model_id = self.sae_config.model_name
        self.exporter = AtlasFeatureExporter(
            model=self.model,
            tokenizer=self.tokenizer,
            model_id=model_id,
            device=self.sae_config.device,
        )

        print(f"[AtlasTrainer] Exporting features from layer {layer_id}...")

        # Compute checkpoint hash
        checkpoint_hash = hash(str(self.sae.state_dict()))[:16]

        records = self.exporter.export_features(
            sae=self.sae,
            layer_id=layer_id,
            activation_store=self.activation_store,
            num_features=num_features,
            discoverer_pubkey=self.publish_config.pubkey if self.publish_config else "",
            checkpoint_hash=checkpoint_hash,
        )

        # Filter dead features
        records = self.exporter.filter_dead_features(records)

        return records

    def publish(self, records: list, circuits: Optional[list] = None):
        """
        Publish exported features to Atlas network.

        Args:
            records: List of AtlasFeatureRecord
            circuits: Optional list of CircuitGraph
        """
        if self.publish_config is None:
            print("[AtlasTrainer] No publish config, skipping publication")
            return

        self.bridge = AtlasBridge(self.publish_config)
        self.bridge.connect()

        # Publish features
        print(f"[AtlasTrainer] Publishing {len(records)} features...")
        self.bridge.publish_features_batch(records)

        # Publish circuits if provided
        if circuits:
            print(f"[AtlasTrainer] Publishing {len(circuits)} circuits...")
            for circuit in circuits:
                self.bridge.publish_circuit(circuit)

        # Stats
        stats = self.bridge.get_stats()
        print(f"[AtlasTrainer] Publish stats: {stats}")

    def train_and_export(
        self,
        num_features: Optional[int] = None,
        auto_publish: bool = True,
    ) -> Dict[str, Any]:
        """
        Full pipeline: train -> export -> publish.

        Returns:
            {"sae": SAE, "records": [...], "circuits": [...], "stats": {...}}
        """
        # 1. Train
        self.train()

        # 2. Export
        records = self.export(num_features=num_features)

        # 3. Optionally map circuits (placeholder)
        circuits = []

        # 4. Publish
        if auto_publish and self.publish_config:
            self.publish(records, circuits)

        return {
            "sae": self.sae,
            "records": records,
            "circuits": circuits,
            "stats": self.bridge.get_stats() if self.bridge else {},
        }

    def save_checkpoint(self, path: str):
        """Save SAE checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.sae.state_dict(), path)
        print(f"[AtlasTrainer] SAE checkpoint saved: {path}")
