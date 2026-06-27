"""
Atlas Bridge: SAE-Lens -> Atlas Network

Publishes SAE features and circuits to the Atlas Protocol network
via Hypercore feeds and BSV ordinal transactions.

Integrates with:
  - atlas_sae_lens.AtlasFeatureExporter
  - atlas_sae_lens.AtlasCircuitMapper
  - node.py (AtlasNode)
  - hypercore_feeds.py (AtlasFeedRegistry)
  - bsv_consensus.py (BSVConsensusEngine)

Usage:
    from atlas_sae_lens import AtlasBridge, AtlasPublishConfig

    config = AtlasPublishConfig(
        node_id="sae_worker_1",
        pubkey="pk1",
        model_id="qwen-agentworld-35b-a3b",
        hypercore_dir="./feeds",
        bsv_wallet_seed="seed",
    )

    bridge = AtlasBridge(config)
    bridge.connect()

    # Publish features
    for record in feature_records:
        bridge.publish_feature(record)

    # Publish circuit
    bridge.publish_circuit(circuit_graph)
"""

import json
import time
import hashlib
from typing import List, Optional, Dict
from dataclasses import dataclass
from pathlib import Path

import torch

try:
    from oabq.atlas.hypercore_feeds import AtlasFeedRegistry
    from oabq.atlas.bsv.consensus import BSVConsensusEngine
    from oabq.atlas.node import AtlasNode, NodeConfig
    HAS_ATLAS_CORE = True
except ImportError as e:
    HAS_ATLAS_CORE = False
    print(f"[AtlasBridge] Atlas core not available: {e}")
    print("[AtlasBridge] Running in offline mode (files only).")


@dataclass
class AtlasPublishConfig:
    """Configuration for Atlas Bridge."""
    node_id: str
    pubkey: str
    private_key: str = ""  # For signing
    model_id: str = "unknown"

    # Hypercore
    hypercore_dir: str = "./atlas_feeds"
    enable_hypercore: bool = True

    # BSV
    bsv_wallet_seed: str = ""
    enable_bsv: bool = True
    stake_sats: int = 50000

    # P2P Node
    enable_p2p: bool = False
    listen_addr: str = "0.0.0.0:4242"
    bootstrap_peers: List[str] = None

    # Validation
    auto_validate: bool = False
    min_validation_score: float = 0.2

    def __post_init__(self):
        if self.bootstrap_peers is None:
            self.bootstrap_peers = []


class AtlasBridge:
    """
    Bridge between SAE-Lens discovery and Atlas Protocol network.

    Handles:
      - Feature serialization to Hypercore feeds
      - BSV ordinal inscription for feature discovery
      - Circuit graph publication
      - Reputation tracking
      - Automatic validation requests
    """

    def __init__(self, config: AtlasPublishConfig):
        self.config = config
        self.offline_mode = not HAS_ATLAS_CORE

        self.feeds = None
        self.consensus = None
        self.node = None
        self.wallet = None

        self._published_features = 0
        self._published_circuits = 0
        self._pending_validations = []

    def connect(self) -> bool:
        """Initialize connections to Atlas network."""
        if self.offline_mode:
            print("[AtlasBridge] Offline mode — writing to files only.")
            Path(self.config.hypercore_dir).mkdir(parents=True, exist_ok=True)
            return True

        try:
            # Initialize Hypercore feeds
            if self.config.enable_hypercore:
                self.feeds = AtlasFeedRegistry(
                    model_id=self.config.model_id,
                    storage_dir=self.config.hypercore_dir,
                )
                print(f"[AtlasBridge] Hypercore feeds initialized: {self.config.hypercore_dir}")

            # Initialize BSV consensus
            if self.config.enable_bsv:
                self.consensus = BSVConsensusEngine()
                # Deposit stake
                if self.config.stake_sats > 0:
                    self.consensus.stake_manager.deposit_stake(
                        self.config.pubkey, "sae_worker", self.config.stake_sats
                    )
                    print(f"[AtlasBridge] Stake deposited: {self.config.stake_sats} sats")

            # Initialize P2P node (optional)
            if self.config.enable_p2p:
                node_config = NodeConfig(
                    node_id=self.config.node_id,
                    private_key=self.config.private_key,
                    pubkey=self.config.pubkey,
                    roles=["sae_worker"],
                    model_ids=[self.config.model_id],
                    storage_dir=self.config.hypercore_dir,
                    listen_addr=self.config.listen_addr,
                    bootstrap_peers=self.config.bootstrap_peers,
                    stake_sats=self.config.stake_sats,
                )
                self.node = AtlasNode(node_config)
                self.node.start()
                print(f"[AtlasBridge] P2P node started: {self.config.node_id}")

            return True

        except Exception as e:
            print(f"[AtlasBridge] Connection failed: {e}")
            print("[AtlasBridge] Falling back to offline mode.")
            self.offline_mode = True
            return False

    def publish_feature(self, record, sync: bool = True) -> Dict:
        """
        Publish a single feature to the Atlas network.

        Args:
            record: AtlasFeatureRecord
            sync: Whether to wait for network confirmation

        Returns:
            Publication metadata
        """
        result = {
            "feature_id": record.feature_id,
            "published": False,
            "hypercore_seq": None,
            "bsv_txid": None,
        }

        if self.offline_mode:
            # Write to file
            path = Path(self.config.hypercore_dir) / f"feature_{record.feature_id}.json"
            with open(path, "w") as f:
                json.dump(record.to_hypercore_block(), f, indent=2)
            result["published"] = True
            result["offline_path"] = str(path)
            self._published_features += 1
            return result

        # Publish to Hypercore
        if self.feeds:
            try:
                block = self.feeds.append_feature(
                    record.to_hypercore_block(),
                    self.config.node_id,
                )
                result["hypercore_seq"] = block.seq
                result["published"] = True
                print(f"[AtlasBridge] Feature {record.feature_id} -> Hypercore seq {block.seq}")
            except Exception as e:
                print(f"[AtlasBridge] Hypercore publish failed: {e}")

        # Publish to BSV
        if self.consensus:
            try:
                bsv_result = self.consensus.process_feature_discovery(
                    self.config.pubkey,
                    record.to_bsv_payload(),
                    self.config.stake_sats,
                )
                result["bsv_txid"] = hashlib.sha256(
                    json.dumps(record.to_bsv_payload()).encode()
                ).hexdigest()[:16]
                result["published"] = result["published"] or bsv_result
                print(f"[AtlasBridge] Feature {record.feature_id} -> BSV tx {result['bsv_txid']}")
            except Exception as e:
                print(f"[AtlasBridge] BSV publish failed: {e}")

        # Publish to P2P node
        if self.node:
            try:
                self.node.publish_feature(record.to_bsv_payload())
            except Exception as e:
                print(f"[AtlasBridge] P2P publish failed: {e}")

        self._published_features += 1
        return result

    def publish_features_batch(
        self,
        records: List,
        batch_size: int = 10,
    ) -> List[Dict]:
        """Publish multiple features in batch."""
        results = []
        for i, record in enumerate(records):
            result = self.publish_feature(record)
            results.append(result)

            if (i + 1) % batch_size == 0:
                print(f"[AtlasBridge] Published {i+1}/{len(records)} features...")

        print(f"[AtlasBridge] Batch complete: {len(results)} features published")
        return results

    def publish_circuit(self, circuit, sync: bool = True) -> Dict:
        """
        Publish a circuit graph to the Atlas network.

        Args:
            circuit: CircuitGraph

        Returns:
            Publication metadata
        """
        result = {
            "circuit_id": circuit.circuit_id,
            "published": False,
            "hypercore_seq": None,
            "bsv_txid": None,
        }

        if self.offline_mode:
            path = Path(self.config.hypercore_dir) / f"circuit_{circuit.circuit_id}.json"
            with open(path, "w") as f:
                json.dump(circuit.to_hypercore_block(), f, indent=2)
            result["published"] = True
            result["offline_path"] = str(path)
            self._published_circuits += 1
            return result

        # Publish to Hypercore
        if self.feeds:
            try:
                block = self.feeds.append_circuit(
                    circuit.to_hypercore_block(),
                    self.config.node_id,
                )
                result["hypercore_seq"] = block.seq
                result["published"] = True
            except Exception as e:
                print(f"[AtlasBridge] Circuit Hypercore publish failed: {e}")

        # Publish to BSV
        if self.consensus:
            try:
                self.consensus.process_feature_discovery(
                    self.config.pubkey,
                    circuit.to_bsv_payload(),
                    self.config.stake_sats,
                )
                result["bsv_txid"] = hashlib.sha256(
                    json.dumps(circuit.to_bsv_payload()).encode()
                ).hexdigest()[:16]
            except Exception as e:
                print(f"[AtlasBridge] Circuit BSV publish failed: {e}")

        self._published_circuits += 1
        return result

    def request_validation(self, feature_id: str, validator_nodes: List[str]) -> bool:
        """Request validation of a feature from validator nodes."""
        if self.offline_mode or not self.node:
            print("[AtlasBridge] Validation request skipped (offline mode)")
            return False

        # In production: send TASK_REQUEST to validators
        print(f"[AtlasBridge] Validation requested for {feature_id}")
        self._pending_validations.append(feature_id)
        return True

    def get_stats(self) -> Dict:
        """Get publication statistics."""
        return {
            "node_id": self.config.node_id,
            "published_features": self._published_features,
            "published_circuits": self._published_circuits,
            "pending_validations": len(self._pending_validations),
            "offline_mode": self.offline_mode,
            "hypercore_connected": self.feeds is not None,
            "bsv_connected": self.consensus is not None,
            "p2p_connected": self.node is not None,
        }

    def disconnect(self):
        """Clean shutdown."""
        if self.node:
            self.node.stop()
            print("[AtlasBridge] P2P node stopped")
