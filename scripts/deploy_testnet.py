#!/usr/bin/env python3
"""
Atlas Protocol — BSV Testnet Deployment Script v0.1

Deploys the complete Atlas Protocol stack to BSV testnet:
  1. Generate testnet wallets for all node roles
  2. Fund wallets from faucet (simulated or real)
  3. Deploy ATLASFEAT token contract (1Sat Ordinals)
  4. Deploy staking/escrow smart contracts
  5. Publish initial features and circuits
  6. Initialize 5-10 Atlas nodes with testnet config
  7. Start P2P network simulation

Usage:
    python -m scripts.deploy_testnet [--preset local|woc_testnet|taal_testnet] [--nodes 5]

Dependencies:
    pip install requests  # For faucet API calls

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import argparse
import json
import time
import hashlib
import random
from typing import Dict, List, Optional
from pathlib import Path
from dataclasses import asdict

from oabq.atlas.bsv.testnet_config import TestnetConfig, get_config
from oabq.atlas.bsv.consensus import BSVConsensusEngine, StakeManager, TxType
from oabq.atlas.bsv.smart_contracts import BSVWallet, ATLASFEATNFTBSV, StakingContractBSV, RewardEscrowBSV
from oabq.atlas.bsv.spv_wallet import SPVWallet, NodeWalletManager
from oabq.atlas.node import AtlasNode, NodeConfig


try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


class TestnetDeployer:
    """
    Orchestrates Atlas Protocol deployment on BSV testnet.

    In production, this would use real BSV SDK (@bsv/sdk) for:
      - Transaction building and signing
      - SPV wallet synchronization
      - 1Sat Ordinals inscription
      - mAPI fee quotes and broadcast

    This implementation uses the simulated consensus engine from
    bsv_consensus.py for local testing and dry-run validation.
    """

    def __init__(self, config: TestnetConfig, num_nodes: int = 5):
        self.config = config
        self.num_nodes = num_nodes

        self.wallets: Dict[str, SPVWallet] = {}
        self.nodes: Dict[str, AtlasNode] = {}
        self.consensus = BSVConsensusEngine()

        self.treasury_wallet: Optional[SPVWallet] = None
        self.nft_contract: Optional[ATLASFEATNFTBSV] = None

        self.deploy_log: List[Dict] = []

    def _log(self, step: str, message: str, data: Optional[Dict] = None):
        """Log deployment step."""
        entry = {
            "timestamp": time.time(),
            "step": step,
            "message": message,
            "data": data or {},
        }
        self.deploy_log.append(entry)
        print(f"[{step}] {message}")

    # ========================================================================
    # Step 1: Generate Wallets
    # ========================================================================

    def generate_wallets(self) -> Dict[str, SPVWallet]:
        """Generate wallets for all Atlas node roles."""
        self._log("WALLET", f"Generating {self.num_nodes} testnet wallets...")

        roles = [
            ("sae_worker", 50000),
            ("tracer", 50000),
            ("validator", 10000),
            ("labeler", 5000),
            ("archivist", 20000),
        ]

        for i in range(self.num_nodes):
            role, default_stake = roles[i % len(roles)]
            wallet_id = f"{role}_{i+1}"

            wallet = SPVWallet(seed_phrase=f"atlas_testnet_{wallet_id}_{int(time.time())}")
            addr = wallet.get_new_address()

            self.wallets[wallet_id] = wallet
            self._log("WALLET", f"  {wallet_id}: {addr[:20]}... (role: {role})")

        # Treasury wallet
        self.treasury_wallet = SPVWallet(seed_phrase=f"atlas_treasury_{int(time.time())}")
        treasury_addr = self.treasury_wallet.get_new_address()
        self._log("WALLET", f"  treasury: {treasury_addr[:20]}...")

        return self.wallets

    # ========================================================================
    # Step 2: Fund from Faucet (Simulated)
    # ========================================================================

    def fund_wallets(self, simulate: bool = True) -> Dict[str, int]:
        """
        Fund wallets from testnet faucet.

        In production, this would:
          1. Call faucet API with wallet address
          2. Wait for confirmation
          3. Verify UTXO in SPV wallet

        For simulation, we create mock UTXOs.
        """
        self._log("FAUCET", f"Funding wallets (simulate={simulate})...")

        funded = {}

        for wallet_id, wallet in self.wallets.items():
            amount = self.config.faucet_amount_sats // self.num_nodes

            if simulate:
                # Create mock faucet UTXO
                txid = hashlib.sha256(
                    f"faucet_{wallet_id}_{time.time()}".encode()
                ).hexdigest()[:64]
                wallet.add_utxo(txid, 0, amount, wallet.get_new_address())
            else:
                # Real faucet call (requires requests + real testnet)
                if not HAS_REQUESTS:
                    raise ImportError("requests required for real faucet. pip install requests")

                addr = wallet.get_new_address()
                resp = requests.post(
                    self.config.faucet_url,
                    json={"address": addr, "amount": amount},
                    timeout=30,
                )
                resp.raise_for_status()
                txid = resp.json().get("txid")
                wallet.add_utxo(txid, 0, amount, addr)

            funded[wallet_id] = amount
            self._log("FAUCET", f"  {wallet_id}: +{amount:,} sats (txid: {txid[:16]}...)")

        # Fund treasury
        treasury_amount = self.config.faucet_amount_sats
        if simulate:
            txid = hashlib.sha256(f"faucet_treasury_{time.time()}".encode()).hexdigest()[:64]
            self.treasury_wallet.add_utxo(txid, 0, treasury_amount, self.treasury_wallet.get_new_address())
        funded["treasury"] = treasury_amount
        self._log("FAUCET", f"  treasury: +{treasury_amount:,} sats")

        return funded

    # ========================================================================
    # Step 3: Deploy ATLASFEAT NFT Contract
    # ========================================================================

    def deploy_nft_contract(self) -> ATLASFEATNFTBSV:
        """Deploy ATLASFEAT 1Sat Ordinals token contract."""
        self._log("NFT", "Deploying ATLASFEAT NFT contract...")

        self.nft_contract = ATLASFEATNFTBSV(self.treasury_wallet)

        # Mint genesis/feature #0 (protocol marker)
        genesis = self.nft_contract.mint(
            feature_id="atlas_genesis",
            discoverer="treasury",
            layer=0,
            label="Atlas Protocol Genesis",
        )

        self._log("NFT", f"  Genesis NFT minted: {list(self.nft_contract.tokens.keys())[0]}")
        self._log("NFT", f"  Max supply: {self.nft_contract.MAX_SUPPLY:,}")
        self._log("NFT", f"  Contract: ATLASFEAT (soulbound)")

        return self.nft_contract

    # ========================================================================
    # Step 4: Deploy Staking Contracts
    # ========================================================================

    def deploy_staking_contracts(self) -> Dict[str, Dict]:
        """Deploy staking contracts for all node roles."""
        self._log("STAKE", "Deploying staking contracts...")

        stakes = {}

        for wallet_id, wallet in self.wallets.items():
            # Determine role from wallet_id
            role = wallet_id.split("_")[0]
            required = StakeManager.STAKE_REQUIREMENTS.get(role, 10000)

            # Create staking transaction with nLockTime
            lock_until = int(time.time()) + 604800  # 7 days

            stake_tx = wallet.create_transaction(
                outputs=[(wallet.get_new_address(), required)],
                fee=500,
            )
            stake_tx["locktime"] = lock_until
            stake_tx["stake_metadata"] = {
                "role": role,
                "wallet_id": wallet_id,
                "lock_period": 604800,
            }

            # Register in consensus engine
            pubkey = wallet.get_new_address()
            self.consensus.stake_manager.deposit_stake(pubkey, role, required)

            stakes[wallet_id] = {
                "role": role,
                "amount": required,
                "lock_until": lock_until,
                "txid": stake_tx["tx_id"],
                "pubkey": pubkey,
            }

            self._log("STAKE", f"  {wallet_id}: {required:,} sats locked until {lock_until}")

        return stakes

    # ========================================================================
    # Step 5: Publish Initial Features
    # ========================================================================

    def publish_initial_features(self, count: int = 10) -> List[Dict]:
        """Publish initial feature discoveries to testnet."""
        self._log("FEATURE", f"Publishing {count} initial features...")

        features = []
        sample_labels = [
            "Golden Gate Bridge", "Paris (city)", "Python syntax",
            "Multiplication", "Negation", "Question mark",
            "The Eiffel Tower", "Code indentation", "Function call",
            "String literal", "Number token", "Biology term",
        ]

        for i in range(count):
            wallet_id = random.choice(list(self.wallets.keys()))
            wallet = self.wallets[wallet_id]
            pubkey = wallet.get_new_address()

            feature_data = {
                "feature_id": f"layer_{i % 40}_feature_{10000 + i}",
                "model_id": "qwen-agentworld-35b-a3b",
                "discoverer": pubkey,
                "layer": i % 40,
                "label": sample_labels[i % len(sample_labels)],
                "confidence": round(random.uniform(0.6, 0.95), 2),
            }

            # Publish to consensus engine
            result = self.consensus.process_feature_discovery(pubkey, feature_data, 50000)

            # Mint NFT
            if self.nft_contract:
                nft = self.nft_contract.mint(
                    feature_id=feature_data["feature_id"],
                    discoverer=pubkey,
                    layer=feature_data["layer"],
                    label=feature_data["label"],
                )
                feature_data["nft_token"] = list(self.nft_contract.tokens.keys())[-1]

            features.append(feature_data)
            self._log("FEATURE", f"  {feature_data['feature_id']}: {feature_data['label']} ({'OK' if result else 'FAIL'})")

        # Mine a block
        height = self.consensus.mine_block()
        self._log("BLOCK", f"Block mined: {height}")

        return features

    # ========================================================================
    # Step 6: Initialize Atlas Nodes
    # ========================================================================

    def initialize_nodes(self) -> Dict[str, AtlasNode]:
        """Initialize Atlas Protocol nodes with testnet configuration."""
        self._log("NODE", f"Initializing {self.num_nodes} Atlas nodes...")

        for i, (wallet_id, wallet) in enumerate(self.wallets.items()):
            role = wallet_id.split("_")[0]

            config = NodeConfig(
                node_id=wallet_id,
                private_key=wallet.master_key.private_key,
                pubkey=wallet.get_new_address(),
                roles=[role],
                capabilities=["gpu_cuda" if role in ("sae_worker", "tracer") else "cpu"],
                model_ids=["qwen-agentworld-35b-a3b"],
                storage_dir=f"./testnet_data/{wallet_id}",
                listen_addr=f"127.0.0.1:{4242 + i}",
                bootstrap_peers=[f"127.0.0.1:{4242 + j}" for j in range(self.num_nodes) if j != i],
                stake_sats=StakeManager.STAKE_REQUIREMENTS.get(role, 10000),
            )

            node = AtlasNode(config)
            self.nodes[wallet_id] = node

            self._log("NODE", f"  {wallet_id}: role={role}, addr={config.listen_addr}, stake={config.stake_sats:,}")

        return self.nodes

    # ========================================================================
    # Step 7: Start Network Simulation
    # ========================================================================

    def start_network(self, duration_seconds: int = 30) -> Dict:
        """Start P2P network simulation."""
        self._log("NETWORK", f"Starting network simulation ({duration_seconds}s)...")

        for node_id, node in self.nodes.items():
            node.start()

        # Connect peers
        for node_id, node in self.nodes.items():
            for peer_addr in node.config.bootstrap_peers:
                node.connect_to_peer(peer_addr)

        # Create and process some tasks
        sae_workers = [n for n in self.nodes.values() if "sae_worker" in n.config.roles]
        validators = [n for n in self.nodes.values() if "validator" in n.config.roles]

        if sae_workers and validators:
            worker = sae_workers[0]
            validator = validators[0]

            # Create SAE training task
            task = worker.create_task("sae_train", {"layer_id": 20}, reward=100000)
            worker.claim_task(task.task_id)
            worker.submit_result(task.task_id, "hash_of_sae_checkpoint")

            # Validate
            validator.validate_task(task.task_id, "approve", "reconstruction_mse_0.03")

            self._log("NETWORK", f"  Task {task.task_id[:16]}: created -> claimed -> submitted -> validated")

        # Collect stats
        stats = {}
        for node_id, node in self.nodes.items():
            stats[node_id] = node.get_stats()

        self._log("NETWORK", f"  Simulation complete. {len(self.nodes)} nodes active.")

        return stats

    # ========================================================================
    # Step 8: Shutdown
    # ========================================================================

    def shutdown(self):
        """Graceful shutdown of all nodes."""
        self._log("SHUTDOWN", "Stopping all nodes...")
        for node_id, node in self.nodes.items():
            node.stop()
            self._log("SHUTDOWN", f"  {node_id}: stopped")

    # ========================================================================
    # Full Deployment
    # ========================================================================

    def deploy(self, simulate: bool = True, feature_count: int = 10) -> Dict:
        """
        Execute full testnet deployment pipeline.

        Returns deployment manifest with all artifacts.
        """
        print("=" * 60)
        print("ATLAS PROTOCOL — BSV TESTNET DEPLOYMENT")
        print(f"Network: {self.config.network}")
        print(f"Nodes: {self.num_nodes}")
        print(f"Simulate: {simulate}")
        print("=" * 60)
        print()

        t0 = time.time()

        # Execute steps
        self.generate_wallets()
        self.fund_wallets(simulate=simulate)
        self.deploy_nft_contract()
        self.deploy_staking_contracts()
        features = self.publish_initial_features(count=feature_count)
        self.initialize_nodes()
        network_stats = self.start_network(duration_seconds=30)

        elapsed = time.time() - t0

        # Build manifest
        manifest = {
            "deployment": {
                "timestamp": time.time(),
                "elapsed_seconds": elapsed,
                "network": self.config.network,
                "num_nodes": self.num_nodes,
                "simulated": simulate,
            },
            "wallets": {
                wallet_id: {
                    "address": w.get_new_address(),
                    "balance_sats": w.get_balance(),
                }
                for wallet_id, w in self.wallets.items()
            },
            "treasury": {
                "address": self.treasury_wallet.get_new_address() if self.treasury_wallet else None,
                "balance_sats": self.treasury_wallet.get_balance() if self.treasury_wallet else 0,
            },
            "nft_contract": {
                "tick": "ATLASFEAT",
                "tokens_minted": len(self.nft_contract.tokens) if self.nft_contract else 0,
                "max_supply": self.nft_contract.MAX_SUPPLY if self.nft_contract else 0,
            },
            "staking": {
                "total_staked": sum(
                    self.consensus.stake_manager.stakes.values()
                ),
                "reputation_scores": {
                    k: v for k, v in self.consensus.stake_manager.reputation.items()
                },
            },
            "features_published": len(features),
            "features": features,
            "network_stats": network_stats,
            "block_height": self.consensus.block_height,
            "log": self.deploy_log,
        }

        # Save manifest
        manifest_path = Path("./testnet_manifest.json")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        print()
        print("=" * 60)
        print("DEPLOYMENT COMPLETE")
        print("=" * 60)
        print(f"Elapsed: {elapsed:.1f}s")
        print(f"Wallets: {len(self.wallets)}")
        print(f"Nodes: {len(self.nodes)}")
        print(f"Features: {len(features)}")
        print(f"NFTs minted: {manifest['nft_contract']['tokens_minted']}")
        print(f"Block height: {manifest['block_height']}")
        print(f"Total staked: {manifest['staking']['total_staked']:,} sats")
        print(f"Manifest: {manifest_path.absolute()}")
        print("=" * 60)

        return manifest


def main():
    parser = argparse.ArgumentParser(description="Deploy Atlas Protocol to BSV testnet")
    parser.add_argument("--preset", default="local", choices=["local", "woc_testnet", "taal_testnet"],
                        help="Testnet preset")
    parser.add_argument("--nodes", type=int, default=5, help="Number of nodes to deploy")
    parser.add_argument("--features", type=int, default=10, help="Number of initial features")
    parser.add_argument("--simulate", action="store_true", default=True,
                        help="Simulate deployment (no real testnet calls)")
    parser.add_argument("--no-simulate", dest="simulate", action="store_false",
                        help="Use real testnet (requires requests, real faucet)")
    parser.add_argument("--output", default="./testnet_manifest.json", help="Manifest output path")

    args = parser.parse_args()

    config = get_config(args.preset)
    deployer = TestnetDeployer(config, num_nodes=args.nodes)

    try:
        manifest = deployer.deploy(
            simulate=args.simulate,
            feature_count=args.features,
        )

        # Save to specified output
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(manifest, f, indent=2, default=str)
            print(f"\nManifest saved: {args.output}")

    except KeyboardInterrupt:
        print("\nInterrupted by user. Shutting down...")
        deployer.shutdown()
    except Exception as e:
        print(f"\nDeployment failed: {e}")
        deployer.shutdown()
        raise
    finally:
        deployer.shutdown()


if __name__ == "__main__":
    main()
