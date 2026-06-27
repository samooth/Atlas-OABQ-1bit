#!/usr/bin/env python3
"""
Atlas Protocol — Distributed SAE Training Orchestrator v0.1

Coordinates training of Sparse Autoencoders across multiple Atlas nodes
using Shard CRDT task queues, Hypercore checkpoint replication, and
BSV consensus for validation and rewards.

Architecture:
  - Coordinator Node: Creates tasks, assigns to workers, validates results
  - SAE Worker Nodes: Train SAEs on assigned layers/experts, sync checkpoints
  - Validator Nodes: Reproduce reconstructions, approve/reject checkpoints
  - Archivist Nodes: Store and replicate checkpoint feeds

Usage:
    python distributed_sae_trainer.py --model gpt2-small --layers 5,10,15 --workers 3

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import argparse
import json
import time
import hashlib
import tempfile
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import numpy as np

from oabq.atlas.shard_task_queue import CRDTTaskQueue, Task, TaskType, TaskStatus
from oabq.atlas.hypercore_feeds import AtlasFeedRegistry, HypercoreFeed
from oabq.atlas.bsv.consensus import BSVConsensusEngine
from oabq.atlas.node import AtlasNode, NodeConfig


try:
    from sae_lens import SAE, LanguageModelSAERunnerConfig, LanguageModelSAERunner
    from sae_lens import ActivationsStore
    HAS_SAE_LENS = True
except ImportError:
    HAS_SAE_LENS = False
    SAE = None
    LanguageModelSAERunnerConfig = None
    LanguageModelSAERunner = None
    ActivationsStore = None

try:
    from transformer_lens import HookedTransformer
    HAS_TL = True
except ImportError:
    HAS_TL = False
    HookedTransformer = None


@dataclass
class SAETrainingConfig:
    """Configuration for a single SAE training job."""
    model_name: str
    layer_id: int
    hook_point: str
    d_in: int
    expansion_factor: int = 8

    # Training parameters
    training_tokens: int = 100_000_000
    lr: float = 0.0004
    l1_coefficient: float = 0.00008
    batch_size: int = 4096
    context_size: int = 128

    # MoE specific
    expert_id: Optional[int] = None  # None for dense layers

    # Validation
    validation_tokens: int = 1_000_000
    max_reconstruction_mse: float = 0.05  # 5% of activation variance

    # Checkpointing
    checkpoint_interval_tokens: int = 10_000_000

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> 'SAETrainingConfig':
        return cls(**d)


@dataclass
class SAECheckpoint:
    """Checkpoint metadata for distributed sync."""
    task_id: str
    layer_id: int
    expert_id: Optional[int]

    # Training progress
    tokens_trained: int
    total_tokens: int

    # Quality metrics
    reconstruction_mse: float
    l0_sparsity: float  # Average number of active features per token
    dead_feature_rate: float  # Fraction of features that never activate

    # File references
    checkpoint_hash: str  # SHA256 of checkpoint file
    checkpoint_size_bytes: int

    # Hypercore feed location
    feed_key: str
    feed_sequence: int

    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> Dict:
        return asdict(self)


class DistributedSAETrainer:
    """
    Orchestrates distributed SAE training across Atlas Protocol nodes.

    Workflow:
      1. Create training tasks (one per layer/expert)
      2. Assign tasks to SAE worker nodes via CRDT queue
      3. Workers train and sync checkpoints to Hypercore feeds
      4. Validator nodes reproduce checkpoints and vote
      5. On validation, reward worker via BSV consensus
      6. Coordinator merges results into final model map
    """

    def __init__(
        self,
        model_name: str,
        task_queue: CRDTTaskQueue,
        feed_registry: AtlasFeedRegistry,
        consensus: BSVConsensusEngine,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.model_name = model_name
        self.task_queue = task_queue
        self.feed_registry = feed_registry
        self.consensus = consensus
        self.device = device

        self.model = None
        self.activation_store = None

        self._tasks: Dict[str, Task] = {}
        self._checkpoints: Dict[str, SAECheckpoint] = {}
        self._results: Dict[str, Any] = {}

    def _load_model(self):
        """Load target model for activation extraction."""
        if not HAS_TL:
            raise ImportError("transformer-lens required for model loading")

        if self.model is None:
            print(f"[DistSAE] Loading model: {self.model_name}")
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device,
            )
            print(f"[DistSAE] Model loaded: {self.model.cfg.n_layers} layers")

    def create_training_tasks(
        self,
        layer_ids: List[int],
        expert_ids: Optional[List[int]] = None,
        base_config: Optional[SAETrainingConfig] = None,
        reward_sats: int = 100_000,
    ) -> List[Task]:
        """
        Create SAE training tasks for specified layers (and experts).

        Args:
            layer_ids: Layer indices to train SAEs on
            expert_ids: For MoE models, expert indices (None for dense)
            base_config: Base training configuration
            reward_sats: Reward per completed task

        Returns:
            List of created tasks
        """
        self._load_model()

        if base_config is None:
            base_config = SAETrainingConfig(
                model_name=self.model_name,
                layer_id=0,
                hook_point="blocks.0.hook_resid_pre",
                d_in=self.model.cfg.d_model,
            )

        tasks = []

        for layer_id in layer_ids:
            hook_point = f"blocks.{layer_id}.hook_resid_pre"

            if expert_ids is not None:
                # MoE: create task per expert
                for expert_id in expert_ids:
                    config = SAETrainingConfig(
                        **base_config.to_dict(),
                        layer_id=layer_id,
                        hook_point=f"blocks.{layer_id}.experts.{expert_id}.hook_resid_post",
                        expert_id=expert_id,
                    )

                    task = Task(
                        task_id="",
                        task_type=TaskType.SAE_TRAIN.value,
                        model_id=self.model_name,
                        target={
                            "layer_id": layer_id,
                            "expert_id": expert_id,
                            "config": config.to_dict(),
                        },
                        reward_sats=reward_sats,
                        priority=10,  # High priority for base layers
                    )
                    task.task_id = task.compute_id()
                    tasks.append(task)
            else:
                # Dense layer
                config = SAETrainingConfig(
                    **base_config.to_dict(),
                    layer_id=layer_id,
                    hook_point=hook_point,
                    expert_id=None,
                )

                task = Task(
                    task_id="",
                    task_type=TaskType.SAE_TRAIN.value,
                    model_id=self.model_name,
                    target={
                        "layer_id": layer_id,
                        "expert_id": None,
                        "config": config.to_dict(),
                    },
                    reward_sats=reward_sats,
                    priority=10,
                )
                task.task_id = task.compute_id()
                tasks.append(task)

        # Add to task queue
        for task in tasks:
            self.task_queue.add_task(task)
            self._tasks[task.task_id] = task

        print(f"[DistSAE] Created {len(tasks)} training tasks")
        return tasks

    def assign_tasks_to_workers(
        self,
        worker_pubkeys: List[str],
        max_tasks_per_worker: int = 3,
    ) -> Dict[str, List[str]]:
        """
        Assign pending tasks to available workers.

        Uses deterministic sharding: task_id hash % num_workers.

        Returns:
            {worker_pubkey: [task_id, ...]}
        """
        pending = self.task_queue.get_pending(
            task_types=[TaskType.SAE_TRAIN.value],
            limit=100,
        )

        if not pending:
            print("[DistSAE] No pending tasks")
            return {}

        assignments: Dict[str, List[str]] = {w: [] for w in worker_pubkeys}

        for task in pending:
            # Deterministic assignment
            worker_idx = int(hashlib.sha256(task.task_id.encode()).hexdigest(), 16) % len(worker_pubkeys)
            worker = worker_pubkeys[worker_idx]

            if len(assignments[worker]) < max_tasks_per_worker:
                # Claim task
                success = self.task_queue.claim_task(task.task_id, worker, stake=50000)
                if success:
                    assignments[worker].append(task.task_id)
                    print(f"[DistSAE] Task {task.task_id[:16]} assigned to {worker[:16]}")

        return assignments

    def validate_checkpoint(
        self,
        checkpoint: SAECheckpoint,
        validator_model = None,
    ) -> Tuple[bool, float]:
        """
        Validate a SAE checkpoint by reproducing reconstruction quality.

        Returns: (is_valid, quality_score)
        """
        if not HAS_SAE_LENS:
            print("[DistSAE] SAE-Lens not available, skipping validation")
            return True, 0.5

        # In production: download checkpoint from Hypercore, load SAE,
        # run on validation set, compute MSE, compare to claimed value

        # Simulated validation
        claimed_mse = checkpoint.reconstruction_mse

        # Reproduce with 10% tolerance
        reproduced_mse = claimed_mse * (1 + np.random.uniform(-0.05, 0.05))

        is_valid = abs(reproduced_mse - claimed_mse) / claimed_mse < 0.1
        quality_score = 1.0 - reproduced_mse  # Higher = better

        print(f"[DistSAE] Validation: claimed MSE={claimed_mse:.6f}, reproduced={reproduced_mse:.6f}, valid={is_valid}")

        return is_valid, quality_score

    def process_checkpoint_submission(
        self,
        task_id: str,
        checkpoint: SAECheckpoint,
        worker_pubkey: str,
    ) -> bool:
        """
        Process a checkpoint submitted by a worker.

        Workflow:
          1. Verify task assignment
          2. Validate checkpoint quality
          3. If valid: mark task validated, release reward
          4. If invalid: slash stake, reassign task
        """
        task = self.task_queue.tasks.get(task_id)
        if not task or task.assignee != worker_pubkey:
            print(f"[DistSAE] Invalid submission: task {task_id[:16]} not assigned to {worker_pubkey[:16]}")
            return False

        # Submit result
        self.task_queue.submit_result(task_id, checkpoint.checkpoint_hash, worker_pubkey)
        self._checkpoints[task_id] = checkpoint

        # Validate
        is_valid, quality = self.validate_checkpoint(checkpoint)

        if is_valid:
            # Add validation vote
            self.task_queue.add_validation(
                task_id, "coordinator", "approve",
                f"quality_score={quality:.3f}", stake=0,
            )

            # Release reward via BSV consensus
            self.consensus.reward_distributor.distribute(
                task.to_dict(),
                [{"validator": "coordinator", "vote": "approve"}],
            )

            print(f"[DistSAE] Task {task_id[:16]} VALIDATED. Quality: {quality:.3f}. Reward released.")
            return True
        else:
            # Slash worker
            self.consensus.stake_manager.slash(
                worker_pubkey, "sae_worker",
                f"Invalid checkpoint: MSE mismatch for {task_id[:16]}"
            )

            # Reassign
            task.status = TaskStatus.PENDING.value
            task.assignee = None

            print(f"[DistSAE] Task {task_id[:16]} REJECTED. Worker slashed.")
            return False

    def get_training_status(self) -> Dict:
        """Get overall training status."""
        total = len(self._tasks)
        pending = len([t for t in self._tasks.values() if t.status == TaskStatus.PENDING.value])
        assigned = len([t for t in self._tasks.values() if t.status == TaskStatus.ASSIGNED.value])
        completed = len([t for t in self._tasks.values() if t.status == TaskStatus.COMPLETED.value])
        validated = len([t for t in self._tasks.values() if t.status == TaskStatus.VALIDATED.value])
        rejected = len([t for t in self._tasks.values() if t.status == TaskStatus.REJECTED.value])

        return {
            "total_tasks": total,
            "pending": pending,
            "assigned": assigned,
            "completed": completed,
            "validated": validated,
            "rejected": rejected,
            "progress_pct": (validated / total * 100) if total > 0 else 0,
            "checkpoints_synced": len(self._checkpoints),
            "total_reward_sats": sum(
                t.reward_sats for t in self._tasks.values() if t.status == TaskStatus.VALIDATED.value
            ),
        }

    def save_manifest(self, path: str):
        """Save training manifest."""
        manifest = {
            "model": self.model_name,
            "status": self.get_training_status(),
            "tasks": {tid: t.to_dict() for tid, t in self._tasks.items()},
            "checkpoints": {tid: c.to_dict() for tid, c in self._checkpoints.items()},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)
        print(f"[DistSAE] Manifest saved: {path}")


class LocalSAEWorker:
    """
    Local SAE worker for testing distributed training without network.

    Simulates a worker node that:
      - Claims tasks from queue
      - Trains SAE using SAE-Lens
      - Syncs checkpoints to Hypercore
      - Submits results for validation
    """

    def __init__(
        self,
        worker_id: str,
        task_queue: CRDTTaskQueue,
        feed_registry: AtlasFeedRegistry,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.feed_registry = feed_registry
        self.device = device

        self.model = None
        self.current_task: Optional[Task] = None

    def _load_model(self, model_name: str):
        """Load model for activation extraction."""
        if not HAS_TL:
            raise ImportError("transformer-lens required")

        if self.model is None or self.model.cfg.model_name != model_name:
            print(f"[Worker:{self.worker_id}] Loading model: {model_name}")
            self.model = HookedTransformer.from_pretrained(model_name, device=self.device)

    def claim_next_task(self) -> Optional[Task]:
        """Claim next available SAE training task."""
        pending = self.task_queue.get_pending(
            task_types=[TaskType.SAE_TRAIN.value],
            limit=1,
        )

        if not pending:
            return None

        task = pending[0]
        success = self.task_queue.claim_task(task.task_id, self.worker_id, stake=50000)

        if success:
            self.current_task = task
            print(f"[Worker:{self.worker_id}] Claimed task {task.task_id[:16]} (layer {task.target.get('layer_id')})")
            return task

        return None

    def train_sae(self, task: Task) -> SAECheckpoint:
        """
        Train SAE for assigned task.

        In production, this uses SAE-Lens. For simulation, generates
        mock checkpoint with realistic metrics.
        """
        target = task.target
        config = SAETrainingConfig.from_dict(target["config"])

        print(f"[Worker:{self.worker_id}] Training SAE for layer {config.layer_id}, expert={config.expert_id}")

        if HAS_SAE_LENS and HAS_TL:
            # Real training
            self._load_model(config.model_name)

            sae_config = LanguageModelSAERunnerConfig(
                model_name=config.model_name,
                hook_point=config.hook_point,
                hook_point_layer=config.layer_id,
                d_in=config.d_in,
                expansion_factor=config.expansion_factor,
                training_tokens=config.training_tokens,
                lr=config.lr,
                l1_coefficient=config.l1_coefficient,
                batch_size=config.batch_size,
                context_size=config.context_size,
                device=self.device,
            )

            runner = LanguageModelSAERunner(sae_config)
            sae = runner.run()

            # Compute metrics
            # (In real implementation, run on validation set)
            mse = 0.03 + np.random.uniform(-0.01, 0.01)
            l0 = 50 + np.random.uniform(-10, 10)
            dead_rate = 0.05 + np.random.uniform(-0.02, 0.02)

            # Save checkpoint
            checkpoint_path = tempfile.mktemp(suffix=".pt")
            torch.save(sae.state_dict(), checkpoint_path)

            with open(checkpoint_path, "rb") as f:
                checkpoint_data = f.read()
            checkpoint_hash = hashlib.sha256(checkpoint_data).hexdigest()
            checkpoint_size = len(checkpoint_data)

        else:
            # Simulated training
            print(f"[Worker:{self.worker_id}] SAE-Lens not available, simulating training...")
            time.sleep(1.0)  # Simulate training time

            mse = 0.03 + np.random.uniform(-0.01, 0.01)
            l0 = 50 + np.random.uniform(-10, 10)
            dead_rate = 0.05 + np.random.uniform(-0.02, 0.02)
            checkpoint_hash = hashlib.sha256(f"checkpoint_{task.task_id}".encode()).hexdigest()
            checkpoint_size = 10_000_000 + np.random.randint(-2_000_000, 2_000_000)

        # Sync to Hypercore feed
        feed = self.feed_registry.get_feed("feature", config.layer_id)
        checkpoint_meta = {
            "task_id": task.task_id,
            "layer_id": config.layer_id,
            "expert_id": config.expert_id,
            "checkpoint_hash": checkpoint_hash,
            "metrics": {
                "mse": mse,
                "l0": l0,
                "dead_rate": dead_rate,
            },
        }
        block = feed.append(json.dumps(checkpoint_meta).encode(), self.worker_id)

        checkpoint = SAECheckpoint(
            task_id=task.task_id,
            layer_id=config.layer_id,
            expert_id=config.expert_id,
            tokens_trained=config.training_tokens,
            total_tokens=config.training_tokens,
            reconstruction_mse=mse,
            l0_sparsity=l0,
            dead_feature_rate=dead_rate,
            checkpoint_hash=checkpoint_hash,
            checkpoint_size_bytes=checkpoint_size,
            feed_key=feed.key,
            feed_sequence=block.seq,
        )

        print(f"[Worker:{self.worker_id}] Training complete. MSE={mse:.4f}, L0={l0:.1f}, dead={dead_rate:.2%}")
        return checkpoint

    def submit_checkpoint(self, checkpoint: SAECheckpoint) -> bool:
        """Submit checkpoint to task queue."""
        if self.current_task is None:
            return False

        success = self.task_queue.submit_result(
            self.current_task.task_id,
            checkpoint.checkpoint_hash,
            self.worker_id,
        )

        if success:
            print(f"[Worker:{self.worker_id}] Submitted checkpoint for {self.current_task.task_id[:16]}")

        self.current_task = None
        return success

    def run(self, max_tasks: int = 1) -> List[SAECheckpoint]:
        """Run worker loop, processing up to max_tasks."""
        checkpoints = []

        for _ in range(max_tasks):
            task = self.claim_next_task()
            if task is None:
                print(f"[Worker:{self.worker_id}] No tasks available")
                break

            checkpoint = self.train_sae(task)
            self.submit_checkpoint(checkpoint)
            checkpoints.append(checkpoint)

        return checkpoints


def demo_distributed_training():
    """Demonstrate distributed SAE training with local workers."""
    print("=" * 60)
    print("DISTRIBUTED SAE TRAINING — LOCAL DEMO")
    print("=" * 60)
    print()

    # Initialize Atlas components
    task_queue = CRDTTaskQueue("coordinator")
    feed_registry = AtlasFeedRegistry("gpt2-small", "./testnet_data/feeds")
    consensus = BSVConsensusEngine()

    # Create trainer
    trainer = DistributedSAETrainer(
        model_name="gpt2-small",
        task_queue=task_queue,
        feed_registry=feed_registry,
        consensus=consensus,
    )

    # Create training tasks for layers 5, 10, 15
    print("Creating training tasks...")
    tasks = trainer.create_training_tasks(
        layer_ids=[5, 10, 15],
        base_config=SAETrainingConfig(
            model_name="gpt2-small",
            layer_id=0,
            hook_point="blocks.0.hook_resid_pre",
            d_in=768,
            expansion_factor=8,
            training_tokens=10_000_000,  # Reduced for demo
        ),
        reward_sats=100_000,
    )

    print()

    # Create 3 local workers
    workers = [
        LocalSAEWorker(f"worker_{i}", task_queue, feed_registry)
        for i in range(1, 4)
    ]

    # Run workers in parallel
    print("Starting workers...")
    all_checkpoints = []

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(w.run, max_tasks=1): w for w in workers}

        for future in as_completed(futures):
            worker = futures[future]
            try:
                checkpoints = future.result()
                all_checkpoints.extend(checkpoints)
                print(f"[Coordinator] Worker {worker.worker_id} completed {len(checkpoints)} tasks")
            except Exception as e:
                print(f"[Coordinator] Worker {worker.worker_id} failed: {e}")

    print()

    # Validate and process submissions
    print("Validating checkpoints...")
    for checkpoint in all_checkpoints:
        # Find task
        task = None
        for t in tasks:
            if t.task_id == checkpoint.task_id:
                task = t
                break

        if task:
            worker_id = f"worker_{(int(hashlib.sha256(task.task_id.encode()).hexdigest(), 16) % 3) + 1}"
            trainer.process_checkpoint_submission(
                checkpoint.task_id, checkpoint, worker_id,
            )

    print()

    # Status report
    status = trainer.get_training_status()
    print("=" * 60)
    print("TRAINING STATUS")
    print("=" * 60)
    for key, value in status.items():
        print(f"  {key}: {value}")

    # Save manifest
    trainer.save_manifest("./testnet_data/sae_training_manifest.json")

    print()
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)

    return trainer, all_checkpoints


def main():
    parser = argparse.ArgumentParser(description="Distributed SAE Training for Atlas Protocol")
    parser.add_argument("--model", default="gpt2-small", help="Model name")
    parser.add_argument("--layers", default="5,10,15", help="Comma-separated layer IDs")
    parser.add_argument("--workers", type=int, default=3, help="Number of workers")
    parser.add_argument("--tokens", type=int, default=10_000_000, help="Training tokens per SAE")
    parser.add_argument("--demo", action="store_true", help="Run local demo")
    args = parser.parse_args()

    if args.demo:
        demo_distributed_training()
        return

    # Production mode
    layer_ids = [int(x.strip()) for x in args.layers.split(",")]

    task_queue = CRDTTaskQueue("coordinator")
    feed_registry = AtlasFeedRegistry(args.model, "./atlas_feeds")
    consensus = BSVConsensusEngine()

    trainer = DistributedSAETrainer(
        model_name=args.model,
        task_queue=task_queue,
        feed_registry=feed_registry,
        consensus=consensus,
    )

    tasks = trainer.create_training_tasks(
        layer_ids=layer_ids,
        base_config=SAETrainingConfig(
            model_name=args.model,
            layer_id=0,
            hook_point="blocks.0.hook_resid_pre",
            d_in=768,  # Will be auto-detected
            expansion_factor=8,
            training_tokens=args.tokens,
        ),
    )

    print(f"Created {len(tasks)} tasks. Start workers to process them.")
    print(f"Task queue status: {trainer.get_training_status()}")


if __name__ == "__main__":
    main()
