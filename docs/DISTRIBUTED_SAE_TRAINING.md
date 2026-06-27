# Distributed SAE Training with Atlas Protocol

## Overview

This document describes the distributed training pipeline for Sparse Autoencoders (SAEs) across the Atlas Protocol network. The system coordinates multiple GPU workers to train layer-specific and expert-specific SAEs, with automatic validation, checkpoint synchronization, and BSV-based economic incentives.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    COORDINATOR NODE                        │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ Task Queue  │  │ Checkpoint   │  │ BSV Reward         │  │
│  │ (CRDT)      │  │ Validator    │  │ Distributor        │  │
│  └──────┬──────┘  └──────┬───────┘  └──────────┬──────────┘  │
│         │                │                       │            │
│         └────────────────┴───────────────────────┘            │
│                          │                                    │
│                   ┌──────▼──────┐                             │
│                   │  Hypercore  │                             │
│                   │  Feeds      │                             │
│                   └──────┬──────┘                             │
└──────────────────────────┼────────────────────────────────────┘
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
┌────────▼────────┐ ┌──────▼──────┐ ┌──────▼──────┐
│  SAE WORKER 1   │ │ SAE WORKER 2│ │ SAE WORKER N│
│  ┌───────────┐  │ │ ┌─────────┐ │ │ ┌─────────┐ │
│  │ GPU Train │  │ │ │GPU Train│ │ │ │GPU Train│ │
│  │ SAE-Lens  │  │ │ │SAE-Lens │ │ │ │SAE-Lens │ │
│  └─────┬─────┘  │ │ └────┬────┘ │ │ └────┬────┘ │
│        │        │ │      │      │ │      │      │
│  ┌─────▼─────┐  │ │ ┌────▼────┐ │ │ ┌────▼────┐ │
│  │ Checkpoint│  │ │ │Checkpoint│ │ │ │Checkpoint│ │
│  │  Sync     │  │ │ │  Sync   │ │ │ │  Sync   │ │
│  │ (Hypercore)│  │ │ │(Hypercore)│ │ │ │(Hypercore)│ │
│  └───────────┘  │ │ └─────────┘ │ │ └─────────┘ │
└─────────────────┘ └─────────────┘ └─────────────┘
```

---

## Components

### 1. DistributedSAETrainer (Coordinator)

The coordinator manages the training lifecycle:

```python
from distributed_sae_trainer import DistributedSAETrainer, SAETrainingConfig
from shard_task_queue import CRDTTaskQueue
from hypercore_feeds import AtlasFeedRegistry
from bsv_consensus import BSVConsensusEngine

# Initialize
task_queue = CRDTTaskQueue("coordinator")
feed_registry = AtlasFeedRegistry("gpt2-small", "./feeds")
consensus = BSVConsensusEngine()

trainer = DistributedSAETrainer(
    model_name="gpt2-small",
    task_queue=task_queue,
    feed_registry=feed_registry,
    consensus=consensus,
)

# Create tasks for layers 5, 10, 15
tasks = trainer.create_training_tasks(
    layer_ids=[5, 10, 15],
    base_config=SAETrainingConfig(
        model_name="gpt2-small",
        layer_id=0,
        hook_point="blocks.0.hook_resid_pre",
        d_in=768,
        expansion_factor=8,
        training_tokens=100_000_000,
    ),
    reward_sats=100_000,
)

# Assign to workers
assignments = trainer.assign_tasks_to_workers(
    worker_pubkeys=["pk1", "pk2", "pk3"],
    max_tasks_per_worker=3,
)
```

### 2. LocalSAEWorker (Worker Node)

Each worker runs independently, claiming tasks and training SAEs:

```python
from distributed_sae_trainer import LocalSAEWorker

worker = LocalSAEWorker(
    worker_id="sae_worker_1",
    task_queue=task_queue,
    feed_registry=feed_registry,
    device="cuda",
)

# Claim and train
while True:
    task = worker.claim_next_task()
    if task is None:
        break

    checkpoint = worker.train_sae(task)
    worker.submit_checkpoint(checkpoint)
```

### 3. Checkpoint Synchronization

Checkpoints are synced via Hypercore feeds:

```python
# Worker: publish checkpoint
feed = feed_registry.get_feed("feature", layer_id=20)
block = feed.append(
    json.dumps({
        "checkpoint_hash": "sha256:abc123...",
        "metrics": {"mse": 0.032, "l0": 52.3, "dead_rate": 0.04},
    }).encode(),
    signer="worker_1",
)

# Validator: download and verify
feed = feed_registry.get_feed("feature", layer_id=20)
block = feed.get(block.seq)
checkpoint_data = json.loads(block.data)
```

### 4. Cross-Validation

Validators reproduce checkpoint quality:

```python
# Download checkpoint from Hypercore
# Load SAE state dict
# Run on validation activations
# Compare MSE to claimed value

is_valid, quality = trainer.validate_checkpoint(checkpoint)
if is_valid:
    consensus.reward_distributor.distribute(task, validations)
else:
    consensus.stake_manager.slash(worker_pubkey, "sae_worker", "MSE mismatch")
```

---

## MoE-Aware Training

For Mixture-of-Experts models (e.g., Qwen-AgentWorld-35B-A3B), train one SAE per expert:

```python
# 256 experts, 9 active per token
expert_ids = list(range(256))

tasks = trainer.create_training_tasks(
    layer_ids=[20],  # Layer 20 has MoE
    expert_ids=expert_ids,
    base_config=SAETrainingConfig(
        model_name="qwen-agentworld-35b-a3b",
        d_in=2048,
        expansion_factor=4,  # Smaller for expert-specific
    ),
)
# Creates 256 tasks, one per expert
```

---

## Task Lifecycle

```
Pending ──claim──▶ Assigned ──train──▶ Completed ──validate──▶ Validated
   │                    │                    │                      │
   │                    │                    │                      │
   │                    │                    ▼                      │
   │                    │               Rejected (MSE mismatch)  │
   │                    │                    │                      │
   │                    │                    └────▶ slash worker ──┘
   │                    │
   │                    └────▶ timeout (24h) ─────▶ re-assign
   │
   └────▶ deterministic shard assignment (hash % workers)
```

---

## Economic Model

| Action | Cost | Reward |
|--------|------|--------|
| Claim task | 50k sats stake | — |
| Submit checkpoint | — | — |
| Validate (approve) | 10k sats stake | 10k sats |
| Validate (reject) | 10k sats stake | 10k sats + slash bounty |
| Checkpoint validated | — | 60k sats (worker) |
| Archivist seed | — | 5k sats per checkpoint served |

---

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Training throughput | 1M tokens/s per GPU | A100 with SAE-Lens |
| Checkpoint size | ~50MB per SAE | 768d x 6144 features, FP16 |
| Sync time | <30s | Hypercore P2P replication |
| Validation time | <5min | 1M validation tokens |
| Task completion | <24h | Per layer SAE |

---

## Running the Demo

```bash
# Local demo (simulated, no GPU needed)
python distributed_sae_trainer.py --demo

# Production (requires GPU + SAE-Lens)
python distributed_sae_trainer.py \
    --model gpt2-small \
    --layers 5,10,15,20,25 \
    --workers 5 \
    --tokens 100000000

# Start worker cluster
for i in {1..5}; do
    python -c "
from distributed_sae_trainer import LocalSAEWorker
from shard_task_queue import CRDTTaskQueue
from hypercore_feeds import AtlasFeedRegistry

worker = LocalSAEWorker(
    'worker_$i',
    CRDTTaskQueue('worker_$i'),
    AtlasFeedRegistry('gpt2-small', './feeds'),
    device='cuda',
)
worker.run(max_tasks=10)
" &
done
```

---

## Integration with Atlas Explorer

Training progress is visible in the Atlas Explorer UI:
- Dashboard: tasks pending/assigned/completed/validated
- Features tab: newly discovered features from validated checkpoints
- Network tab: worker nodes, their reputation, and stake

---

## References

- SAE-Lens: https://github.com/jbloomAus/SAELens
- Atlas Protocol Architecture: `docs/ARCHITECTURE.md`
- SAE-CT Paper: `SAE_CausalTracing_Breakthrough_Paper.md`
