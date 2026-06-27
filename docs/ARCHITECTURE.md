# Atlas Protocol Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                         │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ Atlas       │  │ SAE-Lens     │  │ Circuit Visualizer │  │
│  │ Explorer UI │  │ Client       │  │ (D3.js / WebGL)    │  │
│  └─────────────┘  └──────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    ORCHESTRATION (Shard)                     │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ CRDT Task   │  │ Behavior     │  │ Circuit Merger      │  │
│  │ Queue       │  │ Sharding     │  │ (Graph CRDT)        │  │
│  └─────────────┘  └──────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    DATA LAYER (Hypercore)                  │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ Activation  │  │ Feature      │  │ Prompt Corpus       │  │
│  │ Feeds       │  │ Registry     │  │ (per domain)        │  │
│  │ (per layer) │  │              │  │                     │  │
│  └─────────────┘  └──────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    CONSENSUS (BSV)                         │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ Feature     │  │ Discovery    │  │ Stake / Slash       │  │
│  │ Validation  │  │ NFT (1Sat)   │  │ Smart Contracts     │  │
│  │ TX          │  │              │  │ (P2PKH + nLockTime) │  │
│  └─────────────┘  └──────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                    NETWORK (Hyperswarm)                      │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ DHT         │  │ NAT          │  │ Noise Protocol      │  │
│  │ Discovery   │  │ Traversal    │  │ Encrypted Channels  │  │
│  └─────────────┘  └──────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Node Roles

| Role | Function | Stake | GPU |
|------|----------|-------|-----|
| SAE Worker | Train SAEs per layer/expert | 50k sats | RTX 3090+ |
| Tracer Worker | Causal tracing on behaviors | 50k sats | RTX 3090+ |
| Labeler Node | Auto/manual feature labeling | 5k sats | CPU |
| Validator Node | Reproduce & validate results | 10k sats | RTX 3090+ |
| Archivist Node | Persistent Hypercore seeding | 20k sats | 2TB disk |
| Coordinator | Optional light node (SPV) | — | — |

## OABQ-1bit Data Flow

```
FP16/BF16 Checkpoint
        │
        ▼
┌──────────────────┐
│ SalienceCalibrator│  ← Calibration data (1K-5K samples)
│  (Hessian/Fisher) │
└──────────────────┘
        │
        ▼
Salience Masks (per layer)
        │
        ▼
┌──────────────────┐
│ OABQBinaryQuantizer│
│  (error-aware α)   │
└──────────────────┘
        │
        ▼
┌──────────────────┐     ┌──────────────────┐
│ Binary Weights   │────▶│ OABQGGUFEncoder  │
│ FP8 Salient      │     │  (file format)     │
│ Group Scales     │     └──────────────────┘
└──────────────────┘              │
                                  ▼
                         ┌──────────────────┐
                         │ OABQInferenceEngine│
                         │  (CUDA / CPU)      │
                         └──────────────────┘
```

## BSV Transaction Types

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ FEATURE_DISCOVERY│───▶│ FEATURE_VALIDATION│───▶│ CIRCUIT_PUBLICATION│
│   (1Sat ordinal) │    │   (vote: approve/  │    │   (validated graph) │
│   discoverer UTXO│    │    reject)         │    │   ≥3 approvals       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │
         ▼
┌─────────────────┐    ┌─────────────────┐
│ REWARD_DISTRIBUTION│    │ STAKE_SLASH      │
│   (60/30/10 split) │    │   (if ≥2 rejects) │
│   P2SH + nLockTime │    │   stake confiscated│
└─────────────────┘    └─────────────────┘
```

## CRDT Task Queue Merge Rules

```
Pending ──claim──▶ Assigned ──submit──▶ Completed ──validate──▶ Validated
   │                    │                    │                      │
   │                    │                    │                      │
   │                    │                    ▼                      │
   │                    │               Rejected (≥2 rejects)      │
   │                    │                    │                      │
   │                    │                    └────▶ re-assign ──────┘
   │                    │
   │                    └────▶ timeout (24h) ─────▶ re-assign
   │
   └────▶ first-claim wins (higher stake overrides)
```

## Security Model

| Threat | Mitigation |
|--------|------------|
| Sybil | Minimum stake + reputation history |
| Data Poisoning | Activation verification via forward pass |
| Eclipse | ≥8 peers from different /16 ranges |
| Front-Running | Commit-reveal with BSV timestamping |
| DoS | 24h timeout + 10% stake burn |
| False Validation | Reproducibility requirement + slashing |
