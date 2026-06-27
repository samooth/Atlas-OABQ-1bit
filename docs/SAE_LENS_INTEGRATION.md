# SAE-Lens Atlas Integration Guide

## Overview

This guide explains how to integrate **SAE-Lens** (Sparse Autoencoder training for language models) with the **Atlas Protocol** for distributed mechanistic interpretability.

The `atlas_sae_lens/` package provides:

1. **AtlasFeatureExporter** — Export trained SAE features to Atlas format
2. **AtlasCircuitMapper** — Map causal circuits between SAE features across layers
3. **AtlasBridge** — Publish features/circuits to Hypercore + BSV network
4. **AtlasTrainer** — End-to-end: train SAE → export → publish

---

## Installation

```bash
# 1. Install SAE-Lens and dependencies
pip install sae-lens transformer-lens transformers torch

# 2. Install Atlas Protocol core (from this repo)
pip install -e .  # or copy atlas_sae_lens/ to your project

# 3. Verify
python -c "from atlas_sae_lens import AtlasFeatureExporter; print('OK')"
```

---

## Quick Start: Train + Export

```python
from sae_lens import LanguageModelSAERunnerConfig
from atlas_sae_lens import AtlasTrainer, AtlasPublishConfig

# 1. Configure SAE training
sae_config = LanguageModelSAERunnerConfig(
    model_name="gpt2-small",
    hook_point="blocks.10.hook_resid_pre",
    hook_point_layer=10,
    d_in=768,
    expansion_factor=8,
    training_tokens=100_000_000,
    lr=0.0004,
    l1_coefficient=0.00008,
    batch_size=4096,
    context_size=128,
    device="cuda",
)

# 2. Configure Atlas publication
publish_config = AtlasPublishConfig(
    node_id="sae_worker_1",
    pubkey="pk1",
    model_id="gpt2-small",
    hypercore_dir="./atlas_feeds",
    enable_hypercore=True,
    enable_bsv=True,
    stake_sats=50000,
)

# 3. Train and auto-export
trainer = AtlasTrainer(sae_config, publish_config)
result = trainer.train_and_export(num_features=1000)

print(f"Exported {len(result['records'])} features")
print(f"Published to Hypercore: {result['stats']['published_features']}")
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SAE-Lens Training                        │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │ Model       │  │ Activations  │  │ SAE Training        │  │
│  │ (GPT-2)     │  │ Store        │  │ (Adam + L1)         │  │
│  └──────┬──────┘  └──────┬───────┘  └──────────┬──────────┘  │
│         │                │                       │            │
│         └────────────────┴───────────────────────┘            │
│                          │                                    │
│                   ┌──────▼──────┐                             │
│                   │ Trained SAE │                             │
│                   │ (W_enc, W_dec)│                             │
│                   └──────┬──────┘                             │
└──────────────────────────┼────────────────────────────────────┘
                           │
┌──────────────────────────┼────────────────────────────────────┐
│                    Atlas Export Layer                        │
│                          │                                    │
│  ┌───────────────────────▼──────────────────────────────┐  │
│  │           AtlasFeatureExporter                          │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  │  │
│  │  │ Activation  │  │ Top Context  │  │ Auto Label      │  │  │
│  │  │ Statistics  │  │ Extraction   │  │ (LLM/Heuristic) │  │  │
│  │  └─────────────┘  └──────────────┘  └─────────────────┘  │  │
│  └────────────────────────────────────────────────────────────┘  │
│                          │                                    │
│  ┌───────────────────────▼──────────────────────────────┐  │
│  │           AtlasCircuitMapper                            │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  │  │
│  │  │ Feature     │  │ Inter-Layer  │  │ Circuit Graph   │  │  │
│  │  │ Ablations   │  │ Attribution  │  │ Construction  │  │  │
│  │  └─────────────┘  └──────────────┘  └─────────────────┘  │  │
│  └────────────────────────────────────────────────────────────┘  │
│                          │                                    │
│  ┌───────────────────────▼──────────────────────────────┐  │
│  │              AtlasBridge                                │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  │  │
│  │  │ Hypercore   │  │ BSV Ordinal  │  │ P2P Node        │  │  │
│  │  │ Feed Append │  │ Inscription  │  │ Gossip          │  │  │
│  │  └─────────────┘  └──────────────┘  └─────────────────┘  │  │
│  └────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Feature Export

### Basic Export

```python
from atlas_sae_lens import AtlasFeatureExporter
from sae_lens import SAE

# Load trained SAE
sae = SAE.load_from_pretrained("path/to/sae")

# Create exporter
exporter = AtlasFeatureExporter(
    model=hooked_model,
    tokenizer=tokenizer,
    model_id="gpt2-small",
)

# Export top 1000 features
records = exporter.export_features(
    sae=sae,
    layer_id=10,
    activation_store=activation_store,
    num_features=1000,
    num_batches_stats=100,
    num_examples_contexts=100,
)

# Save to JSON
exporter.save_atlas_json(records, "features_layer_10.json")

# Save as Hypercore blocks
exporter.save_hypercore_blocks(records, "features_layer_10.jsonl")
```

### Automated Labeling

```python
# Use OpenAI API for automated labeling
import openai

def llm_labeler(top_contexts):
    prompt = f"What concept do these text snippets represent?\\n\\n"
    for ctx in top_contexts[:5]:
        prompt += f"- {ctx['context']}\\n"
    prompt += "\\nLabel (1-3 words):"

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
    )
    return response.choices[0].message.content.strip()

records = exporter.export_features(
    sae=sae,
    layer_id=10,
    activation_store=activation_store,
    llm_labeler=llm_labeler,  # Automatic labeling
)
```

### Filtering Dead Features

```python
# Remove features that never activate
records = exporter.filter_dead_features(
    records,
    min_frequency=0.001,    # Must activate on >0.1% of tokens
    min_max_activation=0.1,  # Must reach activation >0.1
)
```

---

## Circuit Mapping

### Map Single Circuit

```python
from atlas_sae_lens import AtlasCircuitMapper

mapper = AtlasCircuitMapper(
    model=hooked_model,
    saes_by_layer={10: sae_10, 15: sae_15, 20: sae_20},
    model_id="gpt2-small",
)

# Map circuit for "Paris is capital of France"
circuit = mapper.map_circuit(
    prompt="The capital of France is",
    expected_token=" Paris",
    source_layers=[10, 15],
    target_layers=[20],
    top_k_features=50,
    causal_threshold=0.2,
)

mapper.save_circuit(circuit, "circuit_paris.json")
```

### Batch Circuit Mapping

```python
behaviors = [
    {"prompt": "The capital of France is", "expected_token": " Paris", "source_layers": [10, 15], "target_layers": [20]},
    {"prompt": "2 + 2 =", "expected_token": " 4", "source_layers": [5, 10], "target_layers": [15, 20]},
    {"prompt": "The Eiffel Tower is in", "expected_token": " Paris", "source_layers": [10, 15], "target_layers": [20]},
]

circuits = mapper.batch_map_circuits(behaviors, top_k_features=50)
```

---

## Network Publication

### Publish to Atlas Network

```python
from atlas_sae_lens import AtlasBridge, AtlasPublishConfig

config = AtlasPublishConfig(
    node_id="sae_worker_1",
    pubkey="pk1",
    private_key="sk1",  # For signing
    model_id="gpt2-small",
    hypercore_dir="./atlas_feeds",
    enable_hypercore=True,
    enable_bsv=True,
    stake_sats=50000,
    enable_p2p=True,
    listen_addr="0.0.0.0:4242",
    bootstrap_peers=["archivist_1:4242", "validator_1:4242"],
)

bridge = AtlasBridge(config)
bridge.connect()

# Publish features
for record in records:
    bridge.publish_feature(record)

# Publish circuit
bridge.publish_circuit(circuit)

# Request validation
bridge.request_validation(record.feature_id, ["validator_1", "validator_2"])

print(bridge.get_stats())
bridge.disconnect()
```

### Offline Mode (No Network)

```python
# If Atlas core is not installed, bridge runs in offline mode
config = AtlasPublishConfig(
    node_id="offline_worker",
    pubkey="pk_offline",
    enable_hypercore=False,
    enable_bsv=False,
)

bridge = AtlasBridge(config)
bridge.connect()  # Writes to files only

bridge.publish_feature(record)
# -> Saves to ./atlas_feeds/feature_layer_10_feature_42.json
```

---

## Data Formats

### AtlasFeatureRecord (JSON)

```json
{
  "feature_id": "layer_10_feature_47312",
  "layer_id": 10,
  "feature_index": 47312,
  "model_id": "gpt2-small",
  "decoder_direction": [0.01, -0.02, 0.05, ...],
  "decoder_norm": 1.0,
  "max_activation": 12.45,
  "mean_activation": 0.23,
  "activation_frequency": 0.0012,
  "top_contexts": [
    {"context": "The Golden Gate Bridge spans...", "activation": 12.45, "token_position": 15},
    {"context": "San Francisco's iconic bridge...", "activation": 11.89, "token_position": 8}
  ],
  "auto_label": "Golden Gate Bridge",
  "auto_label_confidence": 0.94,
  "causally_validated": false,
  "validation_score": 0.0,
  "discoverer_pubkey": "pk1",
  "discovery_timestamp": 1750776000,
  "upstream_features": [],
  "downstream_features": []
}
```

### CircuitGraph (JSON)

```json
{
  "circuit_id": "circuit_gpt2-small_12345",
  "behavior_description": "\"The capital of France is\" -> \" Paris\"",
  "model_id": "gpt2-small",
  "nodes": ["layer_10_feature_123", "layer_15_feature_456", "layer_20_feature_789"],
  "edges": [
    {"source_feature": "layer_10_feature_123", "target_feature": "layer_15_feature_456", "causal_effect": 0.65, "confidence": 0.65, "mechanism": "residual"},
    {"source_feature": "layer_15_feature_456", "target_feature": "layer_20_feature_789", "causal_effect": 0.82, "confidence": 0.82, "mechanism": "residual"}
  ],
  "completeness_score": 0.73,
  "specificity_score": 0.80,
  "source_layers": [10, 15],
  "target_layers": [20]
}
```

---

## MoE-Aware SAE Training

For MoE models (e.g., Qwen-AgentWorld-35B-A3B), train expert-specific SAEs:

```python
from atlas_sae_lens import AtlasTrainer

# Train one SAE per expert
for expert_id in range(256):
    sae_config = LanguageModelSAERunnerConfig(
        model_name="qwen-agentworld-35b-a3b",
        hook_point=f"blocks.20.experts.{expert_id}.hook_resid_post",
        d_in=2048,
        expansion_factor=4,
        ...
    )

    trainer = AtlasTrainer(sae_config, publish_config)
    result = trainer.train_and_export()

    print(f"Expert {expert_id}: {len(result['records'])} features")
```

---

## Roadmap

- [ ] Cross-layer SAE training (predict layer L+1 from layer L)
- [ ] Automated circuit validation with gradient-based attribution
- [ ] Integration with `transformer_lens` path patching
- [ ] Real-time feature monitoring during inference
- [ ] Distributed SAE training across multiple GPUs
- [ ] Feature similarity search (FAISS / Annoy index)
- [ ] Interactive circuit visualization (D3.js export)

---

## References

- SAE-Lens: https://github.com/jbloomAus/SAELens
- TransformerLens: https://github.com/neelnanda-io/TransformerLens
- Atlas Protocol: `docs/ARCHITECTURE.md`
- SAE-CT Paper: `SAE_CausalTracing_Breakthrough_Paper.md`
