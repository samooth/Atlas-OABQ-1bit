# OABQ-1bit / Atlas Protocol v0.10

**Outlier-Aware Binary Quantization for Ultra-Large Context Inference**
**+ Distributed SAE-CT Protocol over Shard-Hypercore-BSV**

Author: Tomás Díaz <tomas@bsv.direct>  
License: CC0 1.0 Universal

---

## Overview

This repository contains the complete research stack for:

1. **OABQ-1bit** — A hybrid post-training quantization method that combines 1-bit binary weights with FP8 salient weights, enabling 1M+ token context inference on consumer GPUs (RTX 4090, 24 GB).

2. **Atlas Protocol** — A decentralized P2P framework for mechanistic interpretability of LLMs using Sparse Autoencoders (SAE) + Causal Tracing (CT), orchestrated over Shard CRDTs, Hypercore feeds, and BSV blockchain consensus.

---

## Repository Structure

```
.
├── oabq/                        # Python package (core library)
│   ├── quantizer.py             # OABQBinaryQuantizer + GGUF codec
│   ├── inference.py             # OABQInferenceEngine
│   ├── salience.py              # SalienceCalibrator
│   ├── cuda_kernels.cu          # CUDA GEMV kernels (naive + optimized)
│   ├── cuda_kernels_optimized.cu
│   ├── pq_cuda.cu               # Product Quantization CUDA
│   │
│   ├── atlas/                   # Atlas Protocol
│   │   ├── node.py              # AtlasNode
│   │   ├── wire_protocol.py     # P2P wire protocol
│   │   ├── hypercore_feeds.py   # Append-only P2P feeds
│   │   ├── shard_task_queue.py  # CRDT distributed task queue
│   │   ├── tokenomics.py        # Economic engine
│   │   └── bsv/                 # BSV blockchain layer
│   │       ├── consensus.py     # BSV staking, slashing, rewards
│   │       ├── smart_contracts.py
│   │       ├── spv_wallet.py    # HD SPV wallet
│   │       └── testnet_config.py
│   │
│   ├── distributed/
│   │   └── sae_trainer.py       # Distributed SAE training
│   │
│   └── sae_lens/                # SAE-Lens integration
│       ├── exporter.py
│       ├── circuit_mapper.py
│       ├── bridge.py
│       └── trainer.py
│
├── scripts/                     # Entry points and automation
│   ├── benchmark_oabq.py
│   ├── demo_end_to_end.py
│   ├── deploy_testnet.py
│   ├── oabq_quantize_model.py
│   ├── check_testnet.py
│   ├── run_node_cluster.sh
│   └── init_testnet.sh
│
├── tests/
│   └── test_oabq_cuda.py
│
├── docs/                        # Documentation
│   ├── ARCHITECTURE.md
│   ├── API.md
│   ├── LLAMA_INTEGRATION.md
│   ├── SAE_LENS_INTEGRATION.md
│   ├── DISTRIBUTED_SAE_TRAINING.md
│   ├── TOKENOMICS.md
│   └── html/                    # UI dashboards
│       ├── atlas_explorer.html
│       └── staking_ui.html
│
├── papers/                      # Whitepapers and research
│   ├── OABQ-1bit_Whitepaper.md
│   ├── SAE_CausalTracing_Breakthrough_Paper.md
│   ├── SAE-CT_Distributed_Blueprint.md
│   └── OABQ-1bit_Dictionary.md
│
├── data/                        # Test artifacts
│   ├── salience_masks_test.json
│   ├── salience_masks_test.pt
│   └── test_model.oabq.gguf
│
├── llama/                       # LLaMA C++ integration
│   ├── plugin.cpp
│   └── quantize.cpp
│
├── setup.py                     # PyTorch C++ extension build
├── pyproject.toml
├── requirements.txt
├── Makefile
├── Dockerfile
├── README.md
└── TODO.md
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (with CUDA if available)
- CUDA Toolkit 11.8+ (for GPU kernels)
- GCC / Clang C++ compiler

### Install

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build CUDA extension
python setup.py install

# 3. Run tests
python -m pytest tests/test_oabq_cuda.py -v

# 4. Run benchmarks
python -m scripts.benchmark_oabq
```

### Docker (recommended)

```bash
docker build -t oabq-atlas .
docker run --gpus all -it oabq-atlas
```

---

## OABQ-1bit: Quantization Pipeline

```python
from oabq.quantizer import OABQBinaryQuantizer
from oabq.salience import SalienceCalibrator

# 1. Calibrate salience masks
calibrator = SalienceCalibrator(model, target_sparsity=0.92)
masks = calibrator.calibrate(calibration_data)

# 2. Quantize layer
quantizer = OABQBinaryQuantizer(group_size=128, compensation_mode='error_aware')
qt = quantizer.quantize_layer('fc1', weight, masks['fc1'])

# 3. Encode to GGUF
from oabq.quantizer import OABQGGUFEncoder
encoder = OABQGGUFEncoder()
encoder.add_tensor('fc1', qt)
encoder.encode('model.oabq.gguf')

# 4. Inference
from oabq.inference import OABQInferenceEngine
engine = OABQInferenceEngine('model.oabq.gguf')
output = engine.forward(input_tensor)
```

---

## Atlas Protocol: Running a Node

```python
from oabq.atlas.node import AtlasNode, NodeConfig

config = NodeConfig(
    node_id='sae_worker_1',
    private_key='sk1',
    pubkey='pk1',
    roles=['sae_worker'],
    capabilities=['gpu_cuda', 'fp16'],
    model_ids=['qwen-agentworld-35b-a3b'],
    stake_sats=50000,
)

node = AtlasNode(config)
node.start()
node.connect_to_peer('validator_1:4242')

# Create and claim a task
task = node.create_task('sae_train', {'layer_id': 20}, reward=100000)
node.claim_task(task.task_id)
node.submit_result(task.task_id, 'hash_of_result')
```

---

## Performance Targets

| Metric | Target | Status |
|--------|--------|--------|
| Model size (35B → OABQ) | ~7.3 GB | Theoretical |
| 1M context on RTX 4090 | Viable | Theoretical |
| Kernel throughput | ~60% cuBLAS FP16 | Naive CUDA |
| Perplexity delta (WikiText-2) | < 0.5 | Pending |
| Feature localization precision | 10-100x vs baseline | Research |

---

## Contributing

This is a research project. All contributions are public domain (CC0).

Open issues for:
- CUDA kernel optimizations (shared memory, vectorized loads)
- llama.cpp / vLLM integration patches
- BSV smart contract audits
- Hypercore feed performance improvements

---

## References

See whitepapers in repository root and `docs/ARCHITECTURE.md` for full technical details.

**Contact:** tomas@bsv.direct
