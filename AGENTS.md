# OABQ / Atlas Protocol — Project Conventions

## Python Package Structure

All core code lives under `oabq/` as a Python package:

```
oabq/
├── quantizer.py              # OABQBinaryQuantizer, OABQGGUFEncoder/Decoder
├── inference.py              # OABQInferenceEngine, OABQLinear
├── salience.py               # SalienceCalibrator
├── cuda_kernels.cu           # CUDA kernels (naive)
├── cuda_kernels_optimized.cu # CUDA kernels (optimized/shared-mem/vectorized)
├── pq_cuda.cu                # Product Quantization CUDA
├── atlas/                    # Atlas Protocol P2P network
│   ├── node.py, wire_protocol.py, hypercore_feeds.py
│   ├── shard_task_queue.py, tokenomics.py
│   └── bsv/                  # BSV blockchain layer
│       ├── consensus.py, smart_contracts.py
│       ├── spv_wallet.py, testnet_config.py
├── distributed/
│   └── sae_trainer.py        # Distributed SAE training
└── sae_lens/                 # SAE-Lens integration (prefixed atlas_*.py)
```

## Import Convention

Use **absolute package imports** throughout:
```python
from oabq.quantizer import OABQBinaryQuantizer
from oabq.salience import SalienceCalibrator
from oabq.inference import OABQInferenceEngine
from oabq.atlas.node import AtlasNode, NodeConfig
from oabq.atlas.bsv.consensus import BSVConsensusEngine
```

## Scripts & Entry Points

CLI tools live in `scripts/`, not at root:
- `scripts/benchmark_oabq.py`
- `scripts/demo_end_to_end.py`
- `scripts/deploy_testnet.py`
- `scripts/oabq_quantize_model.py`
- `scripts/check_testnet.py`

Run as: `python -m scripts.<name>`

## Tests

Tests live in `tests/`:
- `tests/test_oabq_cuda.py` — CUDA kernel tests + benchmarks

Run: `python -m pytest tests/ -v`

## Build System

- `setup.py` — builds `oabq_cuda` C++/CUDA extension (via `torch.utils.cpp_extension`)
- CUDA sources: `oabq/cuda_kernels.cu`, `oabq/cuda_kernels_optimized.cu`, `oabq/pq_cuda.cu`
- Build: `python setup.py install`

## Other Directories

| Dir | Purpose |
|-----|---------|
| `docs/` | Markdown documentation (ARCHITECTURE, API, etc.) |
| `docs/html/` | HTML dashboards (atlas_explorer, staking_ui) |
| `papers/` | Whitepapers and research documents |
| `data/` | Test artifacts (JSON, PT, GGUF) |
| `llama/` | LLaMA C++ integration (plugin.cpp, quantize.cpp) |

## Code Style

- Python 3.10+, PyTorch 2.0+, numpy
- No comments in code (docstrings only)
- CC0 1.0 Universal license
- Author: Tomas Diaz <tomas@bsv.direct>
