"""
Atlas SAE-Lens Extension v0.1
Extends SAE-Lens with Atlas Protocol export capabilities.

Provides:
  - AtlasFeatureExporter: Export SAE features to Atlas Protocol format
  - AtlasCircuitMapper: Map circuits using SAE features + causal tracing
  - AtlasBridge: Publish features to BSV/Hypercore network
  - AtlasTrainer: Wrapper that trains SAEs and auto-exports to Atlas

Dependencies:
  pip install sae-lens transformer-lens torch numpy

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

__version__ = "0.1.0"

from .atlas_exporter import AtlasFeatureExporter, AtlasFeatureRecord
from .atlas_circuit_mapper import AtlasCircuitMapper, CircuitGraph
from .atlas_bridge import AtlasBridge, AtlasPublishConfig
from .atlas_trainer import AtlasTrainer

__all__ = [
    "AtlasFeatureExporter",
    "AtlasFeatureRecord",
    "AtlasCircuitMapper",
    "CircuitGraph",
    "AtlasBridge",
    "AtlasPublishConfig",
    "AtlasTrainer",
]
