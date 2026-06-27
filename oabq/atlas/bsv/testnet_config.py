"""
BSV Testnet Configuration for Atlas Protocol

Network parameters, faucet URLs, and genesis settings for testnet deployment.

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class TestnetConfig:
    """BSV Testnet configuration."""

    # Network
    network: str = "testnet"
    chain: str = "bsv-testnet"

    # RPC / API endpoints (public testnet explorers)
    explorer_api: str = "https://testnet.whatsonchain.com/api/v1"
    mapi_endpoint: str = "https://testnet.mapi.taal.com/mapi"

    # Faucet
    faucet_url: str = "https://testnet.bitcoincloud.net/faucet"
    faucet_amount_sats: int = 50_000_000  # 0.5 BSV testnet

    # Genesis / Chronicle parameters (post-2024 BSV)
    genesis_block_height: int = 850_000
    max_tx_size: int = 4_000_000_000  # 4GB (Genesis)
    max_script_size: int = 100_000_000  # 100MB

    # 1Sat Ordinals (testnet)
    ordinals_enabled: bool = True
    ordinals_protocol: str = "bsv-20"

    # Atlas Protocol specific
    atlas_treasury_address: str = ""  # To be generated
    min_stake_sats: int = 10_000

    # Node bootstrap
    bootstrap_nodes: List[str] = field(default_factory=lambda: [
        "testnet-seed.bsv.direct:18333",
        "testnet-seed2.bsv.direct:18333",
    ])

    # Test parameters
    block_time_seconds: int = 10  # Faster for testing
    confirmation_depth: int = 1     # Single confirmation for testnet

    # SPV wallet settings
    spv_trusted_peers: List[str] = field(default_factory=lambda: [
        "testnet-seed.bsv.direct",
    ])
    spv_checkpoint_height: int = 850_000


# Pre-configured testnet presets
TESTNET_PRESETS = {
    "local": TestnetConfig(
        network="local",
        explorer_api="http://localhost:18332",
        faucet_url="http://localhost:3000/faucet",
        faucet_amount_sats=100_000_000,
        block_time_seconds=2,
        confirmation_depth=0,
    ),
    "woc_testnet": TestnetConfig(
        network="testnet",
        explorer_api="https://testnet.whatsonchain.com/api/v1",
        faucet_url="https://testnet.bitcoincloud.net/faucet",
        faucet_amount_sats=50_000_000,
    ),
    "taal_testnet": TestnetConfig(
        network="testnet",
        explorer_api="https://mapi.taal.com",
        mapi_endpoint="https://testnet.mapi.taal.com/mapi",
        faucet_url="https://testnet.taal.com/faucet",
        faucet_amount_sats=100_000_000,
    ),
}


def get_config(preset: str = "woc_testnet") -> TestnetConfig:
    """Get testnet configuration by preset name."""
    return TESTNET_PRESETS.get(preset, TESTNET_PRESETS["woc_testnet"])
