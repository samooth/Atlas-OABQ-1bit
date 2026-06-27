#!/bin/bash
# Atlas Protocol — BSV Testnet Initialization Script
# 
# Usage: ./scripts/init_testnet.sh [preset] [nodes] [features]
#   preset: local (default), woc_testnet, taal_testnet
#   nodes: number of nodes (default: 5)
#   features: number of initial features (default: 10)
#
# Author: Tomas Diaz <tomas@bsv.direct>
# License: CC0 1.0 Universal

set -e

PRESET="${1:-local}"
NODES="${2:-5}"
FEATURES="${3:-10}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "========================================"
echo "  Atlas Protocol — Testnet Init"
echo "========================================"
echo "Preset:   $PRESET"
echo "Nodes:    $NODES"
echo "Features: $FEATURES"
echo "========================================"
echo ""

cd "$PROJECT_DIR"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found"
    exit 1
fi

# Check dependencies
echo "[1/4] Checking dependencies..."
python3 -c "import torch, numpy" 2>/dev/null || {
    echo "Installing Python dependencies..."
    pip install -r requirements.txt
}

# Create testnet data directory
echo "[2/4] Creating testnet data directory..."
mkdir -p testnet_data
rm -rf testnet_data/*

# Run deployment
echo "[3/4] Deploying Atlas Protocol to testnet..."
echo ""
python3 -m scripts.deploy_testnet \
    --preset "$PRESET" \
    --nodes "$NODES" \
    --features "$FEATURES" \
    --simulate \
    --output ./testnet_manifest.json

echo ""
echo "[4/4] Deployment complete!"
echo ""
echo "Next steps:"
echo "  - View manifest: cat testnet_manifest.json | jq ."
echo "  - Start explorer: open docs/html/atlas_explorer.html"
echo "  - Run node cluster: ./scripts/run_node_cluster.sh"
echo ""
echo "========================================"
