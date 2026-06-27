#!/bin/bash
# Atlas Protocol — Run Node Cluster
#
# Starts multiple Atlas nodes as background processes
# for local testnet simulation.
#
# Usage: ./scripts/run_node_cluster.sh [num_nodes] [duration_seconds]
#   num_nodes: number of nodes (default: 5)
#   duration_seconds: how long to run (default: 60)
#
# Author: Tomas Diaz <tomas@bsv.direct>
# License: CC0 1.0 Universal

set -e

NODES="${1:-5}"
DURATION="${2:-60}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "========================================"
echo "  Atlas Protocol — Node Cluster"
echo "========================================"
echo "Nodes:    $NODES"
echo "Duration: ${DURATION}s"
echo "========================================"
echo ""

cd "$PROJECT_DIR"

# Check manifest exists
if [ ! -f "testnet_manifest.json" ]; then
    echo "ERROR: testnet_manifest.json not found."
    echo "Run ./scripts/init_testnet.sh first."
    exit 1
fi

# Start nodes as background Python processes
echo "[1/3] Starting $NODES Atlas nodes..."
PIDS=()

for i in $(seq 1 $NODES); do
    PORT=$((4242 + i - 1))
    LOG="testnet_data/node_${i}.log"

    echo "  Starting node_$i on port $PORT..."

    python3 -c "
import sys, time
sys.path.insert(0, '.')
from oabq.atlas.node import AtlasNode, NodeConfig
from oabq.atlas.bsv.spv_wallet import SPVWallet

wallet = SPVWallet(seed_phrase='atlas_cluster_node_${i}')
config = NodeConfig(
    node_id='node_$i',
    private_key=wallet.master_key.private_key,
    pubkey=wallet.get_new_address(),
    roles=['sae_worker'] if $i % 2 == 1 else ['validator'],
    capabilities=['gpu_cuda'],
    model_ids=['qwen-agentworld-35b-a3b'],
    storage_dir='./testnet_data/node_$i',
    listen_addr='127.0.0.1:$PORT',
    bootstrap_peers=[f'127.0.0.1:{4242 + j}' for j in range($NODES) if j != $i - 1],
    stake_sats=50000 if $i % 2 == 1 else 10000,
)
node = AtlasNode(config)
node.start()
print(f'Node $i started on port $PORT', flush=True)

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    node.stop()
    print(f'Node $i stopped', flush=True)
" > "$LOG" 2>&1 &

    PIDS+=($!)
    sleep 0.5
done

echo ""
echo "[2/3] $NODES nodes running. PIDs: ${PIDS[@]}"
echo ""
echo "Logs:"
for i in $(seq 1 $NODES); do
    echo "  node_$i: testnet_data/node_${i}.log"
done

echo ""
echo "[3/3] Running for ${DURATION}s..."
echo "Press Ctrl+C to stop early"
echo ""

# Wait for duration or interrupt
cleanup() {
    echo ""
    echo "Stopping nodes..."
    for pid in "${PIDS[@]}"; do
        kill $pid 2>/dev/null || true
    done
    wait
    echo "All nodes stopped."
}
trap cleanup EXIT

sleep "$DURATION"
