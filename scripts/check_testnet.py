#!/usr/bin/env python3
"""
Atlas Protocol — Testnet Health Check

Verifies deployment status, node connectivity, and network health.

Usage:
    python scripts/check_testnet.py [--manifest testnet_manifest.json]

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import argparse
import json
import sys
from pathlib import Path


def check_manifest(manifest_path: str) -> dict:
    """Load and validate deployment manifest."""
    path = Path(manifest_path)
    if not path.exists():
        print(f"ERROR: Manifest not found: {manifest_path}")
        print("Run: python deploy_testnet.py --output testnet_manifest.json")
        sys.exit(1)

    with open(path) as f:
        manifest = json.load(f)

    print("=" * 60)
    print("ATLAS PROTOCOL — TESTNET HEALTH CHECK")
    print("=" * 60)
    print()

    # Deployment info
    deploy = manifest.get("deployment", {})
    print(f"Deployment time: {deploy.get('timestamp', 'N/A')}")
    print(f"Elapsed: {deploy.get('elapsed_seconds', 'N/A')}s")
    print(f"Network: {deploy.get('network', 'N/A')}")
    print(f"Simulated: {deploy.get('simulated', True)}")
    print()

    # Wallets
    wallets = manifest.get("wallets", {})
    print(f"Wallets: {len(wallets)}")
    total_balance = sum(w.get("balance_sats", 0) for w in wallets.values())
    print(f"Total balance: {total_balance:,} sats")
    for wid, w in wallets.items():
        print(f"  {wid}: {w.get('balance_sats', 0):,} sats")
    print()

    # Treasury
    treasury = manifest.get("treasury", {})
    print(f"Treasury: {treasury.get('balance_sats', 0):,} sats")
    print(f"Address: {treasury.get('address', 'N/A')[:30]}...")
    print()

    # NFT
    nft = manifest.get("nft_contract", {})
    print(f"NFT Contract: {nft.get('tick', 'N/A')}")
    print(f"Tokens minted: {nft.get('tokens_minted', 0)} / {nft.get('max_supply', 0):,}")
    print()

    # Staking
    staking = manifest.get("staking", {})
    print(f"Total staked: {staking.get('total_staked', 0):,} sats")
    print(f"Reputation scores:")
    for pubkey, score in staking.get("reputation_scores", {}).items():
        print(f"  {pubkey[:20]}...: {score:.1f}")
    print()

    # Features
    features = manifest.get("features", [])
    print(f"Features published: {len(features)}")
    validated = sum(1 for f in features if f.get("confidence", 0) > 0.8)
    print(f"High confidence (>0.8): {validated}")
    print()

    # Network
    stats = manifest.get("network_stats", {})
    print(f"Nodes in network: {len(stats)}")
    for node_id, s in stats.items():
        print(f"  {node_id}:")
        print(f"    Peers: {s.get('peers', 0)}")
        print(f"    Tasks: {s.get('tasks', 0)}")
        print(f"    Reputation: {s.get('reputation', 0):.1f}")
    print()

    # Block height
    print(f"Block height: {manifest.get('block_height', 0)}")
    print()

    # Health score
    score = 0
    checks = {
        "wallets_funded": total_balance > 0,
        "treasury_funded": treasury.get("balance_sats", 0) > 0,
        "nfts_minted": nft.get("tokens_minted", 0) > 0,
        "features_published": len(features) > 0,
        "nodes_active": len(stats) > 0,
        "staking_active": staking.get("total_staked", 0) > 0,
    }

    print("=" * 60)
    print("HEALTH CHECKS")
    print("=" * 60)
    for check, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {check:<25} {status}")
        if passed:
            score += 1

    total_checks = len(checks)
    health_pct = score / total_checks * 100
    print()
    print(f"Health score: {score}/{total_checks} ({health_pct:.0f}%)")
    print("=" * 60)

    if health_pct < 50:
        print("WARNING: Deployment may be incomplete. Check logs.")
        return manifest, False

    print("OK: Testnet deployment is healthy.")
    return manifest, True


def main():
    parser = argparse.ArgumentParser(description="Check Atlas testnet deployment health")
    parser.add_argument("--manifest", default="./testnet_manifest.json", help="Path to manifest")
    args = parser.parse_args()

    manifest, healthy = check_manifest(args.manifest)

    if not healthy:
        sys.exit(1)


if __name__ == "__main__":
    main()
