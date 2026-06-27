"""
SAE-CT Hypercore Feeds v1.0
Append-only P2P logs for activations, features, and circuits.

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import hashlib
import json
import time
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import struct


@dataclass
class FeedBlock:
    """Single block in a Hypercore feed."""
    seq: int
    data: bytes
    hash: str
    prev_hash: str
    timestamp: float
    signature: str

    def verify(self) -> bool:
        """Verify block integrity."""
        computed = hashlib.sha256(self.data).hexdigest()
        return computed == self.hash

    def serialize(self) -> bytes:
        return struct.pack('<Q', self.seq) + self.data


class HypercoreFeed:
    """
    Simulated Hypercore feed (append-only log with Merkle tree).
    In production, this would use the actual Hypercore protocol.
    """

    def __init__(self, name: str, key: str, storage_dir: str = './feeds'):
        self.name = name
        self.key = key
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.blocks: List[FeedBlock] = []
        self.head = 0
        self.peers: List[str] = []  # Connected peer addresses
        self.on_append: Optional[Callable] = None

        # Load existing blocks
        self._load()

    def _load(self):
        """Load existing blocks from disk."""
        feed_file = self.storage_dir / f"{self.key}.feed"
        if feed_file.exists():
            with open(feed_file, 'rb') as f:
                while True:
                    header = f.read(12)
                    if len(header) < 12:
                        break
                    seq, data_len = struct.unpack('<QI', header)
                    data = f.read(data_len)
                    prev_hash_len = struct.unpack('<I', f.read(4))[0]
                    prev_hash = f.read(prev_hash_len).decode()
                    sig_len = struct.unpack('<I', f.read(4))[0]
                    sig = f.read(sig_len).decode()

                    block = FeedBlock(
                        seq=seq, data=data,
                        hash=hashlib.sha256(data).hexdigest(),
                        prev_hash=prev_hash,
                        timestamp=time.time(),
                        signature=sig,
                    )
                    self.blocks.append(block)
                    self.head = seq + 1

    def _save(self):
        """Persist blocks to disk."""
        feed_file = self.storage_dir / f"{self.key}.feed"
        with open(feed_file, 'wb') as f:
            for block in self.blocks:
                f.write(struct.pack('<QI', block.seq, len(block.data)))
                f.write(block.data)
                prev_hash = block.prev_hash.encode()
                f.write(struct.pack('<I', len(prev_hash)) + prev_hash)
                sig = block.signature.encode()
                f.write(struct.pack('<I', len(sig)) + sig)

    def append(self, data: bytes, signer_key: str) -> FeedBlock:
        """Append a new block to the feed."""
        prev_hash = self.blocks[-1].hash if self.blocks else '0' * 64

        block = FeedBlock(
            seq=self.head,
            data=data,
            hash=hashlib.sha256(data).hexdigest(),
            prev_hash=prev_hash,
            timestamp=time.time(),
            signature=hashlib.sha256(data + signer_key.encode()).hexdigest()[:32],
        )

        self.blocks.append(block)
        self.head += 1
        self._save()

        if self.on_append:
            self.on_append(block)

        return block

    def get(self, seq: int) -> Optional[FeedBlock]:
        """Get block by sequence number."""
        if 0 <= seq < len(self.blocks):
            return self.blocks[seq]
        return None

    def get_range(self, start: int, end: int) -> List[FeedBlock]:
        """Get blocks in range [start, end)."""
        return self.blocks[start:end]

    def replicate_to(self, peer_addr: str):
        """Announce feed to a peer."""
        self.peers.append(peer_addr)

    def sync_with(self, other_feed: 'HypercoreFeed') -> int:
        """Sync with another feed instance (CRDT merge)."""
        synced = 0
        for block in other_feed.blocks:
            if block.seq >= len(self.blocks):
                self.blocks.append(block)
                self.head = block.seq + 1
                synced += 1
            elif not self.blocks[block.seq].verify():
                # Conflict: different data at same seq
                # Hypercore resolves by hash (longer chain wins)
                if len(block.hash) > len(self.blocks[block.seq].hash):
                    self.blocks[block.seq] = block
                    synced += 1

        if synced > 0:
            self._save()
        return synced

    @property
    def length(self) -> int:
        return len(self.blocks)


class AtlasFeedRegistry:
    """Registry of all Hypercore feeds for the Atlas network."""

    FEED_TYPES = {
        'activation': 'activation-v1',
        'prompt': 'prompt-corpus-v1',
        'feature': 'feature-dict-v1',
        'circuit': 'circuit-graph-v1',
        'validation': 'validation-log-v1',
    }

    def __init__(self, model_id: str, storage_dir: str = './feeds'):
        self.model_id = model_id
        self.storage_dir = storage_dir
        self.feeds: Dict[str, HypercoreFeed] = {}

    def get_feed(self, feed_type: str, layer_id: Optional[int] = None) -> HypercoreFeed:
        """Get or create a feed."""
        base_key = f"{self.model_id}-{self.FEED_TYPES[feed_type]}"
        if layer_id is not None:
            base_key += f"-layer{layer_id}"

        key = hashlib.sha256(base_key.encode()).hexdigest()[:16]

        if key not in self.feeds:
            self.feeds[key] = HypercoreFeed(
                name=base_key,
                key=key,
                storage_dir=self.storage_dir,
            )

        return self.feeds[key]

    def append_activation(self, layer_id: int, activation_data: bytes, signer: str):
        """Append activation block."""
        feed = self.get_feed('activation', layer_id)
        return feed.append(activation_data, signer)

    def append_feature(self, feature_data: Dict, signer: str):
        """Append feature discovery block."""
        feed = self.get_feed('feature')
        data = json.dumps(feature_data).encode('utf-8')
        return feed.append(data, signer)

    def append_circuit(self, circuit_data: Dict, signer: str):
        """Append circuit publication block."""
        feed = self.get_feed('circuit')
        data = json.dumps(circuit_data).encode('utf-8')
        return feed.append(data, signer)

    def append_validation(self, validation_data: Dict, signer: str):
        """Append validation vote block."""
        feed = self.get_feed('validation')
        data = json.dumps(validation_data).encode('utf-8')
        return feed.append(data, signer)


if __name__ == '__main__':
    registry = AtlasFeedRegistry('qwen-agentworld-35b-a3b', '/tmp/atlas_feeds')

    # Append activation
    block = registry.append_activation(20, b'float16_tensor_data...', 'worker_1')
    print(f"Appended activation block: seq={block.seq}, hash={block.hash[:16]}...")

    # Append feature
    feature = {
        'feature_id': 'layer_20_47312',
        'layer': 20,
        'label': 'Golden Gate Bridge',
        'confidence': 0.94,
    }
    block = registry.append_feature(feature, 'discoverer_1')
    print(f"Appended feature block: seq={block.seq}")

    # Sync simulation
    feed = registry.get_feed('feature')
    feed2 = HypercoreFeed('feature-copy', feed.key, '/tmp/atlas_feeds2')
    feed2.sync_with(feed)
    print(f"Synced {feed2.length} blocks")
