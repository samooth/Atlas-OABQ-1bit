"""
SAE-CT Node v1.0
Complete distributed node for Atlas Protocol.

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import time
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from oabq.atlas.wire_protocol import WireProtocolHandler, MessageType, PeerInfo, SAE_CT_Message
from oabq.atlas.hypercore_feeds import AtlasFeedRegistry
from oabq.atlas.shard_task_queue import CRDTTaskQueue, Task, TaskType, BehaviorSharder
from oabq.atlas.bsv.consensus import BSVConsensusEngine, StakeManager


@dataclass
class NodeConfig:
    """Configuration for an Atlas node."""
    node_id: str
    private_key: str
    pubkey: str
    roles: List[str] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    model_ids: List[str] = field(default_factory=list)
    storage_dir: str = './atlas_data'
    listen_addr: str = '0.0.0.0:4242'
    bootstrap_peers: List[str] = field(default_factory=list)
    stake_sats: int = 0


class AtlasNode:
    """Complete Atlas Protocol node."""

    def __init__(self, config: NodeConfig):
        self.config = config
        self.running = False
        self.wire = WireProtocolHandler(config.node_id, config.private_key, self._on_message)
        self.feeds = AtlasFeedRegistry(
            model_id=config.model_ids[0] if config.model_ids else 'default',
            storage_dir=config.storage_dir + '/feeds',
        )
        self.tasks = CRDTTaskQueue(config.node_id)
        self.consensus = BSVConsensusEngine()
        self.peers: Dict[str, Dict] = {}
        self._threads: List[threading.Thread] = []
        print("[AtlasNode] Initialized: %s" % config.node_id)
        print("  Roles: %s" % str(config.roles))
        print("  Models: %s" % str(config.model_ids))

    def _on_message(self, msg: SAE_CT_Message, addr: str):
        print("[Node:%s] Received %s from %s" % (self.config.node_id, MessageType(msg.msg_type).name, addr))

    def start(self):
        self.running = True
        if self.config.stake_sats > 0:
            for role in self.config.roles:
                self.consensus.stake_manager.deposit_stake(
                    self.config.pubkey, role, self.config.stake_sats
                )
        t_heartbeat = threading.Thread(target=self._heartbeat_loop, daemon=True)
        t_heartbeat.start()
        self._threads.append(t_heartbeat)
        print("[AtlasNode] Started: %s" % self.config.node_id)

    def stop(self):
        self.running = False
        for t in self._threads:
            t.join(timeout=5.0)
        print("[AtlasNode] Stopped: %s" % self.config.node_id)

    def _heartbeat_loop(self):
        while self.running:
            time.sleep(30.0)

    def connect_to_peer(self, addr: str) -> bool:
        info = PeerInfo(
            node_id=self.config.node_id,
            pubkey=self.config.pubkey,
            roles=self.config.roles,
            capabilities=self.config.capabilities,
            model_ids=self.config.model_ids,
            feed_heads={},
            stake_sats=self.config.stake_sats,
        )
        handshake = self.wire.create_handshake(info)
        print("[Node] Handshake sent to %s" % addr)
        self.peers[addr] = {'addr': addr, 'status': 'handshaking'}
        return True

    def create_task(self, task_type: str, target: Dict, reward: int = 100000) -> Task:
        task = Task(task_id='', task_type=task_type,
                    model_id=self.config.model_ids[0] if self.config.model_ids else 'default',
                    target=target, reward_sats=reward)
        task.task_id = task.compute_id()
        self.tasks.add_task(task)
        print("[Node] Task created: %s" % task.task_id)
        return task

    def claim_task(self, task_id: str) -> bool:
        success = self.tasks.claim_task(task_id, self.config.node_id, self.config.stake_sats)
        if success:
            print("[Node] Task claimed: %s" % task_id)
        return success

    def submit_result(self, task_id: str, result_hash: str) -> bool:
        success = self.tasks.submit_result(task_id, result_hash, self.config.node_id)
        if success:
            print("[Node] Result submitted: %s" % task_id)
        return success

    def validate_task(self, task_id: str, vote: str, evidence: str) -> bool:
        success = self.tasks.add_validation(task_id, self.config.node_id, vote, evidence, self.config.stake_sats)
        if success:
            print("[Node] Validation submitted: %s -> %s" % (task_id, vote))
            self.consensus.process_feature_validation(self.config.pubkey,
                {'task_id': task_id, 'vote': vote, 'evidence': evidence})
        return success

    def publish_feature(self, feature_data: Dict) -> bool:
        block = self.feeds.append_feature(feature_data, self.config.node_id)
        self.consensus.process_feature_discovery(self.config.pubkey, feature_data, self.config.stake_sats)
        print("[Node] Feature published: %s" % feature_data.get('feature_id'))
        return True

    def get_stats(self) -> Dict:
        return {
            'node_id': self.config.node_id,
            'roles': self.config.roles,
            'peers': len(self.peers),
            'tasks': len(self.tasks.tasks),
            'pending': len(self.tasks.get_pending()),
            'my_tasks': len(self.tasks.get_my_tasks()),
            'reputation': self.consensus.stake_manager.get_reputation(self.config.pubkey),
            'stake': self.consensus.stake_manager.stakes.get(self.config.pubkey, 0),
            'feeds': {name: feed.length for name, feed in self.feeds.feeds.items()},
        }


def demo_atlas_network():
    print("=" * 60)
    print("DEMO: 3-Node Atlas Network")
    print("=" * 60)
    print()

    config1 = NodeConfig(
        node_id='sae_worker_1', private_key='sk1', pubkey='pk1',
        roles=['sae_worker'], capabilities=['gpu_cuda', 'fp16'],
        model_ids=['qwen-agentworld-35b-a3b'],
        storage_dir='/tmp/atlas/node1', stake_sats=50000,
    )
    config2 = NodeConfig(
        node_id='validator_1', private_key='sk2', pubkey='pk2',
        roles=['validator'], capabilities=['gpu_cuda'],
        model_ids=['qwen-agentworld-35b-a3b'],
        storage_dir='/tmp/atlas/node2', stake_sats=10000,
    )
    config3 = NodeConfig(
        node_id='archivist_1', private_key='sk3', pubkey='pk3',
        roles=['archivist'], capabilities=['high_storage'],
        model_ids=['qwen-agentworld-35b-a3b'],
        storage_dir='/tmp/atlas/node3', stake_sats=20000,
    )

    nodes = [AtlasNode(c) for c in [config1, config2, config3]]

    for node in nodes:
        node.start()

    print("Connecting peers...")
    nodes[0].connect_to_peer('validator_1:4242')
    nodes[0].connect_to_peer('archivist_1:4242')
    nodes[1].connect_to_peer('sae_worker_1:4242')
    nodes[2].connect_to_peer('sae_worker_1:4242')

    print()
    print("Creating SAE training task...")
    task = nodes[0].create_task('sae_train', {'layer_id': 20}, reward=100000)

    nodes[0].claim_task(task.task_id)
    nodes[0].submit_result(task.task_id, 'hash_of_sae_checkpoint')
    nodes[1].validate_task(task.task_id, 'approve', 'reconstruction_mse_0.03')

    print()
    print("Publishing feature discovery...")
    nodes[0].publish_feature({
        'feature_id': 'layer_20_47312',
        'layer': 20,
        'label': 'Golden Gate Bridge',
        'confidence': 0.94,
    })

    print()
    print("Mining BSV block...")
    for node in nodes:
        height = node.consensus.mine_block()
    print("Block height: %d" % height)

    print()
    print("=" * 60)
    print("NODE STATISTICS")
    print("=" * 60)
    for node in nodes:
        stats = node.get_stats()
        print("\n%s:" % stats['node_id'])
        print("  Reputation: %.1f" % stats['reputation'])
        print("  Stake: %d sats" % stats['stake'])
        print("  Tasks: %d total, %d pending" % (stats['tasks'], stats['pending']))
        print("  My tasks: %d" % stats['my_tasks'])
        print("  Feeds: %s" % str(stats['feeds']))

    for node in nodes:
        node.stop()

    print()
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    demo_atlas_network()
