"""
SAE-CT P2P Wire Protocol v1.0
Noise Protocol + Hyperswarm + Message Framing

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import json
import struct
import hashlib
import time
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, asdict
from enum import IntEnum


class MessageType(IntEnum):
    HANDSHAKE = 0x01
    HANDSHAKE_ACK = 0x02
    AUTH = 0x03
    AUTH_ACK = 0x04
    TASK_REQUEST = 0x10
    TASK_ASSIGN = 0x11
    TASK_RESULT = 0x12
    VALIDATION_REQUEST = 0x13
    VALIDATION_VOTE = 0x14
    FEED_SYNC = 0x20
    GOSSIP_TASK = 0x30
    GOSSIP_FEATURE = 0x31
    GOSSIP_HEARTBEAT = 0x32
    PING = 0xF0
    PONG = 0xF1


@dataclass
class PeerInfo:
    """Peer identity and capabilities."""
    node_id: str
    pubkey: str
    roles: List[str]
    capabilities: List[str]
    model_ids: List[str]
    feed_heads: Dict[str, int]
    stake_sats: int = 0
    reputation: float = 50.0
    version: int = 1


@dataclass  
class SAE_CT_Message:
    """Wire message envelope."""
    msg_type: int
    payload: Dict
    timestamp: float
    signature: Optional[str] = None

    def serialize(self) -> bytes:
        body = json.dumps({
            'type': self.msg_type,
            'payload': self.payload,
            'timestamp': self.timestamp,
            'sig': self.signature,
        }).encode('utf-8')
        # Length-prefixed framing
        return struct.pack('<I', len(body)) + body

    @classmethod
    def deserialize(cls, data: bytes) -> 'SAE_CT_Message':
        length = struct.unpack('<I', data[:4])[0]
        body = json.loads(data[4:4+length])
        return cls(
            msg_type=body['type'],
            payload=body['payload'],
            timestamp=body['timestamp'],
            signature=body.get('sig'),
        )


class WireProtocolHandler:
    """
    Handles SAE-CT wire protocol messages.
    Simulates Noise Protocol encryption (simplified for prototype).
    """

    def __init__(self, node_id: str, private_key: str, on_message: Callable):
        self.node_id = node_id
        self.private_key = private_key
        self.on_message = on_message
        self.peers: Dict[str, PeerInfo] = {}
        self.challenges: Dict[str, str] = {}  # node_id -> nonce

    def create_handshake(self, my_info: PeerInfo) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.HANDSHAKE,
            payload=asdict(my_info),
            timestamp=time.time(),
        )

    def handle_handshake(self, msg: SAE_CT_Message, addr: str) -> Optional[SAE_CT_Message]:
        info = PeerInfo(**msg.payload)
        self.peers[info.node_id] = info

        # Generate challenge
        nonce = hashlib.sha256(str(time.time()).encode()).hexdigest()[:16]
        self.challenges[info.node_id] = nonce

        return SAE_CT_Message(
            msg_type=MessageType.HANDSHAKE_ACK,
            payload={
                'status': 'accepted',
                'node_id': self.node_id,
                'challenge': nonce,
            },
            timestamp=time.time(),
        )

    def create_auth(self, challenge: str) -> SAE_CT_Message:
        # Simplified: sign challenge with private key
        sig = hashlib.sha256((challenge + self.private_key).encode()).hexdigest()
        return SAE_CT_Message(
            msg_type=MessageType.AUTH,
            payload={'signature': sig},
            timestamp=time.time(),
        )

    def handle_auth(self, msg: SAE_CT_Message, peer_id: str) -> SAE_CT_Message:
        # Verify signature (simplified)
        challenge = self.challenges.get(peer_id, '')
        expected = hashlib.sha256((challenge + self.private_key).encode()).hexdigest()
        valid = msg.payload.get('signature') == expected

        return SAE_CT_Message(
            msg_type=MessageType.AUTH_ACK,
            payload={'status': 'authenticated' if valid else 'rejected'},
            timestamp=time.time(),
        )

    def create_task_request(self, task_types: List[str], layers: List[int]) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.TASK_REQUEST,
            payload={'task_types': task_types, 'layers': layers},
            timestamp=time.time(),
        )

    def create_task_assign(self, task: Dict) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.TASK_ASSIGN,
            payload=task,
            timestamp=time.time(),
        )

    def create_task_result(self, task_id: str, result_hash: str, proof: str) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.TASK_RESULT,
            payload={'task_id': task_id, 'result_hash': result_hash, 'proof': proof},
            timestamp=time.time(),
        )

    def create_validation_vote(self, task_id: str, vote: str, evidence: str) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.VALIDATION_VOTE,
            payload={'task_id': task_id, 'vote': vote, 'evidence': evidence},
            timestamp=time.time(),
        )

    def create_gossip_task(self, task_id: str, status: str, assignee: str) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.GOSSIP_TASK,
            payload={'task_id': task_id, 'status': status, 'assignee': assignee},
            timestamp=time.time(),
        )

    def create_gossip_feature(self, feature_id: str, layer: int, label: str) -> SAE_CT_Message:
        return SAE_CT_Message(
            msg_type=MessageType.GOSSIP_FEATURE,
            payload={'feature_id': feature_id, 'layer': layer, 'label': label},
            timestamp=time.time(),
        )

    def process_incoming(self, data: bytes, addr: str) -> List[SAE_CT_Message]:
        """Process incoming byte stream, return responses."""
        responses = []
        offset = 0
        while offset < len(data):
            if offset + 4 > len(data):
                break
            msg_len = struct.unpack('<I', data[offset:offset+4])[0]
            if offset + 4 + msg_len > len(data):
                break

            msg = SAE_CT_Message.deserialize(data[offset:offset+4+msg_len])
            offset += 4 + msg_len

            # Route to handler
            if msg.msg_type == MessageType.HANDSHAKE:
                resp = self.handle_handshake(msg, addr)
                if resp:
                    responses.append(resp)
            elif msg.msg_type == MessageType.AUTH:
                peer_id = msg.payload.get('node_id', addr)
                resp = self.handle_auth(msg, peer_id)
                responses.append(resp)
            elif msg.msg_type == MessageType.PING:
                responses.append(SAE_CT_Message(
                    msg_type=MessageType.PONG,
                    payload={'timestamp': msg.timestamp},
                    timestamp=time.time(),
                ))
            else:
                # Pass to application layer
                self.on_message(msg, addr)

        return responses


if __name__ == '__main__':
    def on_msg(msg, addr):
        print(f"Received {msg.msg_type} from {addr}")

    handler = WireProtocolHandler('node_a', 'secret_key_a', on_msg)

    info = PeerInfo('node_a', 'pubkey_a', ['sae_worker'], ['gpu_cuda'], ['qwen'], {})
    handshake = handler.create_handshake(info)
    print(f"Handshake: {len(handshake.serialize())} bytes")

    # Simulate peer handling
    handler2 = WireProtocolHandler('node_b', 'secret_key_b', on_msg)
    responses = handler2.process_incoming(handshake.serialize(), '192.168.1.1')
    print(f"Responses: {len(responses)}")
    for r in responses:
        print(f"  -> {MessageType(r.msg_type).name}")
