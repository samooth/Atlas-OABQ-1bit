"""
SAE-CT BSV Consensus v1.0
Smart contracts, staking, and validation on Bitcoin SV.

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import hashlib
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json


class TxType(Enum):
    FEATURE_DISCOVERY = "feature_discovery"
    FEATURE_VALIDATION = "feature_validation"
    CIRCUIT_PUBLICATION = "circuit_publication"
    REWARD_DISTRIBUTION = "reward_distribution"
    STAKE_DEPOSIT = "stake_deposit"
    STAKE_SLASH = "stake_slash"


@dataclass
class BSVTransaction:
    """Simulated BSV transaction (1Sat Ordinals style)."""
    tx_id: str
    tx_type: str
    sender: str
    payload: Dict
    amount_sats: int
    fee_sats: int = 0
    timestamp: float = field(default_factory=time.time)
    confirmations: int = 0
    block_height: int = 0

    def to_ordinal_script(self) -> str:
        """Generate the ordinal inscription script."""
        payload_json = json.dumps(self.payload, sort_keys=True)
        return f"""
        OP_FALSE
        OP_IF
            OP_PUSH "ord"
            OP_PUSH "application/json"
            OP_PUSH "{payload_json}"
        OP_ENDIF
        """

    def verify(self) -> bool:
        """Verify transaction signature (simplified)."""
        # In real implementation: verify ECDSA signature
        return len(self.tx_id) == 64 and self.amount_sats >= 0


class StakeManager:
    """Manages staking and slashing for all node roles."""

    STAKE_REQUIREMENTS = {
        'sae_worker': 50000,
        'tracer_worker': 50000,
        'validator': 10000,
        'labeler': 5000,
        'archivist': 20000,
    }

    SLASH_RATES = {
        'sae_worker': 1.0,      # 100%
        'tracer_worker': 0.5,   # 50%
        'validator': 1.0,       # 100%
        'labeler': 0.2,         # 20%
    }

    def __init__(self):
        self.stakes: Dict[str, int] = {}  # pubkey -> sats
        self.reputation: Dict[str, float] = {}  # pubkey -> score 0-100
        self.slash_history: Dict[str, List[Dict]] = {}  # pubkey -> slashes
        self.insurance_pool: int = 0

    def deposit_stake(self, pubkey: str, role: str, amount: int) -> bool:
        """Deposit stake for a role."""
        required = self.STAKE_REQUIREMENTS.get(role, 0)
        if amount < required:
            return False

        self.stakes[pubkey] = self.stakes.get(pubkey, 0) + amount
        if pubkey not in self.reputation:
            self.reputation[pubkey] = 50.0
        return True

    def slash(self, pubkey: str, role: str, reason: str) -> int:
        """Slash a node's stake. Returns amount slashed."""
        current_stake = self.stakes.get(pubkey, 0)
        rate = self.SLASH_RATES.get(role, 0.2)
        slash_amount = int(current_stake * rate)

        self.stakes[pubkey] = current_stake - slash_amount

        if pubkey not in self.slash_history:
            self.slash_history[pubkey] = []
        self.slash_history[pubkey].append({
            'amount': slash_amount,
            'reason': reason,
            'timestamp': time.time(),
        })

        # Update reputation
        self.reputation[pubkey] = max(0, self.reputation[pubkey] - 20)

        # 10% to insurance pool
        insurance = int(slash_amount * 0.1)
        self.insurance_pool += insurance

        return slash_amount - insurance

    def get_reputation(self, pubkey: str) -> float:
        """Get reputation score (0-100)."""
        return self.reputation.get(pubkey, 0)

    def can_participate(self, pubkey: str, role: str) -> bool:
        """Check if node can participate in a role."""
        required = self.STAKE_REQUIREMENTS.get(role, 0)
        return self.stakes.get(pubkey, 0) >= required and self.reputation.get(pubkey, 0) >= 30

    def release_stake(self, pubkey: str, amount: int) -> bool:
        """Release stake (after task completion)."""
        if self.stakes.get(pubkey, 0) < amount:
            return False
        self.stakes[pubkey] -= amount
        return True


class RewardDistributor:
    """Distributes rewards for completed tasks."""

    REWARD_SPLIT = {
        'worker': 0.60,
        'validators': 0.30,  # 10% each x 3
        'archivist': 0.05,
        'treasury': 0.05,
    }

    def __init__(self, stake_manager: StakeManager):
        self.stake_manager = stake_manager
        self.treasury: int = 0

    def distribute(self, task: Dict, validations: List[Dict]) -> Dict[str, int]:
        """
        Distribute reward for a validated task.
        Returns mapping of pubkey -> sats.
        """
        total_reward = task.get('reward_sats', 100000)

        distributions = {}

        # Worker (60%)
        worker = task.get('assignee')
        if worker:
            worker_amount = int(total_reward * self.REWARD_SPLIT['worker'])
            distributions[worker] = worker_amount
            self.stake_manager.release_stake(worker, worker_amount)

        # Validators (30% = 10% each)
        validator_amount = int(total_reward * 0.10)
        for v in validations[:3]:
            val_id = v['validator']
            distributions[val_id] = distributions.get(val_id, 0) + validator_amount
            self.stake_manager.release_stake(val_id, validator_amount)

        # Archivist (5%)
        archivist_amount = int(total_reward * self.REWARD_SPLIT['archivist'])
        # In real implementation, distribute to archivists who served data

        # Treasury (5%)
        treasury_amount = int(total_reward * self.REWARD_SPLIT['treasury'])
        self.treasury += treasury_amount

        return distributions

    def create_distribution_tx(self, task_id: str, distributions: Dict[str, int]) -> BSVTransaction:
        """Create a reward distribution transaction."""
        tx_id = hashlib.sha256(
            (task_id + str(time.time())).encode()
        ).hexdigest()

        return BSVTransaction(
            tx_id=tx_id,
            tx_type=TxType.REWARD_DISTRIBUTION.value,
            sender='atlas_treasury',
            payload={
                'task_id': task_id,
                'distributions': distributions,
            },
            amount_sats=sum(distributions.values()),
        )


class CommitRevealScheme:
    """Commit-reveal scheme for front-running protection."""

    def __init__(self):
        self.commits: Dict[str, Dict] = {}  # tx_id -> {hash, timestamp, pubkey}

    def commit(self, pubkey: str, data: str) -> str:
        """Commit to data without revealing it."""
        commit_hash = hashlib.sha256(data.encode()).hexdigest()
        self.commits[commit_hash] = {
            'pubkey': pubkey,
            'timestamp': time.time(),
            'revealed': False,
        }
        return commit_hash

    def reveal(self, commit_hash: str, data: str) -> bool:
        """Reveal committed data."""
        if commit_hash not in self.commits:
            return False

        expected = hashlib.sha256(data.encode()).hexdigest()
        if expected != commit_hash:
            return False

        self.commits[commit_hash]['revealed'] = True
        return True

    def verify_priority(self, commit_hash: str, other_hash: str) -> bool:
        """Check if commit_hash has priority over other_hash."""
        if commit_hash not in self.commits or other_hash not in self.commits:
            return False
        return self.commits[commit_hash]['timestamp'] < self.commits[other_hash]['timestamp']


class BSVConsensusEngine:
    """Main BSV consensus engine for the Atlas network."""

    def __init__(self):
        self.stake_manager = StakeManager()
        self.reward_distributor = RewardDistributor(self.stake_manager)
        self.commit_reveal = CommitRevealScheme()
        self.transactions: List[BSVTransaction] = []
        self.block_height = 0

    def process_feature_discovery(self, pubkey: str, feature_data: Dict, stake: int) -> bool:
        """Process a feature discovery claim."""
        if not self.stake_manager.can_participate(pubkey, 'sae_worker'):
            return False

        # Commit-reveal for priority
        if 'commit_hash' in feature_data:
            if not self.commit_reveal.reveal(
                feature_data['commit_hash'], 
                json.dumps(feature_data, sort_keys=True)
            ):
                return False

        tx = BSVTransaction(
            tx_id=hashlib.sha256(json.dumps(feature_data).encode()).hexdigest(),
            tx_type=TxType.FEATURE_DISCOVERY.value,
            sender=pubkey,
            payload=feature_data,
            amount_sats=1,  # 1 sat for ordinal
        )
        self.transactions.append(tx)
        return True

    def process_feature_validation(self, pubkey: str, validation_data: Dict) -> bool:
        """Process a validation vote."""
        if not self.stake_manager.can_participate(pubkey, 'validator'):
            return False

        tx = BSVTransaction(
            tx_id=hashlib.sha256(json.dumps(validation_data).encode()).hexdigest(),
            tx_type=TxType.FEATURE_VALIDATION.value,
            sender=pubkey,
            payload=validation_data,
            amount_sats=1,
        )
        self.transactions.append(tx)
        return True

    def mine_block(self) -> int:
        """Simulate block mining (in real: wait for BSV block)."""
        self.block_height += 1
        for tx in self.transactions:
            if tx.confirmations == 0:
                tx.confirmations = 1
                tx.block_height = self.block_height
        return self.block_height


if __name__ == '__main__':
    engine = BSVConsensusEngine()

    # Deposit stakes
    engine.stake_manager.deposit_stake('worker_1', 'sae_worker', 50000)
    engine.stake_manager.deposit_stake('validator_1', 'validator', 10000)

    # Feature discovery
    feature = {
        'feature_id': 'layer_20_47312',
        'model_id': 'qwen',
        'discoverer': 'worker_1',
    }
    result = engine.process_feature_discovery('worker_1', feature, 50000)
    print(f"Feature discovery processed: {result}")

    # Validation
    validation = {
        'feature_id': 'layer_20_47312',
        'validator': 'validator_1',
        'vote': 'approve',
    }
    result = engine.process_feature_validation('validator_1', validation)
    print(f"Validation processed: {result}")

    # Mine block
    height = engine.mine_block()
    print(f"Block mined: {height}")
    print(f"Reputation of worker_1: {engine.stake_manager.get_reputation('worker_1')}")
