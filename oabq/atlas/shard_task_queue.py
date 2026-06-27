"""
SAE-CT Shard CRDT Task Queue v1.0
Distributed task queue with conflict-free replicated data types.

Author: Tomás Díaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import hashlib
import time
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import json


class TaskStatus(Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    VALIDATED = "validated"
    REJECTED = "rejected"


class TaskType(Enum):
    SAE_TRAIN = "sae_train"
    CAUSAL_TRACE = "causal_trace"
    LABEL = "label"
    VALIDATE = "validate"


@dataclass
class Task:
    """Single task in the distributed queue."""
    task_id: str
    task_type: str
    model_id: str
    target: Dict  # {layer_id: int, behavior_id: str, ...}
    status: str = "pending"
    assignee: Optional[str] = None
    result_hash: Optional[str] = None
    validations: List[Dict] = field(default_factory=list)
    reward_sats: int = 100000
    deadline: float = 0.0
    created_at: float = field(default_factory=time.time)
    priority: int = 0  # Higher = more urgent

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> 'Task':
        return cls(**d)

    def compute_id(self) -> str:
        """Deterministic task ID from content."""
        content = f"{self.task_type}:{self.model_id}:{json.dumps(self.target, sort_keys=True)}"
        return hashlib.sha256(content.encode()).hexdigest()[:32]


class CRDTTaskQueue:
    """
    Conflict-free Replicated Data Type for task queue.
    Each node maintains a local copy; merges are commutative and associative.
    """

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.tasks: Dict[str, Task] = {}
        self.assigned_by_me: Set[str] = set()  # Tasks I claimed
        self.completed_by_me: Set[str] = set()  # Tasks I completed

    def add_task(self, task: Task) -> bool:
        """Add a new task. Returns True if new."""
        if task.task_id not in self.tasks:
            self.tasks[task.task_id] = task
            return True
        return False

    def claim_task(self, task_id: str, worker_id: str, stake: int) -> bool:
        """
        Claim a task for execution.
        Resolution: first claim wins (timestamp-based), or higher stake wins.
        """
        task = self.tasks.get(task_id)
        if not task:
            return False

        if task.status == TaskStatus.PENDING.value:
            task.status = TaskStatus.ASSIGNED.value
            task.assignee = worker_id
            task.deadline = time.time() + 86400  # 24h
            self.assigned_by_me.add(task_id) if worker_id == self.node_id else None
            return True

        # If already assigned, check if we can override (higher stake)
        if task.status == TaskStatus.ASSIGNED.value:
            # In real implementation, compare on-chain stake
            pass

        return False

    def submit_result(self, task_id: str, result_hash: str, worker_id: str) -> bool:
        """Submit task result."""
        task = self.tasks.get(task_id)
        if not task or task.assignee != worker_id:
            return False

        task.status = TaskStatus.COMPLETED.value
        task.result_hash = result_hash
        self.completed_by_me.add(task_id) if worker_id == self.node_id else None
        return True

    def add_validation(self, task_id: str, validator_id: str, vote: str, 
                     evidence: str, stake: int) -> bool:
        """Add a validation vote to a completed task."""
        task = self.tasks.get(task_id)
        if not task or task.status != TaskStatus.COMPLETED.value:
            return False

        task.validations.append({
            'validator': validator_id,
            'vote': vote,
            'evidence': evidence,
            'stake': stake,
            'timestamp': time.time(),
        })

        # Check consensus
        approvals = sum(1 for v in task.validations if v['vote'] == 'approve')
        rejections = sum(1 for v in task.validations if v['vote'] == 'reject')

        if approvals >= 3 and rejections == 0:
            task.status = TaskStatus.VALIDATED.value
        elif rejections >= 2:
            task.status = TaskStatus.REJECTED.value
            task.assignee = None  # Reassign

        return True

    def merge(self, other: 'CRDTTaskQueue') -> int:
        """
        Merge another CRDTTaskQueue into this one.
        Returns number of conflicts resolved.
        """
        conflicts = 0

        for task_id, other_task in other.tasks.items():
            if task_id not in self.tasks:
                self.tasks[task_id] = other_task
            else:
                local_task = self.tasks[task_id]

                # LWW (Last Write Wins) for status
                if other_task.status != local_task.status:
                    # Prefer more advanced status
                    status_order = ['pending', 'assigned', 'completed', 'validated', 'rejected']
                    other_idx = status_order.index(other_task.status)
                    local_idx = status_order.index(local_task.status)

                    if other_idx > local_idx:
                        local_task.status = other_task.status
                        conflicts += 1

                # Merge validations (set union)
                local_validators = {v['validator'] for v in local_task.validations}
                for v in other_task.validations:
                    if v['validator'] not in local_validators:
                        local_task.validations.append(v)
                        conflicts += 1

                # If I completed it but other validated, accept validation
                if (task_id in self.completed_by_me and 
                    other_task.status == TaskStatus.VALIDATED.value):
                    local_task.status = TaskStatus.VALIDATED.value

        return conflicts

    def get_pending(self, task_types: Optional[List[str]] = None, 
                    limit: int = 10) -> List[Task]:
        """Get pending tasks matching criteria."""
        pending = [t for t in self.tasks.values() 
                   if t.status == TaskStatus.PENDING.value]

        if task_types:
            pending = [t for t in pending if t.task_type in task_types]

        pending.sort(key=lambda t: (-t.priority, t.created_at))
        return pending[:limit]

    def get_for_validation(self, limit: int = 10) -> List[Task]:
        """Get completed tasks awaiting validation."""
        completed = [t for t in self.tasks.values()
                     if t.status == TaskStatus.COMPLETED.value
                     and len(t.validations) < 3]
        return completed[:limit]

    def get_my_tasks(self) -> List[Task]:
        """Get tasks assigned to this node."""
        return [self.tasks[tid] for tid in self.assigned_by_me 
                if tid in self.tasks]

    def to_json(self) -> str:
        return json.dumps({
            'node_id': self.node_id,
            'tasks': {tid: t.to_dict() for tid, t in self.tasks.items()},
        }, indent=2)

    @classmethod
    def from_json(cls, data: str) -> 'CRDTTaskQueue':
        d = json.loads(data)
        queue = cls(d['node_id'])
        for tid, tdata in d['tasks'].items():
            queue.tasks[tid] = Task.from_dict(tdata)
        return queue


class BehaviorSharder:
    """Deterministic sharding of behaviors across workers."""

    def __init__(self, num_workers: int):
        self.num_workers = num_workers

    def assign(self, behavior_id: str) -> int:
        """Deterministically assign behavior to worker."""
        h = int(hashlib.sha256(behavior_id.encode()).hexdigest(), 16)
        return h % self.num_workers

    def get_shard_for_worker(self, worker_id: int, all_behaviors: List[str]) -> List[str]:
        """Get all behaviors assigned to a specific worker."""
        return [b for b in all_behaviors if self.assign(b) == worker_id]


if __name__ == '__main__':
    # Test CRDT merge
    q1 = CRDTTaskQueue('node_a')
    q2 = CRDTTaskQueue('node_b')

    task = Task(
        task_id='abc123',
        task_type='sae_train',
        model_id='qwen',
        target={'layer_id': 20},
        reward_sats=100000,
    )
    task.task_id = task.compute_id()

    q1.add_task(task)
    q1.claim_task(task.task_id, 'node_a', 50000)

    # Node B sees the task but doesn't know it's claimed yet
    q2.add_task(task)

    # Merge
    conflicts = q1.merge(q2)
    print(f"Merged with {conflicts} conflicts")
    print(f"Task status: {q1.tasks[task.task_id].status}")

    # Node B later learns of claim
    q2.claim_task(task.task_id, 'node_a', 50000)
    q1.merge(q2)
    print(f"After sync: {q1.tasks[task.task_id].status}")
