#!/usr/bin/env python3
"""
Atlas Protocol — Tokenomics & Economic Engine v0.1

Manages incentive distribution, staking mechanics, slashing logic,
treasury governance, and reward forecasting for the Atlas network.

Core concepts:
  - SAT (Bitcoin SV) is the native unit of account
  - No proprietary token — uses BSV directly for minimal friction
  - Stake-weighted voting for governance
  - Dynamic reward adjustment based on network demand
  - Insurance pool covers unjustified slashes

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import json
import time
import hashlib
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict

import numpy as np


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TokenomicsConfig:
    """Economic parameters for the Atlas Protocol."""

    # Staking requirements (sats)
    min_stake_sae_worker: int = 50_000
    min_stake_tracer: int = 50_000
    min_stake_validator: int = 10_000
    min_stake_labeler: int = 5_000
    min_stake_archivist: int = 20_000

    # Reward splits (per task)
    worker_split: float = 0.60
    validator_split: float = 0.30  # 10% each x 3 validators
    archivist_split: float = 0.05
    treasury_split: float = 0.05

    # Slashing rates
    slash_sae_worker: float = 1.00  # 100%
    slash_tracer: float = 0.50
    slash_validator: float = 1.00
    slash_labeler: float = 0.20

    # Insurance pool
    insurance_premium_pct: float = 0.01  # 1% of each reward
    insurance_min_balance: int = 1_000_000  # 0.01 BSV

    # Dynamic pricing
    base_reward_sats: int = 100_000
    demand_multiplier: float = 1.0  # Adjusts based on pending tasks

    # Reputation
    reputation_max: float = 100.0
    reputation_min: float = 0.0
    reputation_ban_threshold: float = 30.0
    reputation_decay_daily: float = 0.5  # Passive decay
    reputation_reward_bonus: float = 0.05  # 5% extra per 10 points above 80

    # Treasury
    treasury_governance_threshold: int = 500_000  # Min stake to propose
    treasury_voting_period_days: int = 7
    treasury_quorum_pct: float = 0.30  # 30% of total stake must vote
    treasury_pass_pct: float = 0.60  # 60% approval required

    # Epoch settings
    epoch_duration_days: int = 7
    epoch_inflation_rate: float = 0.0  # No inflation (fixed supply BSV)

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# Reward Models
# ============================================================================

@dataclass
class RewardEstimate:
    """Forecasted reward for a worker."""
    role: str
    tasks_per_week: int
    avg_reward_per_task: int
    reputation_bonus_pct: float
    gross_weekly_sats: int
    insurance_premium: int
    net_weekly_sats: int
    net_weekly_bsv: float
    annual_projection_sats: int
    annual_projection_usd: float  # At current BSV price

    def to_dict(self) -> Dict:
        return asdict(self)


class IncentiveCalculator:
    """
    Calculate expected returns for Atlas network participants.

    Helps workers decide whether to join and how much to stake.
    """

    def __init__(self, config: TokenomicsConfig, bsv_price_usd: float = 50.0):
        self.config = config
        self.bsv_price_usd = bsv_price_usd

    def estimate_worker_rewards(
        self,
        role: str,
        tasks_per_week: int = 10,
        reputation: float = 80.0,
        network_demand: float = 1.0,  # 1.0 = normal, >1 = high demand
    ) -> RewardEstimate:
        """
        Estimate weekly rewards for a worker.

        Args:
            role: Worker role (sae_worker, tracer, validator, labeler, archivist)
            tasks_per_week: Expected tasks completed per week
            reputation: Current reputation score (0-100)
            network_demand: Demand multiplier (affects reward size)

        Returns:
            RewardEstimate with detailed breakdown
        """
        base_reward = int(self.config.base_reward_sats * network_demand)

        # Reputation bonus
        bonus_pct = 0.0
        if reputation > 80:
            bonus_pct = (reputation - 80) / 10 * self.config.reputation_reward_bonus

        gross_per_task = int(base_reward * self.config.worker_split * (1 + bonus_pct))
        gross_weekly = gross_per_task * tasks_per_week

        # Insurance premium
        insurance = int(gross_weekly * self.config.insurance_premium_pct)
        net_weekly = gross_weekly - insurance

        annual = net_weekly * 52

        return RewardEstimate(
            role=role,
            tasks_per_week=tasks_per_week,
            avg_reward_per_task=gross_per_task,
            reputation_bonus_pct=bonus_pct * 100,
            gross_weekly_sats=gross_weekly,
            insurance_premium=insurance,
            net_weekly_sats=net_weekly,
            net_weekly_bsv=net_weekly / 100_000_000,
            annual_projection_sats=annual,
            annual_projection_usd=annual / 100_000_000 * self.bsv_price_usd,
        )

    def compare_roles(self, tasks_per_week: int = 10, reputation: float = 80.0) -> List[RewardEstimate]:
        """Compare expected returns across all roles."""
        roles = ["sae_worker", "tracer", "validator", "labeler", "archivist"]
        return [self.estimate_worker_rewards(r, tasks_per_week, reputation) for r in roles]

    def calculate_roi(
        self,
        role: str,
        stake_sats: int,
        tasks_per_week: int = 10,
        reputation: float = 80.0,
        weeks: int = 52,
    ) -> Dict:
        """
        Calculate Return on Investment (ROI) for staking.

        Returns:
            {"stake_sats": int, "total_rewards_sats": int, "roi_pct": float,
             "payback_weeks": float, "risk_score": float}
        """
        estimate = self.estimate_worker_rewards(role, tasks_per_week, reputation)
        total_rewards = estimate.net_weekly_sats * weeks
        roi_pct = (total_rewards / stake_sats) * 100 if stake_sats > 0 else 0
        payback = stake_sats / estimate.net_weekly_sats if estimate.net_weekly_sats > 0 else float('inf')

        # Risk: probability of slashing (based on historical data, simulated)
        slash_rate = {
            "sae_worker": 0.05,
            "tracer": 0.03,
            "validator": 0.02,
            "labeler": 0.01,
            "archivist": 0.001,
        }.get(role, 0.05)

        risk_score = slash_rate * self.config.__dict__.get(f"slash_{role}", 1.0) * 100

        return {
            "stake_sats": stake_sats,
            "stake_bsv": stake_sats / 100_000_000,
            "total_rewards_sats": total_rewards,
            "total_rewards_bsv": total_rewards / 100_000_000,
            "total_rewards_usd": total_rewards / 100_000_000 * self.bsv_price_usd,
            "roi_pct": roi_pct,
            "payback_weeks": payback,
            "risk_score": risk_score,
            "annual_yield_pct": roi_pct / weeks * 52,
        }


# ============================================================================
# Treasury & Governance
# ============================================================================

@dataclass
class TreasuryProposal:
    """A proposal for treasury fund allocation."""
    proposal_id: str
    title: str
    description: str
    proposer_pubkey: str

    # Financial
    amount_sats: int
    recipient_address: str
    category: str  # "development", "research", "infrastructure", "marketing"

    # Voting
    votes_for: Dict[str, int] = field(default_factory=dict)  # pubkey -> stake_weight
    votes_against: Dict[str, int] = field(default_factory=dict)
    votes_abstain: Dict[str, int] = field(default_factory=dict)

    # Timing
    created_at: float = 0.0
    voting_ends_at: float = 0.0
    executed_at: Optional[float] = None

    # Status
    status: str = "pending"  # pending, active, passed, rejected, executed

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()

    @property
    def total_votes_for(self) -> int:
        return sum(self.votes_for.values())

    @property
    def total_votes_against(self) -> int:
        return sum(self.votes_against.values())

    @property
    def total_votes(self) -> int:
        return self.total_votes_for + self.total_votes_against + sum(self.votes_abstain.values())

    @property
    def approval_pct(self) -> float:
        total = self.total_votes_for + self.total_votes_against
        return self.total_votes_for / total * 100 if total > 0 else 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


class TreasuryGovernance:
    """
    Decentralized treasury governance for Atlas Protocol.

    Stake-weighted voting on fund allocation. No token — uses BSV stake
    directly as voting power.
    """

    def __init__(self, config: TokenomicsConfig):
        self.config = config
        self.balance_sats: int = 0
        self.proposals: Dict[str, TreasuryProposal] = {}
        self.stake_registry: Dict[str, int] = {}  # pubkey -> current stake
        self.proposal_history: List[str] = []

        # Funding sources
        self.total_inflows: int = 0
        self.total_outflows: int = 0

    def deposit(self, amount_sats: int, from_pubkey: str):
        """Deposit funds into treasury."""
        self.balance_sats += amount_sats
        self.total_inflows += amount_sats
        print(f"[Treasury] Deposit: +{amount_sats:,} sats from {from_pubkey[:16]}...")
        print(f"[Treasury] Balance: {self.balance_sats:,} sats")

    def register_stake(self, pubkey: str, stake_sats: int):
        """Register or update a node's stake for voting power."""
        self.stake_registry[pubkey] = stake_sats
        print(f"[Treasury] Registered stake: {pubkey[:16]}... = {stake_sats:,} sats")

    def create_proposal(
        self,
        title: str,
        description: str,
        proposer_pubkey: str,
        amount_sats: int,
        recipient_address: str,
        category: str = "development",
    ) -> Optional[TreasuryProposal]:
        """
        Create a new treasury proposal.

        Requires minimum stake to propose.
        """
        proposer_stake = self.stake_registry.get(proposer_pubkey, 0)
        if proposer_stake < self.config.treasury_governance_threshold:
            print(f"[Treasury] Proposal rejected: insufficient stake ({proposer_stake:,} < {self.config.treasury_governance_threshold:,})")
            return None

        if amount_sats > self.balance_sats:
            print(f"[Treasury] Proposal rejected: insufficient funds ({amount_sats:,} > {self.balance_sats:,})")
            return None

        proposal_id = hashlib.sha256(
            f"{proposer_pubkey}{title}{time.time()}".encode()
        ).hexdigest()[:16]

        voting_period = self.config.treasury_voting_period_days * 86400

        proposal = TreasuryProposal(
            proposal_id=proposal_id,
            title=title,
            description=description,
            proposer_pubkey=proposer_pubkey,
            amount_sats=amount_sats,
            recipient_address=recipient_address,
            category=category,
            voting_ends_at=time.time() + voting_period,
            status="active",
        )

        self.proposals[proposal_id] = proposal
        self.proposal_history.append(proposal_id)

        print(f"[Treasury] Proposal created: {proposal_id}")
        print(f"[Treasury]   Title: {title}")
        print(f"[Treasury]   Amount: {amount_sats:,} sats")
        print(f"[Treasury]   Voting ends: {proposal.voting_ends_at}")

        return proposal

    def vote(
        self,
        proposal_id: str,
        voter_pubkey: str,
        vote: str,  # "for", "against", "abstain"
    ) -> bool:
        """
        Cast a stake-weighted vote on a proposal.

        Vote weight = current stake of voter.
        """
        proposal = self.proposals.get(proposal_id)
        if not proposal or proposal.status != "active":
            print(f"[Treasury] Vote failed: proposal {proposal_id} not active")
            return False

        if time.time() > proposal.voting_ends_at:
            print(f"[Treasury] Vote failed: voting period ended")
            return False

        stake = self.stake_registry.get(voter_pubkey, 0)
        if stake == 0:
            print(f"[Treasury] Vote failed: no registered stake")
            return False

        # Remove previous vote from same voter
        proposal.votes_for.pop(voter_pubkey, None)
        proposal.votes_against.pop(voter_pubkey, None)
        proposal.votes_abstain.pop(voter_pubkey, None)

        # Record new vote
        if vote == "for":
            proposal.votes_for[voter_pubkey] = stake
        elif vote == "against":
            proposal.votes_against[voter_pubkey] = stake
        elif vote == "abstain":
            proposal.votes_abstain[voter_pubkey] = stake
        else:
            return False

        print(f"[Treasury] Vote recorded: {voter_pubkey[:16]}... voted {vote} (weight: {stake:,})")
        return True

    def finalize_proposal(self, proposal_id: str) -> bool:
        """
        Finalize a proposal after voting period ends.

        Checks quorum and approval threshold.
        """
        proposal = self.proposals.get(proposal_id)
        if not proposal:
            return False

        if proposal.status != "active":
            return proposal.status in ("passed", "executed")

        if time.time() < proposal.voting_ends_at:
            print(f"[Treasury] Cannot finalize: voting still active")
            return False

        total_stake = sum(self.stake_registry.values())
        quorum = total_stake * self.config.treasury_quorum_pct

        if proposal.total_votes < quorum:
            proposal.status = "rejected"
            print(f"[Treasury] Proposal {proposal_id}: REJECTED (quorum not met: {proposal.total_votes:,} < {quorum:,.0f})")
            return False

        if proposal.approval_pct >= self.config.treasury_pass_pct * 100:
            proposal.status = "passed"
            print(f"[Treasury] Proposal {proposal_id}: PASSED ({proposal.approval_pct:.1f}% approval)")
            return True
        else:
            proposal.status = "rejected"
            print(f"[Treasury] Proposal {proposal_id}: REJECTED ({proposal.approval_pct:.1f}% approval < {self.config.treasury_pass_pct*100}%)")
            return False

    def execute_proposal(self, proposal_id: str) -> bool:
        """Execute a passed proposal, transferring funds."""
        proposal = self.proposals.get(proposal_id)
        if not proposal or proposal.status != "passed":
            return False

        if proposal.amount_sats > self.balance_sats:
            print(f"[Treasury] Execution failed: insufficient balance")
            return False

        self.balance_sats -= proposal.amount_sats
        self.total_outflows += proposal.amount_sats
        proposal.status = "executed"
        proposal.executed_at = time.time()

        print(f"[Treasury] Proposal {proposal_id}: EXECUTED")
        print(f"[Treasury]   Transferred: {proposal.amount_sats:,} sats to {proposal.recipient_address[:20]}...")
        print(f"[Treasury]   New balance: {self.balance_sats:,} sats")

        return True

    def get_stats(self) -> Dict:
        """Get treasury statistics."""
        active = sum(1 for p in self.proposals.values() if p.status == "active")
        passed = sum(1 for p in self.proposals.values() if p.status == "passed")
        executed = sum(1 for p in self.proposals.values() if p.status == "executed")
        rejected = sum(1 for p in self.proposals.values() if p.status == "rejected")

        return {
            "balance_sats": self.balance_sats,
            "balance_bsv": self.balance_sats / 100_000_000,
            "total_inflows": self.total_inflows,
            "total_outflows": self.total_outflows,
            "total_stake_power": sum(self.stake_registry.values()),
            "registered_voters": len(self.stake_registry),
            "proposals": {
                "total": len(self.proposals),
                "active": active,
                "passed": passed,
                "executed": executed,
                "rejected": rejected,
            },
        }


# ============================================================================
# Insurance Pool
# ============================================================================

class InsurancePool:
    """
    Insurance pool to cover unjustified slashes and node failures.

    Funded by 1% of every reward. Payouts require multi-sig approval
    from validators with >90 reputation.
    """

    def __init__(self, config: TokenomicsConfig):
        self.config = config
        self.balance_sats: int = 0
        self.premiums_collected: int = 0
        self.payouts: List[Dict] = []
        self.claims: List[Dict] = []

    def collect_premium(self, reward_sats: int) -> int:
        """Collect insurance premium from a reward distribution."""
        premium = int(reward_sats * self.config.insurance_premium_pct)
        self.balance_sats += premium
        self.premiums_collected += premium
        return premium

    def file_claim(
        self,
        claimant_pubkey: str,
        reason: str,
        evidence_hash: str,
        amount_requested: int,
    ) -> str:
        """File an insurance claim."""
        claim_id = hashlib.sha256(
            f"{claimant_pubkey}{reason}{time.time()}".encode()
        ).hexdigest()[:16]

        claim = {
            "claim_id": claim_id,
            "claimant": claimant_pubkey,
            "reason": reason,
            "evidence_hash": evidence_hash,
            "amount_requested": amount_requested,
            "amount_approved": 0,
            "status": "pending",
            "votes": {},  # validator_pubkey -> approval_amount
            "created_at": time.time(),
        }

        self.claims.append(claim)
        print(f"[Insurance] Claim filed: {claim_id}")
        print(f"[Insurance]   Amount: {amount_requested:,} sats")
        print(f"[Insurance]   Reason: {reason}")

        return claim_id

    def vote_claim(
        self,
        claim_id: str,
        validator_pubkey: str,
        validator_reputation: float,
        approve_amount: int,
    ) -> bool:
        """Validator votes on claim approval amount."""
        if validator_reputation < 90:
            print(f"[Insurance] Vote rejected: reputation {validator_reputation} < 90")
            return False

        for claim in self.claims:
            if claim["claim_id"] == claim_id:
                claim["votes"][validator_pubkey] = approve_amount

                # Check if consensus reached (2-of-3 validators)
                total_approved = sum(claim["votes"].values())
                if total_approved >= claim["amount_requested"] and claim["status"] == "pending":
                    claim["status"] = "approved"
                    claim["amount_approved"] = min(total_approved, claim["amount_requested"])

                    # Payout
                    if claim["amount_approved"] <= self.balance_sats:
                        self.balance_sats -= claim["amount_approved"]
                        self.payouts.append(claim)
                        print(f"[Insurance] Claim {claim_id}: APPROVED and PAID ({claim['amount_approved']:,} sats)")
                    else:
                        claim["status"] = "underfunded"
                        print(f"[Insurance] Claim {claim_id}: APPROVED but UNDERFUNDED")

                return True

        return False

    def get_stats(self) -> Dict:
        return {
            "balance_sats": self.balance_sats,
            "premiums_collected": self.premiums_collected,
            "total_payouts": sum(p.get("amount_approved", 0) for p in self.payouts),
            "claims_filed": len(self.claims),
            "claims_approved": len([c for c in self.claims if c["status"] == "approved"]),
            "claims_pending": len([c for c in self.claims if c["status"] == "pending"]),
        }


# ============================================================================
# Demo
# ============================================================================

def demo_tokenomics():
    """Demonstrate tokenomics engine."""
    print("=" * 60)
    print("ATLAS PROTOCOL — TOKENOMICS & ECONOMICS DEMO")
    print("=" * 60)
    print()

    config = TokenomicsConfig()
    calc = IncentiveCalculator(config, bsv_price_usd=50.0)

    # 1. Compare roles
    print("1. REWARD COMPARISON (10 tasks/week, reputation=80)")
    print("-" * 60)
    for estimate in calc.compare_roles(tasks_per_week=10, reputation=80.0):
        print(f"  {estimate.role:<15} {estimate.net_weekly_sats:>10,} sats/week  ({estimate.net_weekly_bsv:.6f} BSV)")
        print(f"                 {estimate.annual_projection_sats:>10,} sats/year  (~${estimate.annual_projection_usd:,.2f} USD)")
        print()

    # 2. ROI analysis
    print("2. ROI ANALYSIS (52 weeks, reputation=90)")
    print("-" * 60)
    for role in ["sae_worker", "validator", "archivist"]:
        stake = getattr(config, f"min_stake_{role}", 50000)
        roi = calc.calculate_roi(role, stake, tasks_per_week=15, reputation=90.0, weeks=52)
        print(f"  {role:<15} Stake: {roi['stake_bsv']:.4f} BSV")
        print(f"                 Annual: {roi['total_rewards_bsv']:.4f} BSV (${roi['total_rewards_usd']:,.2f})")
        print(f"                 ROI: {roi['roi_pct']:.1f}%  Payback: {roi['payback_weeks']:.1f} weeks")
        print(f"                 Risk: {roi['risk_score']:.1f}/100")
        print()

    # 3. Treasury governance
    print("3. TREASURY GOVERNANCE")
    print("-" * 60)
    treasury = TreasuryGovernance(config)

    # Initial funding
    treasury.deposit(10_000_000, "donor_1")

    # Register stakes
    for i, (pubkey, stake) in enumerate([
        ("pk_sae_1", 100_000),
        ("pk_sae_2", 80_000),
        ("pk_val_1", 50_000),
        ("pk_val_2", 40_000),
        ("pk_arch_1", 30_000),
    ]):
        treasury.register_stake(pubkey, stake)

    # Create proposal
    prop = treasury.create_proposal(
        title="Fund OABQ CUDA Kernel Optimization",
        description="Hire CUDA specialist to optimize oabq_binary_gemv kernel to 60% of cuBLAS FP16 performance.",
        proposer_pubkey="pk_sae_1",
        amount_sats=2_000_000,
        recipient_address="addr_cuda_dev_1",
        category="development",
    )

    if prop:
        # Vote
        treasury.vote(prop.proposal_id, "pk_sae_1", "for")
        treasury.vote(prop.proposal_id, "pk_sae_2", "for")
        treasury.vote(prop.proposal_id, "pk_val_1", "for")
        treasury.vote(prop.proposal_id, "pk_val_2", "against")
        treasury.vote(prop.proposal_id, "pk_arch_1", "abstain")

        # Fast-forward time (for demo)
        prop.voting_ends_at = time.time() - 1

        # Finalize
        treasury.finalize_proposal(prop.proposal_id)
        treasury.execute_proposal(prop.proposal_id)

    print()
    print("Treasury Stats:")
    for k, v in treasury.get_stats().items():
        print(f"  {k}: {v}")

    # 4. Insurance pool
    print()
    print("4. INSURANCE POOL")
    print("-" * 60)
    insurance = InsurancePool(config)

    # Collect premiums from 100 tasks
    for _ in range(100):
        insurance.collect_premium(100_000)

    print(f"  Balance: {insurance.balance_sats:,} sats")

    # File claim
    claim_id = insurance.file_claim(
        claimant_pubkey="pk_sae_1",
        reason="Unjustified slash: validator incorrectly rejected valid checkpoint with MSE=0.029",
        evidence_hash="sha256:abc123...",
        amount_requested=50_000,
    )

    # Vote
    insurance.vote_claim(claim_id, "pk_val_1", 95.0, 30_000)
    insurance.vote_claim(claim_id, "pk_val_2", 92.0, 25_000)

    print()
    print("Insurance Stats:")
    for k, v in insurance.get_stats().items():
        print(f"  {k}: {v}")

    print()
    print("=" * 60)
    print("TOKENOMICS DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    demo_tokenomics()
