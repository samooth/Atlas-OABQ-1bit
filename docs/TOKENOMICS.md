# Atlas Protocol Tokenomics & Economics

## Overview

The Atlas Protocol uses **Bitcoin SV (BSV)** as its native unit of account. No proprietary token is issued — this minimizes friction, leverages existing infrastructure, and ensures the economic model is transparent and auditable on-chain.

---

## Economic Principles

1. **Stake-weighted participation**: All node roles require a BSV stake as collateral against malicious behavior.
2. **Pay-for-performance**: Workers earn only when their output is validated by independent validators.
3. **Dynamic pricing**: Rewards adjust based on network demand (pending tasks vs. available workers).
4. **Insurance coverage**: 1% of every reward funds a pool that protects against unjustified slashes.
5. **Decentralized governance**: Stake-weighted voting on treasury fund allocation.

---

## Staking Requirements

| Role | Minimum Stake | Slashing Rate | Primary Risk |
|------|--------------|---------------|--------------|
| SAE Worker | 50,000 sats | 100% | Invalid checkpoint (MSE mismatch) |
| Tracer Worker | 50,000 sats | 50% | Non-reproducible trace |
| Validator | 10,000 sats | 100% | Incorrect validation vote |
| Labeler | 5,000 sats | 20% | Incorrect label consensus |
| Archivist | 20,000 sats | 0.1% | Data unavailability |

---

## Reward Distribution (Per Task)

```
Total Reward: 100,000 sats (base, adjustable by demand)

Worker (executor):        60,000 sats  (60%)
Validators (3 x 10%):     30,000 sats  (30%)
Archivist (seeder):        5,000 sats  (5%)
Treasury (protocol):        5,000 sats  (5%)
---
Insurance premium (1%):    1,000 sats  (deducted from worker portion)
```

**Net worker reward**: 59,000 sats per validated task.

---

## Reputation System

Reputation (0-100) affects:
- **Reward bonus**: +5% per 10 points above 80 (max +10% at 100)
- **Task priority**: High-reputation workers get first claim on high-reward tasks
- **Voting weight**: In governance, 1 sat = 1 vote, but reputation >90 unlocks veto on slashing appeals
- **Ban threshold**: Reputation <30 = banned from network, stake confiscated

### Reputation Changes

| Event | Delta | Notes |
|-------|-------|-------|
| Task validated | +5 | Per successful completion |
| Task rejected | -20 | Per failed validation |
| Slash event | -20 + slash amount | Double penalty |
| Passive (daily) | -0.5 | Inactivity decay |
| Governance vote | +1 | Per proposal voted on |
| Appeal won | +10 | Successful insurance claim |

---

## Dynamic Pricing

```python
base_reward = 100_000  # sats
demand_multiplier = max(0.5, min(2.0, pending_tasks / active_workers))
actual_reward = base_reward * demand_multiplier
```

| Demand Level | Multiplier | Scenario |
|-------------|-----------|----------|
| 0.5x | Low | Many workers, few tasks |
| 1.0x | Normal | Balanced market |
| 1.5x | High | Many tasks, few workers |
| 2.0x | Critical | Urgent tasks (e.g., new model release) |

---

## ROI Calculator

Example: SAE Worker on RTX 4090

| Parameter | Value |
|-----------|-------|
| Stake | 50,000 sats (0.0005 BSV) |
| Tasks/week | 15 |
| Avg reward/task | 59,000 sats |
| Weekly gross | 885,000 sats |
| Annual gross | 46,020,000 sats |
| BSV price | $50 |
| Annual USD | $23.01 |
| ROI (52w) | 920% |
| Payback | 0.6 weeks |

*Note: These are protocol-level rewards. Actual profitability depends on electricity costs, GPU depreciation, and BSV price volatility.*

---

## Treasury Governance

### Proposal Lifecycle

```
Create (min 500k sats stake) ──▶ Active (7 days) ──▶ Finalize
                                      │
                                      ▼
                              Vote (stake-weighted)
                                      │
                    ┌─────────────────┼─────────────────┐
                    │                 │                 │
                    ▼                 ▼                 ▼
              Quorum <30%        Approve <60%      Approve >=60%
                    │                 │                 │
                    ▼                 ▼                 ▼
               Rejected           Rejected           Passed
                                                          │
                                                          ▼
                                                       Execute
                                                    (transfer BSV)
```

### Proposal Categories

| Category | Typical Amount | Examples |
|----------|---------------|----------|
| Development | 1-3M sats | CUDA optimization, UI improvements |
| Research | 2-5M sats | MoE-aware SAEs, new circuit algorithms |
| Infrastructure | 1-2M sats | Archivist node subsidies, DHT seeds |
| Marketing | 0.5-1M sats | Documentation, conference presentations |

---

## Insurance Pool

### Coverage
- Unjustified slashes (validator error)
- Node hardware failure during active task
- Data corruption in Hypercore feeds (archivist fault)

### Payout Rules
- Requires 2-of-3 validator approval (reputation >90)
- Max payout: 100% of slashed amount
- Pool must maintain minimum balance: 1M sats

### Premium Collection
```python
premium = reward * 0.01  # 1% of every reward
```

---

## Economic Attack Vectors

| Attack | Cost | Mitigation |
|--------|------|------------|
| Sybil (fake workers) | 50k sats per node | Stake + reputation history |
| Front-running (claim tasks) | None | Commit-reveal scheme |
| Validator collusion | 30k sats (3 validators) | Random validator selection |
| DoS (claim but don't complete) | 10% stake burn | 24h timeout + slash |
| Governance takeover | 50%+ of total stake | No single entity can acquire |

---

## References

- BSV Consensus: `bsv_consensus.py`
- Treasury Governance: `atlas_tokenomics.py`
- Staking UI: `staking_ui.html`
- Insurance: `atlas_tokenomics.py` (InsurancePool class)
