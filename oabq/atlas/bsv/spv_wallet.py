"""
SAE-CT SPV Wallet v1.0
Lightweight BSV wallet for node operations.

Author: Tomas Diaz <tomas@bsv.direct>
License: CC0 1.0 Universal
"""

import hashlib
import hmac
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json


@dataclass
class HDKey:
    """Hierarchical Deterministic Key (BIP32 simplified)."""
    private_key: str
    public_key: str
    chain_code: str
    index: int = 0
    depth: int = 0

    def derive_child(self, index: int) -> 'HDKey':
        """Derive child key at given index."""
        data = bytes.fromhex(self.public_key) + index.to_bytes(4, 'big')
        h = hmac.new(bytes.fromhex(self.chain_code), data, hashlib.sha512).digest()

        child_priv = (int(h[:32].hex(), 16) + int(self.private_key, 16)) % (2**256)
        child_chain = h[32:].hex()

        # Generate public key from private (simplified)
        child_pub = hashlib.sha256(str(child_priv).encode()).hexdigest()[:64]

        return HDKey(
            private_key=format(child_priv, '064x'),
            public_key=child_pub,
            chain_code=child_chain,
            index=index,
            depth=self.depth + 1,
        )

    def sign(self, message: str) -> str:
        """Simplified ECDSA signature (placeholder)."""
        return hashlib.sha256((message + self.private_key).encode()).hexdigest()[:64]

    def get_address(self) -> str:
        """Generate BSV address from public key."""
        h = hashlib.sha256(bytes.fromhex(self.public_key)).digest()
        r = hashlib.new('ripemd160', h).digest()
        return r.hex()[:40]


class SPVWallet:
    """
    Simplified SPV wallet for Atlas nodes.
    Manages HD keys, UTXOs, and transactions.
    """

    def __init__(self, seed_phrase: Optional[str] = None):
        if seed_phrase is None:
            seed_phrase = hashlib.sha256(str(time.time()).encode()).hexdigest()[:32]

        self.seed = seed_phrase
        self.master_key = self._derive_master_key()
        self.keys: Dict[int, HDKey] = {0: self.master_key}
        self.utxos: List[Dict] = []
        self.transactions: List[Dict] = []
        self.balance_sats = 0

    def _derive_master_key(self) -> HDKey:
        """Derive master key from seed."""
        seed_bytes = self.seed.encode()
        h = hashlib.sha512(seed_bytes).digest()
        priv = h[:32].hex()
        pub = hashlib.sha256(str(priv).encode()).hexdigest()[:64]
        chain = h[32:].hex()
        return HDKey(private_key=priv, public_key=pub, chain_code=chain)

    def get_new_address(self, index: Optional[int] = None) -> str:
        """Generate new receiving address."""
        if index is None:
            index = len(self.keys)

        if index not in self.keys:
            self.keys[index] = self.master_key.derive_child(index)

        return self.keys[index].get_address()

    def add_utxo(self, tx_id: str, vout: int, amount: int, address: str):
        """Add UTXO to wallet."""
        self.utxos.append({
            'tx_id': tx_id,
            'vout': vout,
            'amount': amount,
            'address': address,
            'spent': False,
        })
        self.balance_sats += amount

    def create_transaction(self, outputs: List[Tuple[str, int]], fee: int = 500) -> Dict:
        """
        Create a transaction (simplified, no real script).
        Returns unsigned transaction.
        """
        total_out = sum(amount for _, amount in outputs) + fee

        # Select UTXOs (simplified FIFO)
        inputs = []
        input_total = 0
        for utxo in self.utxos:
            if utxo['spent']:
                continue
            inputs.append(utxo)
            input_total += utxo['amount']
            if input_total >= total_out:
                break

        if input_total < total_out:
            raise ValueError("Insufficient funds")

        # Mark inputs as spent
        for utxo in inputs:
            utxo['spent'] = True

        # Change output
        change = input_total - total_out
        if change > 0:
            outputs.append((self.get_new_address(), change))

        tx = {
            'version': 1,
            'inputs': [{'tx_id': u['tx_id'], 'vout': u['vout']} for u in inputs],
            'outputs': [{'address': addr, 'amount': amt} for addr, amt in outputs],
            'fee': fee,
            'lock_time': 0,
        }

        # Sign inputs (simplified)
        tx['signatures'] = []
        for i, inp in enumerate(inputs):
            key = self.keys.get(i, self.master_key)
            sig = key.sign(json.dumps(tx, sort_keys=True))
            tx['signatures'].append(sig)

        # Generate tx_id
        tx['tx_id'] = hashlib.sha256(json.dumps(tx, sort_keys=True).encode()).hexdigest()

        self.transactions.append(tx)
        self.balance_sats -= total_out

        return tx

    def create_ordinal_inscription(self, payload: str, content_type: str = 'application/json') -> Dict:
        """Create 1Sat Ordinals inscription transaction."""
        # Inscription output (1 sat)
        inscription_addr = self.get_new_address()

        tx = self.create_transaction([
            (inscription_addr, 1),  # 1 sat for ordinal
        ], fee=1000)

        # Add inscription data (in real: OP_FALSE OP_IF OP_PUSH "ord" ...)
        tx['inscription'] = {
            'content_type': content_type,
            'payload': payload,
        }

        return tx

    def get_balance(self) -> int:
        return self.balance_sats

    def get_utxos(self) -> List[Dict]:
        return [u for u in self.utxos if not u['spent']]


class NodeWalletManager:
    """Manages wallet operations for Atlas nodes."""

    def __init__(self, node_id: str, seed: Optional[str] = None):
        self.node_id = node_id
        self.wallet = SPVWallet(seed)
        self.role_wallets: Dict[str, int] = {}  # role -> key index

    def get_role_address(self, role: str) -> str:
        """Get dedicated address for a role."""
        if role not in self.role_wallets:
            self.role_wallets[role] = len(self.role_wallets) + 1

        return self.wallet.get_new_address(self.role_wallets[role])

    def stake_for_role(self, role: str, amount: int) -> Dict:
        """Create staking transaction for a role."""
        stake_addr = self.get_role_address(role)

        tx = self.wallet.create_transaction([
            (stake_addr, amount),
        ])

        tx['stake_metadata'] = {
            'role': role,
            'node_id': self.node_id,
            'lock_period': 604800,  # 7 days in seconds
        }

        return tx

    def receive_reward(self, amount: int, from_tx: str) -> bool:
        """Record incoming reward."""
        self.wallet.add_utxo(from_tx, 0, amount, self.wallet.get_new_address())
        return True


if __name__ == '__main__':
    wallet = SPVWallet("test_seed_for_demo")

    # Fund wallet (simulated faucet)
    wallet.add_utxo('faucet_tx_1', 0, 1000000, wallet.get_new_address())
    print("Wallet balance: %d sats" % wallet.get_balance())

    # Create transaction
    tx = wallet.create_transaction([
        ('recipient_addr_1', 50000),
        ('recipient_addr_2', 30000),
    ])
    print("Transaction created: %s" % tx['tx_id'][:16])
    print("Balance after tx: %d sats" % wallet.get_balance())

    # Create ordinal
    ordinal_tx = wallet.create_ordinal_inscription('{"feature_id":"layer_20_47312"}')
    print("Ordinal tx: %s" % ordinal_tx['tx_id'][:16])
    print("Contains inscription: %s" % (ordinal_tx.get('inscription') is not None))
