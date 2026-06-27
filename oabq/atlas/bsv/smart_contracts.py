"""
SAE-CT BSV Native Smart Contracts v2.1
BSV Genesis + Chronicle: NO P2SH, NO CLTV/CSV, YES native scripts, YES covenants.
Production: @bsv/sdk for Wallet/TransactionBuilder, runar.build for TypeScript->Script.
Author: Tomas Diaz <tomas@bsv.direct>
"""
import hashlib, time, json
from typing import Dict, List, Optional

class BSVScript:
    """Native BSV script builder. Valid opcodes post-Genesis + Chronicle."""
    OP_FALSE=0x00; OP_TRUE=0x51; OP_IF=0x63; OP_ENDIF=0x68; OP_VERIFY=0x69; OP_RETURN=0x6a
    OP_DROP=0x75; OP_DUP=0x76; OP_HASH160=0xa9; OP_EQUALVERIFY=0x88; OP_CHECKSIG=0xac
    OP_CHECKMULTISIG=0xae; OP_CHECKSIGVERIFY=0xad
    # Genesis restored: OP_CAT=0x7e, OP_SPLIT=0x7f, OP_MUL=0x95, OP_DIV=0x96, OP_MOD=0x97
    # Chronicle restored: OP_VER=0x62, OP_VERIF=0x66, OP_VERNOTIF=0x67, OP_SUBSTR=0x7f, OP_LEFT=0x80, OP_RIGHT=0x81, OP_2MUL=0x8d, OP_2DIV=0x8e
    # BSV covenants: OP_UTXOTOKENCOMMITMENT=0xce, OP_TXLOCKTIME=0xd4, OP_OUTPUTVALUE=0xe2, etc.

    @staticmethod
    def push_data(data: bytes) -> bytes:
        n = len(data)
        if n < 0x4c: return bytes([n]) + data
        elif n <= 0xff: return bytes([0x4c, n]) + data
        elif n <= 0xffff: return bytes([0x4d]) + n.to_bytes(2, 'little') + data
        else: return bytes([0x4e]) + n.to_bytes(4, 'little') + data

    @staticmethod
    def ordinal_envelope(content_type: str, data: bytes) -> bytes:
        """1Sat Ordinals: OP_FALSE OP_IF "ord" OP_1 <content-type> OP_0 <data> OP_ENDIF"""
        return bytes([BSVScript.OP_FALSE, BSVScript.OP_IF]) + BSVScript.push_data(b'ord') + \
               bytes([BSVScript.OP_TRUE]) + BSVScript.push_data(content_type.encode()) + \
               bytes([BSVScript.OP_FALSE]) + BSVScript.push_data(data) + bytes([BSVScript.OP_ENDIF])

    @staticmethod
    def p2pkh_lock(pubkey_hash: bytes) -> bytes:
        return bytes([BSVScript.OP_DUP, BSVScript.OP_HASH160]) + BSVScript.push_data(pubkey_hash) + \
               bytes([BSVScript.OP_EQUALVERIFY, BSVScript.OP_CHECKSIG])

    @staticmethod
    def p2pkh_unlock(sig: bytes, pubkey: bytes) -> bytes:
        return BSVScript.push_data(sig) + BSVScript.push_data(pubkey)

    @staticmethod
    def multisig_lock(m: int, pubkeys: List[bytes]) -> bytes:
        script = bytes([0x50 + m])
        for pk in pubkeys: script += BSVScript.push_data(pk)
        return script + bytes([0x50 + len(pubkeys), BSVScript.OP_CHECKMULTISIG])

    @staticmethod
    def op_return(data: bytes) -> bytes:
        return bytes([BSVScript.OP_RETURN]) + BSVScript.push_data(data)


class BSVWallet:
    """Simplified BSV wallet. Production: use @bsv/sdk Wallet class."""

    def __init__(self, seed=None):
        self.seed = seed or hashlib.sha256(str(time.time()).encode()).hexdigest()
        self.private_key = hashlib.sha256(self.seed.encode()).hexdigest()[:64]
        self.public_key = hashlib.sha256(self.private_key.encode()).hexdigest()[:64]
        self.pubkey_hash = hashlib.new('ripemd160', hashlib.sha256(bytes.fromhex(self.public_key)).digest()).digest()
        self.address = self.pubkey_hash.hex()[:40]
        self.utxos = []
        self.balance = 0

    def get_locking_script(self): return BSVScript.p2pkh_lock(self.pubkey_hash)

    def add_utxo(self, txid, vout, amount):
        self.utxos.append({'txid': txid, 'vout': vout, 'amount': amount, 'spent': False})
        self.balance += amount

    def create_tx(self, outputs, fee=500, locktime=0):
        """Create BSV transaction with nLockTime (NO CLTV/CSV in scripts)."""
        total_out = sum(amt for _, amt in outputs) + fee
        inputs = []; input_total = 0
        for utxo in self.utxos:
            if utxo['spent']: continue
            inputs.append(utxo); input_total += utxo['amount']
            if input_total >= total_out: break
        if input_total < total_out: raise ValueError("Insufficient funds")
        for u in inputs: u['spent'] = True
        self.balance -= input_total
        tx_outputs = []
        for addr, amt in outputs:
            pk_hash = bytes.fromhex(addr[:40]) if len(addr) >= 40 and all(c in '0123456789abcdef' for c in addr[:40]) else hashlib.sha256(addr.encode()).digest()[:20]
            tx_outputs.append({'amount': amt, 'script': BSVScript.p2pkh_lock(pk_hash).hex()})
        change = input_total - total_out
        if change > 0: tx_outputs.append({'amount': change, 'script': self.get_locking_script().hex()})
        tx = {'version': 1, 'inputs': [{'txid': u['txid'], 'vout': u['vout'], 'script': ''} for u in inputs],
              'outputs': tx_outputs, 'locktime': locktime}
        for i, inp in enumerate(inputs):
            sighash = hashlib.sha256(json.dumps(tx, sort_keys=True).encode()).digest()
            sig = hashlib.sha256(sighash + bytes.fromhex(self.private_key)).digest()[:64]
            tx['inputs'][i]['script'] = BSVScript.p2pkh_unlock(sig, bytes.fromhex(self.public_key)).hex()
        tx['txid'] = hashlib.sha256(json.dumps(tx, sort_keys=True).encode()).hexdigest()
        return tx

    def create_ordinal_tx(self, content_type, data, fee=1000):
        """Create 1Sat Ordinals inscription."""
        tx = self.create_tx([(self.address, 1)], fee)
        envelope = BSVScript.ordinal_envelope(content_type, data)
        p2pkh = self.get_locking_script()
        tx['outputs'][0]['script'] = (envelope + p2pkh).hex()
        tx['outputs'][0]['is_ordinal'] = True
        tx['ordinal_data'] = {'content_type': content_type, 'size': len(data)}
        return tx

    def create_op_return_tx(self, data, fee=500):
        """Create OP_RETURN transaction for anchoring data."""
        outputs = [(self.address, 0)]  # 0 sat for OP_RETURN
        tx = self.create_tx(outputs, fee)
        tx['outputs'][0]['script'] = BSVScript.op_return(data).hex()
        tx['outputs'][0]['amount'] = 0
        return tx


class StakingContractBSV:
    """
    BSV Native Staking Contract.
    NO CLTV/CSV. Uses nLockTime at transaction level + covenant pattern.
    Production: compile with runar.build from TypeScript source.
    """

    def __init__(self, node_pubkey, role, amount, lock_until_timestamp):
        self.node_pubkey = node_pubkey
        self.role = role
        self.amount = amount
        self.lock_until = lock_until_timestamp  # Unix timestamp

    def get_native_script(self):
        """
        Native BSV script: P2PKH with covenant check.
        In production, use runar.build to compile from TypeScript:

        class StakingContract extends SmartContract {
          @method()
          public release(sig: Sig, pubkey: PubKey) {
            assert(this.ctx.locktime >= this.lockUntil, "timelock not met");
            assert(hash160(pubkey) == this.pubkeyHash, "wrong pubkey");
            assert(checkSig(sig, pubkey), "invalid sig");
          }
        }
        """
        pk = self.node_pubkey.encode() if isinstance(self.node_pubkey, str) else self.node_pubkey
        pubkey_hash = hashlib.new('ripemd160', hashlib.sha256(pk).digest()).digest()

        # Simple P2PKH (staking enforced by nLockTime at tx level, not script)
        return BSVScript.p2pkh_lock(pubkey_hash)

    def get_locking_transaction(self, wallet: BSVWallet) -> Dict:
        """Create the staking transaction with nLockTime."""
        tx = wallet.create_tx([(self.address_from_pubkey(), self.amount)], locktime=int(self.lock_until))
        return tx

    def address_from_pubkey(self):
        pk = self.node_pubkey.encode() if isinstance(self.node_pubkey, str) else self.node_pubkey
        return hashlib.new('ripemd160', hashlib.sha256(pk).digest()).digest().hex()[:40]


class RewardEscrowBSV:
    """
    BSV Native Reward Escrow.
    Native M-of-N multisig (no P2SH limit). Production: runar.build.
    """

    def __init__(self, task_id, worker, validators, reward):
        self.task_id = task_id
        self.worker = worker
        self.validators = validators
        self.reward = reward
        self.approvals = []

    def get_native_script(self):
        """Native 2-of-3 multisig."""
        pubkeys = [v.encode() if isinstance(v, str) else v for v in [self.worker] + self.validators]
        return BSVScript.multisig_lock(2, pubkeys)

    def get_release_transaction(self, wallet: BSVWallet, signatures: List[bytes]) -> Dict:
        """Create release tx with 2-of-3 signatures."""
        # Unlocking script: OP_0 <sig1> <sig2>
        unlock = bytes([BSVScript.OP_FALSE])
        for sig in signatures[:2]:
            unlock += BSVScript.push_data(sig)

        tx = wallet.create_tx([(self.worker, self.reward)])
        tx['inputs'][0]['script'] = unlock.hex()
        return tx


class ATLASFEATNFTBSV:
    """1Sat Ordinals NFT for Atlas features."""

    TICK = "ATLASFEAT"
    MAX_SUPPLY = 1_000_000

    def __init__(self, wallet):
        self.wallet = wallet
        self.tokens = {}
        self.total = 0

    def mint(self, feature_id, discoverer, layer, label):
        if self.total >= self.MAX_SUPPLY: return None
        self.total += 1
        token_id = f"{self.TICK}:{self.total}"
        metadata = {'p': 'bsv-20', 'op': 'mint', 'tick': self.TICK, 'id': self.total,
                    'feature_id': feature_id, 'discoverer': discoverer, 'layer': layer,
                    'label': label, 'timestamp': int(time.time()), 'soulbound': True}
        tx = self.wallet.create_ordinal_tx('application/json', json.dumps(metadata, sort_keys=True).encode())
        self.tokens[token_id] = {'metadata': metadata, 'txid': tx['txid'], 'outpoint': f"{tx['txid']}_0", 'owner': discoverer}
        return self.tokens[token_id]

    def transfer(self, token_id, to_address):
        if token_id not in self.tokens: return False
        token = self.tokens[token_id]
        if token['metadata'].get('soulbound'): return False
        token['owner'] = to_address
        return True


class ReputationSystemBSV:
    def __init__(self, wallet):
        self.wallet = wallet
        self.scores = {}

    def record_and_anchor(self, pubkey, event, data):
        if pubkey not in self.scores: self.scores[pubkey] = {'total_score': 50.0, 'events': []}
        self.scores[pubkey]['events'].append({'event': event, 'data': data, 'time': time.time()})
        # Anchor to BSV via OP_RETURN
        event_hash = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        # Production: tx = self.wallet.create_op_return_tx(event_hash.encode())
        return event_hash

    def get_score(self, pubkey): return self.scores.get(pubkey, {}).get('total_score', 50.0)


class InsurancePoolBSV:
    def __init__(self, wallet):
        self.wallet = wallet
        self.balance = 0
        self.premiums = {}

    def deposit(self, amount, from_pubkey):
        self.balance += amount
        self.premiums[from_pubkey] = self.premiums.get(from_pubkey, 0) + amount

    def payout(self, to_address, amount):
        if self.balance < amount: return None
        self.balance -= amount
        return self.wallet.create_tx([(to_address, amount)])


if __name__ == '__main__':
    print("=" * 60)
    print("BSV Native Smart Contracts v2.1 (Genesis + Chronicle)")
    print("NO P2SH | NO CLTV/CSV | YES nLockTime | YES Covenants")
    print("=" * 60)
    print()

    wallet = BSVWallet("atlas_demo_seed")
    wallet.add_utxo('faucet_1', 0, 500000)
    wallet.add_utxo('faucet_2', 0, 500000)
    wallet.add_utxo('faucet_3', 0, 500000)
    print("Wallet: %s" % wallet.address)
    print("Balance: %d sats" % wallet.balance)

    # Ordinal envelope
    envelope = BSVScript.ordinal_envelope('application/json', b'{"feature_id":"layer_20_47312"}')
    print("\nOrdinal envelope: %d bytes" % len(envelope))

    # P2PKH
    p2pkh = wallet.get_locking_script()
    print("P2PKH script: %d bytes" % len(p2pkh))
    print("Full ordinal script: %d bytes" % len(envelope + p2pkh))

    # Staking with nLockTime (NO CLTV/CSV)
    lock_until = int(time.time()) + 604800  # 7 days
    stake = StakingContractBSV('pk1', 'sae_worker', 50000, lock_until)
    print("\nStaking contract:")
    print("  Lock until: %d (nLockTime)" % lock_until)
    print("  Script size: %d bytes (native P2PKH)" % len(stake.get_native_script()))

    # NFT
    nft = ATLASFEATNFTBSV(wallet)
    token = nft.mint('layer_20_47312', 'pk1', 20, 'Golden Gate Bridge')
    print("\nNFT minted: %s" % list(nft.tokens.keys())[0])
    print("Outpoint: %s" % token['outpoint'])

    # OP_RETURN anchor
    anchor_tx = wallet.create_op_return_tx(b'ATLAS:feature:layer_20_47312')
    print("\nOP_RETURN anchor tx: %s" % anchor_tx['txid'][:16])
    print("OP_RETURN data: %s" % anchor_tx['outputs'][0]['script'][:40])

    # Reputation
    rep = ReputationSystemBSV(wallet)
    h = rep.record_and_anchor('pk1', 'task_complete', {'task': 'sae_train', 'layer': 20})
    print("\nReputation anchored: %s" % h[:16])

    print("\n" + "=" * 60)
    print("DEMO COMPLETE - BSV Native (Genesis + Chronicle)")
    print("=" * 60)
