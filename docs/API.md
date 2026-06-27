# Atlas Protocol API Reference

## OABQ-1bit Quantization

### `OABQBinaryQuantizer`

```python
from oabq_quantizer import OABQBinaryQuantizer

quantizer = OABQBinaryQuantizer(
    group_size=128,              # Weights per group
    compensation_mode='error_aware'  # 'error_aware' | 'naive'
)

# Quantize a layer
qt = quantizer.quantize_layer(
    name='fc1',
    weight=torch.Tensor,           # FP32/FP16 weight matrix
    salience_mask=torch.BoolTensor  # True = keep in FP8
)

# Dequantize
W_recon = quantizer.dequantize_layer(qt)

# Compression ratio
ratio = quantizer.compute_compression_ratio(qt)
```

### `SalienceCalibrator`

```python
from salience_calibrator import SalienceCalibrator

calibrator = SalienceCalibrator(
    model=nn.Module,
    target_sparsity=0.92,        # Fraction to binarize
    gradient_method='fisher',    # 'fisher' | 'activation' | 'magnitude'
    device='cuda'
)

masks = calibrator.calibrate(
    calibration_data=[{...}],  # List of input batches
    num_samples=2048
)

calibrator.export_masks('salience_masks.pt')
```

### `OABQInferenceEngine`

```python
from inference_engine import OABQInferenceEngine

engine = OABQInferenceEngine(
    model_path='model.oabq.gguf',
    device='auto'  # 'cuda' | 'cpu' | 'auto'
)

output = engine.forward(input_tensor)
tokens = engine.generate(input_ids, max_new_tokens=10)
```

## BSV Consensus

### `BSVConsensusEngine`

```python
from bsv_consensus import BSVConsensusEngine

engine = BSVConsensusEngine()

# Deposit stake
engine.stake_manager.deposit_stake(pubkey, 'sae_worker', 50000)

# Process discovery
engine.process_feature_discovery(pubkey, feature_data, stake)

# Process validation
engine.process_feature_validation(pubkey, validation_data)

# Mine block (simulated)
engine.mine_block()
```

### `StakeManager`

```python
from bsv_consensus import StakeManager

sm = StakeManager()
sm.deposit_stake(pubkey, role, amount)
sm.slash(pubkey, role, reason)
reputation = sm.get_reputation(pubkey)
```

## P2P Protocol

### `AtlasNode`

```python
from node import AtlasNode, NodeConfig

config = NodeConfig(
    node_id='sae_worker_1',
    private_key='sk',
    pubkey='pk',
    roles=['sae_worker'],
    capabilities=['gpu_cuda'],
    model_ids=['qwen-agentworld-35b-a3b'],
    stake_sats=50000,
)

node = AtlasNode(config)
node.start()
node.connect_to_peer('addr:port')

task = node.create_task('sae_train', {'layer_id': 20}, 100000)
node.claim_task(task.task_id)
node.submit_result(task.task_id, 'hash')
node.validate_task(task.task_id, 'approve', 'evidence')
node.publish_feature(feature_data)

stats = node.get_stats()
```

### `WireProtocolHandler`

```python
from wire_protocol import WireProtocolHandler, PeerInfo

def on_message(msg, addr):
    pass

handler = WireProtocolHandler('node_id', 'private_key', on_message)

info = PeerInfo(...)
handshake = handler.create_handshake(info)
responses = handler.process_incoming(data, addr)
```

### `HypercoreFeed`

```python
from hypercore_feeds import HypercoreFeed, AtlasFeedRegistry

feed = HypercoreFeed('activation-v1', 'key123', './feeds')
block = feed.append(b'data', 'signer_key')
blocks = feed.get_range(0, 100)
feed.sync_with(other_feed)

registry = AtlasFeedRegistry('model_id', './feeds')
registry.append_activation(20, b'data', 'signer')
registry.append_feature({'feature_id': '...'}, 'signer')
```

### `CRDTTaskQueue`

```python
from shard_task_queue import CRDTTaskQueue, Task

queue = CRDTTaskQueue('node_a')
queue.add_task(task)
queue.claim_task(task_id, worker_id, stake)
queue.submit_result(task_id, result_hash, worker_id)
queue.add_validation(task_id, validator_id, 'approve', 'evidence', stake)

conflicts = queue.merge(other_queue)
pending = queue.get_pending()
```

## SPV Wallet

### `SPVWallet`

```python
from spv_wallet import SPVWallet

wallet = SPVWallet(seed_phrase='optional_seed')
addr = wallet.get_new_address()
wallet.add_utxo(tx_id, vout, amount, address)

tx = wallet.create_transaction(
    outputs=[('addr', 50000), ('addr2', 30000)],
    fee=500
)

ordinal = wallet.create_ordinal_inscription('{"feature_id":"..."}')
```

### `NodeWalletManager`

```python
from spv_wallet import NodeWalletManager

manager = NodeWalletManager('node_id', 'seed')
role_addr = manager.get_role_address('sae_worker')
stake_tx = manager.stake_for_role('sae_worker', 50000)
manager.receive_reward(10000, 'from_tx')
```
