# Blueprint: Distributed SAE-CT Protocol over Shard-Hypercore-BSV
## A Decentralized Framework for Mechanistic Interpretability of Large Language Models

**Version:** 1.0-alpha  
**Date:** 2026-06-24  
**Author:** Tomás Díaz <tomas@bsv.direct>  
**Status:** Research Specification — Not Implemented  
**Target Stack:** Shard (CRDT orchestration) + Hypercore (P2P data replication) + BSV (consensus + incentives)

---

## Resumen Ejecutivo

Este blueprint define un protocolo P2P distribuido para ejecutar Sparse Autoencoder + Causal Tracing (SAE-CT) de forma colaborativa y descentralizada. El sistema utiliza **Shard** para la distribución de tareas de computación y fusión de resultados (CRDTs), **Hypercore** para la replicación de datos de activaciones y descubrimientos de features, y **BSV** para el consenso económico, timestamping inmutable y tokenomics de incentivos. El objetivo es construir el **Atlas Protocol** como una infraestructura pública distribuida para mapear mecanísticamente modelos de lenguaje de cualquier tamaño, sin depender de laboratorios centralizados.

---

## 1. Visión de Arquitectura

### 1.1 Stack de Tres Capas

```
+------------------------------------------------------------------+
|                    CAPA DE APLICACIÓN                            |
|  Atlas Explorer UI  |  SAE-Lens Client  |  Circuit Visualizer   |
+------------------------------------------------------------------+
|                    CAPA DE ORQUESTACIÓN (Shard)                  |
|  CRDT Task Queue  |  Behavior Sharding  |  Circuit Merger        |
+------------------------------------------------------------------+
|                    CAPA DE DATOS (Hypercore)                     |
|  Activation Feeds  |  Feature Registry  |  Prompt Corpus        |
+------------------------------------------------------------------+
|                    CAPA DE CONSENSO (BSV)                        |
|  Feature Validation TX  |  Discovery NFT  |  Stake/Slash         |
+------------------------------------------------------------------+
|                    CAPA DE RED (Hyperswarm)                      |
|  DHT Discovery  |  NAT Traversal  |  Encrypted Channels        |
+------------------------------------------------------------------+
```

### 1.2 Roles de Nodos

| Rol | Función | Requisitos | Recompensa |
|-----|---------|------------|------------|
| **SAE Worker** | Entrena SAEs para capas/expertos asignados | GPU >= RTX 3090, 50 GB RAM | Sats por capa entrenada |
| **Tracer Worker** | Ejecuta causal tracing sobre comportamientos | GPU >= RTX 3090, modelo en disco | Sats por comportamiento validado |
| **Labeler Node** | Etiqueta features automática o manualmente | CPU, conexión estable | Sats por etiqueta aceptada |
| **Validator Node** | Reproduce resultados de otros nodos | GPU >= RTX 3090 | Sats por validación + comisiones de slashing |
| **Archivist Node** | Almacena réplicas de feeds Hypercore | Disco >= 2 TB, buen ancho de banda | Sats por GB almacenado |
| **Coordinator Node** | Ejecuta smart contract BSV (opcional, puede ser light) | Wallet BSV | Tarifas de coordinación |

---

## 2. Capa de Datos: Hypercore

### 2.1 Tipos de Feeds

Hypercore es un log append-only P2P con verificación criptográfica por bloque. Se utilizan 5 tipos de feeds:

| Feed Type | Key Derivation | Contenido |
|-----------|---------------|-----------|
| activation-v1 | hash(model_id + layer_id) | Activaciones crudas (float16 comprimido) |
| prompt-corpus-v1 | hash("global-prompts-" + domain) | Prompts de calibración por dominio |
| feature-dict-v1 | hash(model_id + "features") | Diccionarios de features (SAE decoders) |
| circuit-graph-v1 | hash(model_id + "circuits") | Circuitos validados (grafo CRDT) |
| validation-log-v1 | hash(model_id + "validations") | Logs de validación con firmas |

### 2.2 Formato de Bloque de Activación

Cada bloque en activation-v1 contiene:

```json
{
  "header": {
    "block_version": 1,
    "layer_id": 20,
    "expert_id": null,
    "prompt_hash": "sha256:abc123...",
    "token_position": 15,
    "timestamp": 1750776000
  },
  "payload": {
    "activation": "base64:compressed_fp16_tensor...",
    "compression": "zstd",
    "shape": [4096],
    "dtype": "float16"
  },
  "proof": {
    "model_signature": "sha256:model_checkpoint_hash",
    "worker_pubkey": "bsv_pubkey_hex",
    "signature": "ecdsa_signature_hex"
  }
}
```

**Tamaño estimado:** ~8 KB por token (4096 dims x 2 bytes + overhead). Un corpus de 1M tokens = ~8 GB por capa.

### 2.3 Formato de Bloque de Feature

```json
{
  "header": {
    "block_version": 1,
    "feature_id": "layer_20_feature_47312",
    "layer_id": 20,
    "feature_index": 47312,
    "discoverer_pubkey": "bsv_pubkey_hex",
    "discovery_timestamp": 1750776000
  },
  "payload": {
    "decoder_direction": "base64:float16_vector_4096",
    "encoder_direction": "base64:float16_vector_4096",
    "bias": 0.0234,
    "top_activations": [
      {"context": "The Golden Gate Bridge spans...", "activation": 12.45},
      {"context": "San Francisco's iconic bridge...", "activation": 11.89}
    ],
    "auto_label": "Golden Gate Bridge",
    "auto_label_confidence": 0.94
  },
  "proof": {
    "sae_checkpoint_hash": "sha256:...",
    "signature": "ecdsa_signature_hex"
  }
}
```

### 2.4 Replicación y Descubrimiento

- Los feeds se anuncian en **Hyperswarm DHT** bajo el topic `sae-ct-atlas-{model_id}`.
- Los nodos se conectan a peers que tengan los feeds que necesitan (ej. un Tracer Worker busca activation-v1 para las capas que va a trazar).
- **Hypercore** garantiza integridad (hash chain) pero no disponibilidad. Los Archivist Nodes actúan como seeders persistentes.
- Incentivo de replicación: Archivist Nodes reciben micropagos BSV por cada bloque servido a un peer que lo solicita (pay-per-chunk).

---

## 3. Capa de Orquestación: Shard

### 3.1 Shard como Motor de Tareas CRDT

Shard (del repo de Leyten) proporciona estructuras de datos CRDT sobre Hypercore. Adaptamos Shard para la cola de tareas SAE-CT:

```json
{
  "task_id": "sha256:...",
  "task_type": "sae_train | causal_trace | label",
  "model_id": "qwen-agentworld-35b-a3b",
  "target": {"layer_id": 20, "behavior_id": null},
  "status": "pending | assigned | completed | validated",
  "assignee": "bsv_pubkey_or_null",
  "result_hash": null,
  "validations": [],
  "reward_sats": 100000,
  "deadline": 1750862400
}
```

### 3.2 Estados Mergeables

| Estado | Significado | Reglas de Merge |
|--------|-------------|-----------------|
| pending | Sin asignar | Cualquier nodo puede asignarse (first-claim) |
| assigned | En progreso | Solo el assignee puede cambiar a completed |
| completed | Resultado enviado | Cualquier validator puede añadir validation |
| validated | >=3 validaciones positivas | Estado final; reward liberado |
| rejected | >=2 validaciones negativas | Slashing del assignee; task vuelve a pending |

**Resolución de conflictos:** Si dos nodos reclaman la misma tarea simultáneamente, gana el que tenga mayor stake bloqueado en BSV (proof-of-stake temporal).

### 3.3 Sharding de Comportamientos

Para causal tracing, los 10,000+ comportamientos se particionan en shards determinísticos:

```python
def assign_behavior_shard(behavior_id: str, num_workers: int) -> int:
    return int(hashlib.sha256(behavior_id.encode()).hexdigest(), 16) % num_workers
```

Esto permite que los workers se auto-asignen sin coordinador central. El shard se replica en todos los nodos vía CRDT.

### 3.4 Circuit Merger

Los circuitos parciales descubiertos por diferentes workers se fusionan:

```
Worker A descubre:  f_10_123 -> f_15_456
Worker B descubre:  f_15_456 -> f_20_789
Worker C descubre:  f_10_123 -> f_20_789 (directo)

CRDT Merge produce grafo:  f_10_123 -> f_15_456 -> f_20_789
                              |------------------> f_20_789 (redundancia detectada)
```

La redundancia se marca para revisión, pero no invalida el circuito. La métrica de confianza del circuito es:

```
confidence(circuit) = (num_workers_that_discovered_it / total_workers) * avg_validation_score
```

---

## 4. Capa de Consenso: BSV

### 4.1 Tipos de Transacciones

Todas las transacciones usan **1Sat Ordinals** (inscripciones en UTXOs spendables) para garantizar permanencia e indexabilidad.

#### 4.1.1 TX_TYPE: FEATURE_DISCOVERY

```
OP_FALSE
OP_IF
  OP_PUSH "ord"
  OP_PUSH "application/json"
  OP_PUSH "{type:feature_discovery,model_id:qwen-agentworld-35b-a3b,feature_id:layer_20_47312,discoverer:<pubkey>,sae_hash:<sha256>,timestamp:1750776000}"
OP_ENDIF
```

**Output:** 1 satoshi + inscripción. El poseedor del UTXO es el "dueño" del descubrimiento.

#### 4.1.2 TX_TYPE: FEATURE_VALIDATION

```
OP_FALSE
OP_IF
  OP_PUSH "ord"
  OP_PUSH "application/json"
  OP_PUSH "{type:feature_validation,feature_id:layer_20_47312,validator:<pubkey>,vote:approve|reject,degradation_score:0.23,validation_hash:<sha256_of_traces>}"
OP_ENDIF
```

**Mecánica de consenso:**
- Una feature necesita >=3 approve y 0 reject para ser "validada".
- Si recibe >=2 reject, el descubridor es sujeto a slashing.
- Los validadores deben stakear 10,000 sats por validación. Si su validación no es reproducida por el siguiente validator, pierden el stake.

#### 4.1.3 TX_TYPE: CIRCUIT_PUBLICATION

```
OP_FALSE
OP_IF
  OP_PUSH "ord"
  OP_PUSH "application/json"
  OP_PUSH "{type:circuit,circuit_id:<sha256>,model_id:qwen-agentworld-35b-a3b,features:[f_10_123,f_15_456,f_20_789],edges:[[0,1],[1,2]],confidence:0.87,discoverers:[<pubkey_A>,<pubkey_B>]}"
OP_ENDIF
```

#### 4.1.4 TX_TYPE: REWARD_DISTRIBUTION

Smart contract simplificado (P2SH con script de condiciones):

```
IF
  // Condición de liberación: >=3 validaciones + timeout de 7 días
  CHECKSEQUENCEVERIFY 604800
  <coordinator_pubkey> CHECKSIG
ELSE
  // Condición de slashing: >=2 rechazos
  <slashing_pubkey> CHECKSIG
ENDIF
```

### 4.2 Staking y Slashing

| Rol | Stake Requerido | Condición de Slash | Monto de Slash |
|-----|----------------|-------------------|----------------|
| SAE Worker | 50,000 sats | SAE reconstruction MSE > 10% | 100% del stake |
| Tracer Worker | 50,000 sats | Resultado no reproducible por 2 validators | 50% del stake |
| Validator | 10,000 sats | Voto en minoría (outlier) | 100% del stake |
| Labeler | 5,000 sats | Etiqueta rechazada por consenso | 20% del stake |

**Fondo de seguro:** 1% de cada recompensa va a un pool común que cubre slashing injustificado (falso positivo).

### 4.3 Timestamping y Orden Parcial

BSV proporciona un orden parcial global (bloques). Para el Atlas, no necesitamos orden total inmediato, solo:

- **Descubrimiento antes que validación:** Un feature_validation TX que referencia un feature_discovery en un bloque futuro es inválido.
- **Causalidad de circuitos:** Un circuit_publication solo puede referenciar features ya validadas.

Esto se implementa con un **validator local** que rechaza TXs con dependencias no satisfechas.

---

## 5. Protocolo P2P: SAE-CT Wire Protocol

### 5.1 Handshake de Peer

```
Peer A (initiator)                          Peer B (responder)
|                                           |
|--- SAE-CT-HANDSHAKE --------------------->|
|   {                                       |
|     "version": 1,                         |
|     "node_id": "<pubkey_hash>",          |
|     "roles": ["sae_worker", "validator"],|
|     "capabilities": ["gpu_cuda", "fp16"],|
|     "model_ids": ["qwen-agentworld-35b-a3b"],|
|     "feed_heads": {                       |
|       "activation-v1:layer20": 15432,    |
|       "feature-dict-v1": 8901            |
|     }                                     |
|   }                                       |
|                                           |
|<--- SAE-CT-HANDSHAKE-ACK ----------------|
|   {                                       |
|     "status": "accepted",                |
|     "node_id": "<pubkey_hash_B>",        |
|     "roles": ["archivist", "tracer"],    |
|     "shared_feeds": ["activation-v1:layer20"],|
|     "challenge": "<random_nonce>"       |
|   }                                       |
|                                           |
|--- SAE-CT-AUTH ------------------------->|
|   {                                       |
|     "signature": "<sign(challenge)>"       |
|   }                                       |
|                                           |
|<--- SAE-CT-AUTH-ACK ---------------------|
|   {"status": "authenticated"}             |
|                                           |
```

### 5.2 Mensajes de Control

| Tipo | Dirección | Payload | Propósito |
|------|-----------|---------|-----------|
| TASK_REQUEST | C->S | {task_types: ["sae_train"], layers: [20]} | Solicitar tareas disponibles |
| TASK_ASSIGN | S->C | {task_id, reward, deadline, data_feed} | Asignar tarea |
| TASK_RESULT | C->S | {task_id, result_hash, proof} | Entregar resultado |
| VALIDATION_REQUEST | C->S | {task_id, result_hash} | Solicitar validación |
| VALIDATION_VOTE | C->S | {task_id, vote, evidence_hash} | Emitir voto |
| FEED_SYNC | Bidir | {feed_id, start_seq, end_seq, blocks[]} | Replicar Hypercore |
| GOSSIP_TASK | Gossip | {task_id, status, assignee} | Difusión de estado CRDT |
| GOSSIP_FEATURE | Gossip | {feature_id, layer, top_label} | Difusión de descubrimientos |

### 5.3 Mensajes de Datos (Streaming)

Los activations y features grandes se transmiten fuera de banda vía **Hypercore streams**, no por el protocolo de control. El protocolo de control solo transporta hashes y metadatos.

```
Control Channel (WebSocket/Noise Protocol over TCP)
  └── Mensajes pequeños: JSON, < 10 KB

Data Channel (Hypercore replication over Hyperswarm)
  └── Bloques grandes: activations, SAE checkpoints, circuit graphs
```

### 5.4 Cifrado y Privacidad

- **Transporte:** Noise Protocol (XX handshake) para cada conexión P2P.
- **Feeds sensibles:** Los activation feeds pueden ser cifrados con la clave pública del modelo owner, solo workers autorizados pueden descifrarlos.
- **Anonimato opcional:** Los nodos pueden usar BSV addresses desechables (HD wallet) para cada tarea, dificultando la correlación de identidad.

---

## 6. Tokenomics e Incentivos

### 6.1 Unidad de Cuenta: SAT (Bitcoin SV)

Todas las transacciones internas usan satoshis. No hay token nativo propio — se usa BSV directamente para minimizar fricción y aprovechar la infraestructura existente.

### 6.2 Fuentes de Fondos

| Fuente | Descripción | Monto estimado/mes |
|--------|-------------|-------------------|
| Subvenciones de investigación | Grants de organizaciones de AI safety | 5-10 BSV |
| Model owners | Empresas que quieren auditar sus modelos | 10-50 BSV |
| Donaciones comunitarias | Crowdfunding para mapear modelos open-source | 1-5 BSV |
| Tarifas de consulta | Acceso prioritario al Atlas (API queries) | 2-10 BSV |
| Protocol fees | 0.5% de cada recompensa para mantenimiento | Interno |

### 6.3 Distribución de Recompensas

Para una tarea con recompensa base de **100,000 sats**:

| Destinatario | Porcentaje | Monto | Condición |
|--------------|-----------|-------|-----------|
| Worker (ejecutor) | 60% | 60,000 sats | Entrega resultado + 1 validación positiva |
| Validadores (3) | 10% c/u | 10,000 sats | Cada uno reproduce y aprueba |
| Archivist (seeder) | 5% | 5,000 sats | Servir datos durante el proceso |
| Protocol Treasury | 5% | 5,000 sats | Mantenimiento, desarrollo |
| Insurance Pool | 5% | 5,000 sats | Cubrir slashing injustificado |
| Descubrimiento NFT (1Sat) | 5% | 5,000 sats | Mint del ordinal de feature |

### 6.4 NFT de Descubrimiento (1Sat Ordinals)

Cada feature validada se mintea como un ordinal único:

```json
{
  "p": "bsv-20",
  "op": "deploy",
  "tick": "ATLASFEAT",
  "max": "1000000",
  "lim": "1"
}
```

Cada feature es un token único (lim=1) con metadatos:
- feature_id: Identificador global
- discoverer: Pubkey del descubridor
- validation_count: Número de validaciones
- circuit_ids: Circuitos en los que participa
- discovery_date: Timestamp BSV

**Valor:** Los NFTs no son transferibles por defecto (soulbound), pero pueden acumular "reputación" que se muestra en el Atlas Explorer. Un investigador con 100 features descubiertas tiene credibilidad demostrable en la red.

### 6.5 Slashing y Reputación

La reputación de un nodo es un score entre 0 y 100:

```
reputation = (successful_tasks / total_tasks) * 100 - (slashes * 20)
```

| Reputación | Privilegios |
|------------|-------------|
| 90-100 | Acceso a tareas de alta recompensa; voto de validación ponderado 2x |
| 70-89 | Acceso normal |
| 50-69 | Solo tareas de baja recompensa; requiere stake doble |
| 30-49 | En periodo de prueba; tareas limitadas |
| <30 | Baneado de la red; stake confiscado |

---

## 7. Seguridad y Mitigación de Ataques

### 7.1 Ataque Sybil

**Problema:** Un adversario crea miles de nodos para manipular votaciones.

**Mitigación:**
- Stake mínimo por nodo (50,000 sats para workers, 10,000 para validators).
- Reputación histórica: nodos nuevos tienen peso de voto reducido.
- Proof-of-work social: las validaciones requieren reproducir computación costosa (GPU), no solo votar.

### 7.2 Ataque de Data Poisoning

**Problema:** Un nodo envía activaciones falsificadas que inducen features incorrectas.

**Mitigación:**
- Verificación de activaciones: Los validators pueden solicitar el prompt original y re-ejecutar el forward pass para verificar que la activación es correcta.
- Hash de checkpoint: Las activaciones incluyen el hash del checkpoint del modelo usado; inconsistencias detectables.
- Consenso de features: Una feature solo es válida si múltiples nodos la reproducen desde diferentes prompts.

### 7.3 Ataque de Eclipse

**Problema:** Un adversario aisla un nodo controlando todos sus peers.

**Mitigación:**
- Bootstrap vía DHT público + lista de seeds hardcodeados.
- Conexiones mínimas requeridas: un nodo debe tener >=8 peers de diferentes /16 IP ranges.
- Verificación de feed integrity: los hashes de bloque Hypercore se publican en BSV, haciendo imposible la alteración silenciosa.

### 7.4 Ataque de Front-Running

**Problema:** Un nodo observa un descubrimiento en mempool y lo reclama como propio.

**Mitigación:**
- Commit-reveal: El descubridor publica primero un hash del descubrimiento (commit). Después de 6 confirmaciones, revela el contenido (reveal). El primero en commitear tiene prioridad.
- Timestamping BSV: el bloque de commit es evidencia inmutable de prioridad.

### 7.5 Ataque de Denegación de Servicio

**Problema:** Un nodo acepta tareas pero nunca las completa, bloqueando la cola.

**Mitigación:**
- Timeout automático: si un nodo no entrega en 24h, la tarea se reasigna y el nodo pierde 10% de su stake.
- Escrow de recompensa: los fondos se bloquean en el smart contract; solo se liberan con entrega + validación.

---

## 8. Roadmap de Implementación

### Fase 0: Fundación (Mes 1-2)
- [ ] Implementar Hypercore feeds para activations y features.
- [ ] Desarrollar SAE-Lens fork con exportación a formato Atlas.
- [ ] Prototipo de smart contract BSV para staking básico.
- [ ] Testnet privada con 5-10 nodos.

### Fase 1: Protocolo P2P (Mes 3-4)
- [ ] Implementar wire protocol SAE-CT sobre Noise + Hyperswarm.
- [ ] CRDT task queue con Shard.
- [ ] Integración de causal tracing distribuido (MapReduce).
- [ ] Sistema de validación cruzada con 3 nodos mínimo.

### Fase 2: Incentivos (Mes 5-6)
- [ ] Desplegar smart contracts BSV en testnet.
- [ ] Integrar wallet BSV en cada nodo (SPV light client).
- [ ] Implementar sistema de reputación y slashing.
- [ ] Mint de primeros NFTs de feature en 1Sat Ordinals.

### Fase 3: Atlas Alpha (Mes 7-9)
- [ ] Mapear completamente un modelo pequeño (Pythia-2.8B o Qwen-1.8B).
- [ ] Atlas Explorer UI: búsqueda de features, visualización de circuitos.
- [ ] API pública para consultar el Atlas (con rate limiting y pagos).
- [ ] 50+ nodos activos en la red.

### Fase 4: Escala (Mes 10-12)
- [ ] Atacar modelo grande: Llama-3-70B o Qwen-AgentWorld-35B-A3B.
- [ ] MoE-aware SAEs (expert-specific).
- [ ] Cross-layer feature chaining automatizado.
- [ ] 500+ nodos, cobertura de >50% de features.

### Fase 5: Autonomía (Año 2)
- [ ] Descentralización total: sin coordinadores humanos.
- [ ] Autodiscovery de nuevos modelos (nodos detectan modelos populares y auto-organizan tareas).
- [ ] Integración con vLLM / llama.cpp para inference distribuida.
- [ ] Atlas como infraestructura pública crítica para AI safety.

---

## 9. Referencias

1. Bricken, T., et al. (2023). "Monosemanticity: Decomposing Language Models With Dictionary Learning." *Anthropic*.
2. Meng, K., et al. (2022). "Locating and Editing Factual Associations in GPT." *NeurIPS*.
3. Nanda, N., & Lieberum, T. (2022). "TransformerLens." *GitHub*.
4. OpenAI. (2024). "Scaling Sparse Autoencoders to GPT-4." *OpenAI Research*.
5. Templeton, A., et al. (2024). "Scaling Monosemanticity." *Anthropic*.
6. Zou, A., et al. (2023). "Representation Engineering." *arXiv*.
7. Leyten, et al. (2024). "Shard: Distributed CRDTs over Hypercore." *GitHub*.
8. Mafintosh. (2024). "Hypercore Protocol v10." *Hypercore Protocol*.
9. BSV Blockchain. (2024). "1Sat Ordinals Protocol." *1satordinals.com*.
10. BSV Association. (2024). "SPV Wallet Specification." *BSV Technical Standards*.

---

## Appendix A: Formato de Dirección de Nodo

```
saect://<pubkey_hash>@<host>:<port>?model=<model_id>&role=<role>

Ejemplo:
saect://a3f2b1c4d5e6@192.168.1.100:4242?model=qwen-agentworld-35b-a3b&role=sae_worker
```

## Appendix B: Costes Estimados de Operación

| Componente | Coste mensual por nodo | Nodos requeridos | Coste total/mes |
|------------|----------------------|-----------------|----------------|
| GPU cloud (RTX A4000) | $300 | 20 | $6,000 |
| Almacenamiento (2 TB) | $50 | 10 | $500 |
| Ancho de banda | $100 | 20 | $2,000 |
| BSV transacciones | ~$20 (fees) | 1 (pool) | $20 |
| **Total** | | | **~$8,500/mes** |

*Nota: En red P2P con hardware propio, el coste es principalmente electricidad (~$0.10/kWh -> ~$50/mes por GPU).*

## Appendix C: Glosario de Términos del Protocolo

| Término | Definición |
|---------|-----------|
| Atlas | Mapa completo de features y circuitos de un modelo |
| Behavior | Prompt + output esperado usado para causal tracing |
| Circuit | Grafo de features causalmente conectadas |
| Commit-reveal | Esquema criptográfico de two-phase para prioridad |
| CRDT | Conflict-free Replicated Data Type; estructura mergeable |
| Feature | Dirección en activation space descubierta por SAE |
| SAE | Sparse Autoencoder |
| Shard | Sistema de distribución de tareas CRDT |
| Slashing | Penalización económica por comportamiento malicioso |
| Stake | Depósito de sats bloqueado como garantía |
| Tracer | Nodo que ejecuta causal tracing |
| Worker | Nodo que entrena SAEs o ejecuta tareas computacionales |

---

*Este blueprint es una especificación técnica abierta. Se invita a la comunidad a contribuir, implementar y auditar. El protocolo SAE-CT no tiene propietario central: es una infraestructura pública para la interpretabilidad mecanística distribuida.*

**License:** CC0 1.0 Universal (Dominio Público)  
**Contact:** tomas@bsv.direct  
**Repositorio:** (por definir)
