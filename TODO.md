# TODO: Consolidated Project Roadmap
## Open Source AI, Distributed Systems & BSV Stack

**Maintainer:** Tomás Díaz <tomas@bsv.direct>  
**Last Updated:** 2026-06-24  
**Status:** Active Research & Development

---

## Phase 0: Foundation (Immediate - 2 months)

### 0.1 OABQ-1bit Implementation
- [ ] Implement salience calibration (`SalienceCalibrator`) in PyTorch
- [ ] Build OABQ-GGUF encoder (PyTorch → binary file format)
- [ ] Build OABQ-GGUF decoder loader
- [ ] Develop naive CUDA kernel `oabq_binary_gemv`
- [ ] Optimize `oabq_binary_gemv` with shared memory + vectorized loads
- [ ] Develop `oabq_pq_lookup` kernel for Product Quantization embeddings
- [ ] Integrate kernels into llama.cpp fork
- [ ] Validate perplexity on WikiText-2, C4, LongBench
- [ ] Validate task benchmarks (GSM8K, HumanEval, Needle-in-Haystack)
- [ ] Performance profiling and kernel optimization
- [ ] Release OABQ-1bit as open-source tool + paper

### 0.2 Distributed SAE-CT Protocol (Core Infrastructure)
- [ ] Fork SAE-Lens with Atlas export format
- [ ] Implement Hypercore feeds: `activation-v1`, `feature-dict-v1`, `prompt-corpus-v1`
- [ ] Prototype Shard CRDT task queue for SAE training jobs
- [ ] Implement deterministic behavior sharding algorithm
- [ ] Build SAE-CT wire protocol (Noise + Hyperswarm)
- [ ] Develop peer handshake + authentication (3-round)
- [ ] Implement gossip protocol for task/feature dissemination
- [ ] Build SPV BSV light client integration per node
- [ ] Prototype smart contract P2SH for staking/escrow
- [ ] Testnet deployment with 5-10 local nodes

### 0.3 BSV Integration Layer
- [ ] Integrate 1Sat Ordinals protocol for feature discovery NFTs
- [ ] Implement `FEATURE_DISCOVERY` transaction builder
- [ ] Implement `FEATURE_VALIDATION` transaction builder
- [ ] Implement `CIRCUIT_PUBLICATION` transaction builder
- [ ] Implement `REWARD_DISTRIBUTION` smart contract (P2SH + CSV)
- [ ] Build commit-reveal scheme for front-running protection
- [ ] Integrate BSV wallet (HD) with node identity
- [ ] Implement reputation score tracking on-chain
- [ ] Build slashing mechanism with insurance pool

---

## Phase 1: P2P Protocol (Months 3-4)

### 1.1 Distributed SAE Training
- [ ] Layer sharding: auto-assign SAE training jobs across workers
- [ ] MoE-aware SAEs: expert-specific autoencoders (256 experts)
- [ ] RouterSAE: discover routing features in MoE models
- [ ] Cross-validation of SAE reconstruction quality across nodes
- [ ] Feature auto-labeling pipeline (LLM-based annotation)
- [ ] Human verification queue for feature labels
- [ ] Dead feature detection and pruning

### 1.2 Distributed Causal Tracing
- [ ] MapReduce framework for behavior tracing
- [ ] Implement activation patching at feature granularity (not just layer)
- [ ] Path patching between SAE features across layers
- [ ] Cross-layer feature chaining (discover multi-hop circuits)
- [ ] Circuit merger with CRDT conflict resolution
- [ ] Confidence scoring for merged circuits
- [ ] Automated side-effect detection for steering vectors

### 1.3 Data Layer Hardening
- [ ] Activation feed encryption (model owner pubkey)
- [ ] Prompt corpus curation by domain (code, math, dialogue, agents)
- [ ] Archivist node incentive mechanism (pay-per-chunk)
- [ ] Feed integrity verification via BSV anchoring
- [ ] DHT bootstrap with hardcoded seeds + fallback
- [ ] NAT traversal for residential nodes
- [ ] Sybil resistance via stake + reputation

---

## Phase 2: Incentives & Economics (Months 5-6)

### 2.1 Tokenomics Deployment
- [ ] Deploy smart contracts on BSV testnet
- [ ] Implement staking UI/CLI for all node roles
- [ ] Build reward distribution engine (60/30/10 split)
- [ ] Mint ATLASFEAT soulbound NFTs (1Sat Ordinals)
- [ ] Build reputation dashboard (score 0-100)
- [ ] Implement slashing appeals process
- [ ] Insurance pool funding and claims
- [ ] Protocol treasury governance (voting mechanism)

### 2.2 Funding Sources
- [ ] Apply for AI safety research grants (Open Phil, Anthropic, etc.)
- [ ] Build "Audit Your Model" service for AI companies
- [ ] Launch community crowdfunding for open-source model mapping
- [ ] Implement Atlas API with rate limiting + micropayments
- [ ] Partner with model providers (Qwen, Meta, Mistral) for sponsored audits

### 2.3 Legal & Compliance
- [ ] Draft terms of service for distributed workers
- [ ] Privacy policy for activation data handling
- [ ] Model owner consent framework (opt-in auditing)
- [ ] GDPR compliance for EU nodes (data minimization)
- [ ] Open-source license selection (CC0 / MIT / AGPL)

---

## Phase 3: Atlas Alpha (Months 7-9)

### 3.1 First Full Model Map
- [ ] Target: Pythia-2.8B or Qwen-1.8B (small, reproducible)
- [ ] Train SAEs on all layers (40+ layers)
- [ ] Label top-10,000 features per layer
- [ ] Causally validate 1,000+ features
- [ ] Discover and validate 100+ circuits
- [ ] Build Atlas Explorer UI (search, visualize, query)
- [ ] Public API for circuit lookup (REST + GraphQL)
- [ ] Onboard 50+ active nodes to the network
- [ ] First community-discovered circuit published on BSV

### 3.2 Atlas Explorer Features
- [ ] Feature search by label, layer, activation pattern
- [ ] Circuit graph visualization (interactive D3.js)
- [ ] Model comparison tool (circuit differences between versions)
- [ ] Steering playground (apply vectors, see output changes)
- [ ] Needle-in-haystack testing interface
- [ ] Benchmark leaderboard (who discovered the most circuits?)
- [ ] NFT gallery of discovered features

### 3.3 Documentation & Community
- [ ] Complete API documentation (OpenAPI spec)
- [ ] Write "Running a Node" guide (hardware, software, economics)
- [ ] Build Discord/Forum community for researchers
- [ ] Host first Atlas community call
- [ ] Publish interim research paper on distributed SAE-CT
- [ ] Create video tutorials for SAE training + causal tracing

---

## Phase 4: Scale (Months 10-12)

### 4.1 Large Model Attack
- [ ] Target: Llama-3-70B or Qwen-AgentWorld-35B-A3B
- [ ] MoE-aware SAEs for 256 experts (Qwen)
- [ ] Cross-layer feature chaining automation
- [ ] Distributed causal tracing on 10,000+ behaviors
- [ ] Achieve >50% feature coverage
- [ ] Validate circuits on long-context benchmarks (1M tokens)
- [ ] Stress-test DeltaNet state accumulation under quantization
- [ ] 500+ active nodes in the network

### 4.2 Advanced Features
- [ ] Dynamic subspace routing (context-conditioned SAEs)
- [ ] Automated steering vector synthesis with RL
- [ ] Multi-modal extension (vision encoder SAEs)
- [ ] Speculative decoding integration with binary draft models
- [ ] Real-time circuit monitoring during inference
- [ ] Adversarial circuit detection (hidden backdoors)

### 4.3 Integration
- [ ] llama.cpp plugin for OABQ-1bit inference
- [ ] vLLM integration for distributed inference
- [ ] HuggingFace Transformers compatibility layer
- [ ] ONNX export for OABQ-quantized models
- [ ] Mobile inference (Android/iOS) with PQ embeddings

---

## Phase 5: Autonomy (Year 2)

### 5.1 Full Decentralization
- [ ] Remove all centralized coordinators (fully smart contract governed)
- [ ] Auto-discovery of new models (scrape HuggingFace, auto-propose tasks)
- [ ] Self-organizing task allocation (no human intervention)
- [ ] Decentralized model updating (when new versions release)
- [ ] Community-driven feature ontology (voting on labels)

### 5.2 Hardware & Efficiency
- [ ] FPGA kernel for OABQ-1bit inference (custom silicon)
- [ ] ASIC design for binary GEMV operations
- [ ] Edge node optimization (Raspberry Pi 5 as Archivist)
- [ ] Solar-powered node deployment guide
- [ ] Carbon footprint tracking per computation

### 5.3 Ecosystem
- [ ] Atlas as public infrastructure for AI safety orgs
- [ ] Integration with AI alignment benchmarks (TruthfulQA, etc.)
- [ ] Regulatory compliance toolkit (EU AI Act, etc.)
- [ ] Academic partnerships (publish 3+ papers)
- [ ] Industry partnerships (auditing service for enterprise)

---

## Side Projects & Research Tracks

### A. OABQ-1bit Extensions
- [ ] Ternary extension (1.58-bit with sparsity)
- [ ] Error-compensated scaling refinement
- [ ] Larger group sizes (g512) for memory-constrained devices
- [ ] Non-linear subspace detection (beyond linear SAEs)
- [ ] Quantization-aware SAE training (QAT-SAE)

### B. BSV Tooling
- [ ] Build SPV wallet library in Zig (lightweight)
- [ ] Implement 1Sat Ordinals indexer for feature NFTs
- [ ] Build BSV micropayment channel for streaming payments
- [ ] Develop BSV smart contract IDE for researchers
- [ ] Create BSV testnet faucet for developers

### C. EasyOS / Beellama Integration
- [ ] Package SAE-CT node as EasyOS container
- [ ] Build SquashFS overlay for model weights + SAE checkpoints
- [ ] Integrate with beellama.cpp for local inference
- [ ] Create initramfs that auto-joins the Atlas network
- [ ] Develop LLM-fit integration for prompt corpus generation

### D. Real Estate AI (idealcostablanca)
- [ ] Scrape agent listings from Albir-Altea direct sources
- [ ] Build property knowledge graph (BSV-indexed)
- [ ] Train small model (7B) for real estate Q&A
- [ ] Deploy OABQ-1bit for edge inference on property data
- [ ] Integrate with apartamentosguadalest.com / balconguadalest.es

### E. OpenClaw / Lobster Agent
- [ ] Build Lobster skill for distributed SAE-CT research
- [ ] Automate daily literature review (ArXiv + BSV research)
- [ ] Create agent that proposes new tasks to the Atlas network
- [ ] Develop rich messaging for Telegram bot (status updates)
- [ ] Build cronjob for autonomous node health monitoring

---

## Immediate Next Actions (This Week)

- [ ] Set up GitHub organization for Atlas Protocol
- [ ] Create `atlas-protocol` repo with initial README + architecture diagram
- [ ] Fork SAE-Lens and add Atlas export branch
- [ ] Write 1-page pitch for AI safety grants
- [ ] Contact 3 potential collaborators (CUDA dev, ML engineer, BSV dev)
- [ ] Order additional GPU for testing (or configure cloud instance)
- [ ] Draft BSV smart contract for staking (Bitcoin Script)
- [ ] Set up Hypercore test environment locally
- [ ] Document Shard CRDT integration plan
- [ ] Create Figma mockup for Atlas Explorer UI

---

## Completed Milestones

- [x] Whitepaper: OABQ-1bit quantization method
- [x] Paper: SAE + Causal Tracing breakthrough directions
- [x] Blueprint: Distributed SAE-CT over Shard-Hypercore-BSV
- [x] Architecture analysis of Qwen-AgentWorld-35B-A3B
- [x] VRAM/context calculations for 1M token inference
- [x] Conceptual design of MoE-aware sparse coding
- [x] Tokenomics model for distributed interpretability
- [x] Security threat model + mitigations

---

## Notes & Ideas

- Consider using TurboPFor for activation compression instead of zstd (faster decompression)
- Evaluate RISC-V as alternative to CUDA for binary GEMV (open ISA)
- Explore partnership with Tenstorrent for Wormhole/Blackhole inference
- Think about "interpretability as a service" business model
- Could Atlas Protocol be funded by a BSV DAO (decentralized autonomous organization)?
- What if we use STARKs to prove SAE reconstruction quality without revealing weights?
- Integrate with mnee-cli for BSV wallet management in containers
- Consider Zig for the core protocol (memory safety + performance)

---

*This TODO is a living document. Update it weekly. Prioritize based on available resources and blockers.*

**License:** CC0 1.0 Universal  
**Contact:** tomas@bsv.direct
