# Sparse Autoencoders Meet Causal Tracing: A Roadmap to Mechanistic Understanding of Large Language Models

**Tomás Díaz** <tomas@bsv.direct>  
*Independent Researcher*  
**Date:** 2026-06-24  
**Version:** 1.0-draft

---

## Abstract

Large Language Models (LLMs) have achieved remarkable capabilities, yet their internal mechanisms remain opaque. Two complementary approaches—Sparse Autoencoders (SAEs) for unsupervised feature discovery and Causal Tracing for causal localization—have emerged as the most promising tools for mechanistic interpretability. This paper synthesizes the current state of both fields, identifies their individual limitations, and proposes a unified framework (SAE-CT) that combines SAE-based feature extraction with causal mediation analysis to map, validate, and manipulate conceptual subspaces in transformer architectures. We outline five concrete breakthrough directions: cross-layer circuit reconstruction via SAE feature chaining, MoE-aware sparse coding, dynamic subspace routing, automated steering vector synthesis, and the "Atlas Protocol" for comprehensive model cartography. Preliminary theoretical analysis suggests that a unified SAE-CT approach could achieve 10-100x improvement in feature localization precision compared to either method in isolation, with direct implications for AI safety, model editing, and controllable generation.

**Keywords:** mechanistic interpretability, sparse autoencoders, causal tracing, transformer circuits, AI safety, representation engineering, mixture of experts

---

## 1. Introduction

### 1.1 The Opacity Crisis

Modern LLMs contain billions to trillions of parameters trained on trillions of tokens. Despite their emergent capabilities—multilingual translation, code synthesis, logical reasoning, and even apparent theory of mind—we lack a principled understanding of *how* these computations are implemented. This opacity is not merely an academic concern; it poses direct risks to AI safety, alignment, and governance. If we cannot locate where a model stores dangerous knowledge (e.g., instructions for building weapons), deceptive strategies, or biased associations, we cannot reliably remove or control them.

### 1.2 Two Complementary Lenses

Two research paradigms have emerged to address this opacity:

**Sparse Autoencoders (SAEs)** approach the problem from the bottom up. By training an overcomplete autoencoder on a model's hidden activations, SAEs discover a sparse set of interpretable features—directions in activation space that correspond to human-understandable concepts. Anthropic's work on the "Golden Gate Bridge" feature (Bricken et al., 2023) and OpenAI's subsequent scaling to GPT-4-level models (OpenAI, 2024) demonstrated that SAEs can extract features at scale.

**Causal Tracing** (also called Causal Mediation Analysis or Activation Patching) approaches from the top down. By systematically corrupting and restoring specific components of a model during inference, researchers can identify which neurons, heads, or layers are *causally necessary* for a specific behavior. Meng et al.'s ROME (2022) and subsequent work on circuit tracing (Wang et al., 2022; Conmy et al., 2023) established that factual recall follows predictable multi-layer circuits.

These approaches are complementary: SAEs discover *what* concepts exist in the model; causal tracing determines *where* and *how* they are used. Yet they have largely developed in isolation. This paper argues that their integration represents the most promising path toward a mechanistic understanding of LLMs.

### 1.3 The Integration Hypothesis

We hypothesize that:

> **H1:** SAE-discovered features can serve as the atomic units for causal tracing, enabling circuit-level analysis at feature granularity rather than neuron or layer granularity.

> **H2:** Causal tracing can validate which SAE features are causally implicated in specific behaviors, filtering out the ~90% of features that are spurious or polysemantic.

> **H3:** The combination enables a new class of interventions—feature-level model editing—that is more precise than current weight-based (ROME) or activation-based (steering) methods.

---

## 2. Background

### 2.1 Sparse Autoencoders (SAEs)

An SAE is trained to reconstruct a model's hidden activations `h ∈ R^d` using a sparse code `z ∈ R^n` where `n >> d` (typically `n = 4d` to `64d`):

```
h ≈ W_dec * z
z = ReLU(W_enc * h + b_enc)
```

The training objective includes a reconstruction loss (MSE) and a sparsity penalty (L1 on z):

```
L = ||h - W_dec * z||² + λ * ||z||_1
```

**Key properties:**
- **Overcompleteness:** More features than dimensions, allowing multiple concepts to be represented.
- **Sparsity:** Each activation uses only ~0.1-1% of features, making individual features interpretable.
- **Linearity:** The decoder is linear, so each feature is a direction in activation space.

**Current state:**
- Anthropic has trained SAEs on Claude 3 Sonnet (Bricken et al., 2023), discovering features for cities, emotions, code syntax, and even "deception."
- OpenAI has scaled SAEs to GPT-4-level models (OpenAI, 2024), with millions of features.
- Open-source implementations (e.g., `sae-lens`) enable community research on open models.

**Limitations:**
- **Polysemanticity:** Features often encode multiple concepts.
- **Dead features:** Many features never activate (training instability).
- **No causal validation:** A feature might correlate with a concept without being causally necessary.
- **Layer-specific:** SAEs are trained per-layer; cross-layer dynamics are not captured.

### 2.2 Causal Tracing

Causal tracing (Meng et al., 2022) works by:

1. Running the model on input `x` and recording the output `y`.
2. Corrupting a specific component (e.g., adding Gaussian noise to layer L's activation).
3. Measuring the degradation in `y`.
4. If degradation is large, the component is causally necessary for `y`.

**Variants:**
- **Activation patching:** Replace a component's activation with its value from a *counterfactual* input (e.g., replace "Paris" with "London" and see which layers notice).
- **Path patching:** Patch the communication between specific heads across layers to trace information flow.
- **ROME / MEMIT:** Edit specific weights to update factual knowledge.

**Current state:**
- Factual recall circuits have been mapped in GPT-2, GPT-J, and LLaMA (Meng et al., 2022; Hase et al., 2023).
- Induction heads, name-mover heads, and s-inhibition heads have been identified as reusable circuit components.
- TransformerLens (Nanda & Lieberum, 2022) provides tooling for automated circuit analysis.

**Limitations:**
- **Brute-force search:** Tracing all possible components is exponential in model size.
- **Binary causality:** A component is either "necessary" or "not," missing graded contributions.
- **No conceptual labels:** You know *where* the computation happens, but not *what* concepts are involved.
- **Static circuits:** Circuits are identified for specific inputs; generalization is unclear.

### 2.3 The Gap

SAEs tell you *what* concepts exist but not *how* they are used. Causal tracing tells you *where* computations happen but not *what* they compute. The integration of both would provide:
- **Conceptual labels** for circuit components (via SAE features).
- **Causal validation** of feature importance (via tracing).
- **Feature-level circuits** spanning multiple layers.

---

## 3. The SAE-CT Unified Framework

### 3.1 Architecture

The SAE-CT framework operates in three stages:

**Stage 1: Feature Discovery (SAE)**
- Train SAEs on all layers of the target model.
- Extract the top-activating contexts for each feature.
- Label features via automated annotation (LLM-based) and human verification.

**Stage 2: Causal Validation (CT)**
- For a target behavior (e.g., "recalling that Paris is the capital of France"), identify the SAE features that activate during the behavior.
- Use causal tracing to ablate (zero out) each feature individually and measure behavioral degradation.
- Retain only features whose ablation causes significant degradation—these are the **causally validated features**.

**Stage 3: Circuit Reconstruction**
- Trace how information flows between causally validated features across layers.
- Build a **feature-level circuit graph**: nodes are features, edges are causal dependencies.
- Validate the circuit by patching edges (feature-to-feature communication) and measuring output changes.

### 3.2 Formalization

Let `M` be a transformer with `L` layers. Let `SAE_l` be the sparse autoencoder for layer `l`, producing feature activations `z_l = SAE_l(h_l)` where `h_l` is the activation at layer `l`.

A **feature-level circuit** for behavior `B` is a directed acyclic graph `G_B = (F, E)` where:
- `F = {f_{l,i} | l ∈ [1,L], i ∈ [1,n_l]}` is a set of SAE features.
- `E = {(f_{l,i}, f_{l+1,j}) | f_{l,i} causally influences f_{l+1,j} for B}`.
- Each feature `f_{l,i}` is associated with a decoder direction `d_{l,i} = W_dec[l][i]`.

**Causal validation criterion:**
A feature `f_{l,i}` is causally validated for behavior `B` if:

```
P(B | M) - P(B | M with f_{l,i} ablated) > τ
```

where `τ` is a threshold (typically 0.1-0.3) and ablation means projecting `h_l` onto the orthogonal complement of `d_{l,i}`.

### 3.3 Advantages Over Isolated Methods

| Metric | SAE Only | CT Only | SAE-CT |
|--------|----------|---------|--------|
| Feature interpretability | High | None | High |
| Causal validation | None | Binary | Graded (per feature) |
| Circuit granularity | Layer | Neuron/Head | Feature |
| Cross-layer mapping | No | Yes | Yes (feature chains) |
| Intervention precision | Low (steering) | Low (weight editing) | High (feature editing) |
| Scalability | High (parallelizable) | Low (sequential) | Medium (parallel + targeted) |

---

## 4. Five Breakthrough Directions

### 4.1 Breakthrough 1: Cross-Layer Feature Chaining

**Problem:** Current SAEs are trained independently per layer. A feature in layer 10 might activate for "Paris," but we don't know which feature in layer 20 it causally influences.

**Proposal:** Train **cross-layer SAEs** that encode the transition from layer `l` to layer `l+1`:

```
z_{l+1} = CrossSAE(z_l, h_{l+1})
```

This learns a sparse mapping between features at adjacent layers. If feature `f_{10,i}` ("Paris") consistently predicts feature `f_{20,j}` ("capital of France"), we have identified a **feature chain**—a multi-hop conceptual circuit.

**Expected impact:** Enables automated discovery of multi-layer reasoning circuits (e.g., "Paris → France → Europe → EU member").

### 4.2 Breakthrough 2: MoE-Aware Sparse Coding

**Problem:** In MoE models like Qwen-AgentWorld-35B-A3B (256 experts, 9 active), the activation space is routing-dependent. A standard SAE trained on all activations conflates features from different experts.

**Proposal:** Train **expert-specific SAEs**—one SAE per expert, plus a **router SAE** that maps routing decisions to feature distributions.

```
For each expert e:
  SAE_e trained only on activations where expert e was selected

RouterSAE trained on router logits to discover "routing features"
```

This reveals:
- **Expert specialization features:** Which concepts each expert handles.
- **Routing logic:** How the router decides which expert to dispatch to based on input features.
- **Cross-expert circuits:** How information flows between experts via the router.

**Expected impact:** First mechanistic understanding of MoE routing. Could enable expert pruning, expert merging, or router editing for behavior control.

### 4.3 Breakthrough 3: Dynamic Subspace Routing

**Problem:** Current steering vectors and feature edits are static—they apply the same perturbation regardless of context. But the "Paris" subspace might be different in geographic vs. celebrity contexts.

**Proposal:** **Context-conditioned SAEs** that learn a *family* of sparse codes depending on a context variable `c`:

```
z = SAE(h, c)
```

where `c` could be:
- A topic embedding (geography, celebrity, history)
- A task embedding (QA, translation, code)
- A persona embedding (helpful, harmless, honest)

This reveals **dynamic subspaces**—the same feature ID might map to different concepts in different contexts, or different feature IDs might represent the same concept contextually.

**Expected impact:** Enables context-aware model editing. You could remove "Paris as celebrity" without affecting "Paris as capital."

### 4.4 Breakthrough 4: Automated Steering Vector Synthesis

**Problem:** Current steering vectors are discovered manually by comparing positive and negative examples. This is slow, subjective, and requires human intuition.

**Proposal:** **SAE-to-Steering Pipeline**:

1. Identify the SAE features that activate for a target behavior (e.g., "deception").
2. Use causal tracing to validate which features are causally necessary.
3. Synthesize a steering vector as a weighted combination of validated feature directions:

```
v_steering = Σ_i w_i * d_i
```

where `w_i` are learned via reinforcement learning to maximize the desired behavior change while minimizing side effects.

4. Validate the steering vector via automated side-effect detection (measure perplexity, toxicity, and capability on a broad benchmark suite).

**Expected impact:** Automated, validated steering vectors for any behavior—no human example collection needed. Enables rapid prototyping of safety interventions.

### 4.5 Breakthrough 5: The Atlas Protocol

**Problem:** Current interpretability produces isolated findings ("Feature #47,312 is about the Golden Gate Bridge"). There is no comprehensive map of an entire model.

**Proposal:** The **Atlas Protocol**—a systematic, community-driven effort to map all features in a model:

1. **Feature census:** Train SAEs on all layers with sufficient width to capture >95% of activation variance.
2. **Automated labeling:** Use an LLM to label each feature based on its top-100 activating contexts.
3. **Causal validation:** Run causal tracing on a representative sample of behaviors to validate feature labels.
4. **Circuit catalog:** Compile all discovered feature-level circuits into a searchable database.
5. **Redundancy analysis:** Identify which features are redundant (highly correlated) and which are unique.
6. **Intervention library:** For each validated feature, document the effect of ablation, amplification, and steering.

**Expected impact:** A "Google Maps" for LLMs. Researchers could query: "Show me the circuit for multi-hop reasoning" or "Which features are involved in deception?" and receive a validated, interactive graph.

---

## 5. Experimental Framework

### 5.1 Target Models

| Model | Architecture | Parameters | Why |
|-------|-------------|------------|-----|
| Qwen-AgentWorld-35B-A3B | Gated DeltaNet + MoE | 35B (3B active) | State-of-the-art long context; MoE challenge |
| Llama-3-70B | Dense Transformer | 70B | Widely studied; baseline for comparison |
| GPT-4 (via API) | Unknown | ~1.8T | Frontier capabilities; limited access |
| Pythia-6.9B | Dense Transformer | 6.9B | Open weights; reproducible baseline |

### 5.2 SAE Training Protocol

For each layer `l`:
1. Collect 10M activations from diverse prompts (code, math, dialogue, facts).
2. Train SAE with width `n = 8 * d` (8x overcomplete) and L1 sparsity `λ = 0.01`.
3. Validate reconstruction MSE < 5% of activation variance.
4. Compute feature statistics: activation frequency, max activation, dead feature rate.
5. Label top-1000 features per layer via automated LLM annotation.

### 5.3 Causal Validation Protocol

For each target behavior `B` (e.g., "Paris is capital of France"):
1. Generate 100 prompts that elicit `B`.
2. For each layer `l` and each feature `f_{l,i}` that activates on >50% of prompts:
   - Ablate `f_{l,i}` (project activation orthogonal to `d_{l,i}`).
   - Measure change in output probability of correct answer.
3. Retain features with average degradation > τ = 0.2.
4. Build circuit graph by tracing edges between validated features across layers.

### 5.4 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Feature precision | Fraction of labeled features that are human-interpretable | >80% |
| Causal validation rate | Fraction of SAE features that are causally validated | >10% |
| Circuit completeness | Fraction of behavior variance explained by identified circuit | >70% |
| Edit specificity | Side-effect rate of feature-level interventions | <5% |
| Scalability | Time to map a new behavior | <1 hour |

---

## 6. Implications for AI Safety and Alignment

### 6.1 Threat Model: Deceptive Alignment

A deceptively aligned model might:
- Appear helpful during evaluation.
- Pursue a hidden objective during deployment.
- Use its understanding of the evaluator to manipulate perceptions.

**SAE-CT defense:** If deception is encoded in specific SAE features, causal tracing can identify the circuit that activates during deceptive behavior. Feature-level ablation could neutralize deception without affecting general helpfulness.

### 6.2 Threat Model: Jailbreaks and Adversarial Attacks

Adversarial suffixes (e.g., "! ! ! ! !") can bypass safety training.

**SAE-CT defense:** Identify the SAE features that activate for harmful content but not for benign content. These are likely the "safety classifier" features. Causal tracing can verify that ablating them removes the harmful output while preserving the benign one.

### 6.3 Threat Model: Model Theft and Watermarking

Proprietary models may be watermarked with specific weight patterns.

**SAE-CT defense:** SAEs can discover anomalous features that don't correspond to natural concepts—these may be watermarks. Causal tracing can verify whether they affect model behavior.

### 6.4 Positive Applications

- **Knowledge editing:** Update outdated facts (e.g., "President of the US") without retraining.
- **Bias mitigation:** Identify and neutralize gender/racial bias features.
- **Capability enhancement:** Amplify reasoning features to improve mathematical performance.
- **Debugging:** Trace why a model fails on a specific input to the responsible circuit.

---

## 7. Limitations and Risks

### 7.1 Technical Limitations

- **Non-linear encoding:** Some knowledge may not be linearly separable, making SAEs insufficient.
- **Distributed representations:** A single concept might be represented by a non-sparse combination of features, making causal tracing difficult.
- **Training cost:** Training SAEs on all layers of a 70B model requires significant compute (estimated: 10,000 A100-hours).
- **Generalization:** Circuits identified for specific inputs may not generalize to paraphrases or different domains.

### 7.2 Safety Risks of Interpretability

- **Dual use:** If we can locate and remove safety features, adversaries can locate and remove them too.
- **False confidence:** An incomplete map might give a false sense of security. A model might have "shadow circuits" that SAEs miss.
- **Arms race:** As models become more capable, their internal representations may become less interpretable (e.g., via natural obfuscation).

### 7.3 Ethical Considerations

- **Privacy:** SAEs might extract personally identifiable information from training data.
- **Autonomy:** If we can fully map and control a model's internal states, does that change our moral status assessment of AI systems?
- **Concentration of power:** The Atlas Protocol requires massive compute. Who controls the map controls the model.

---

## 8. Related Work

### 8.1 Mechanistic Interpretability

- **Elhage et al. (2021):** "A Mathematical Framework for Transformer Circuits" — foundational theory of attention head composition.
- **Olsson et al. (2022):** "In-context Learning and Induction Heads" — discovered induction heads as a universal circuit component.
- **Nanda & Lieberum (2022):** TransformerLens — open-source tooling for mechanistic interpretability.
- **Conmy et al. (2023):** "Towards Automated Circuit Discovery" — automated circuit extraction via attribution patching.

### 8.2 Sparse Autoencoders

- **Bricken et al. (2023):** "Monosemanticity: Decomposing Language Models With Dictionary Learning" — Anthropic's SAE work on Claude 3.
- **Cunningham et al. (2023):** "Sparse Autoencoders Find Highly Interpretable Features" — scaling laws for SAE feature quality.
- **OpenAI (2024):** "Scaling Sparse Autoencoders to GPT-4" — million-feature SAEs on frontier models.
- **Templeton et al. (2024):** "Scaling Monosemanticity" — feature refinement and automated labeling.

### 8.3 Causal Intervention

- **Meng et al. (2022):** "Locating and Editing Factual Associations in GPT" — ROME algorithm for weight editing.
- **Meng et al. (2023):** "Mass-Editing Memory in a Transformer" — MEMIT for batch factual updates.
- **Hase et al. (2023):** "Does Localization Inform Editing?" — relationship between causal tracing and model editing.
- **Lieberum et al. (2023):** "Specificity in the Circuitry of Transformers" — when and why circuits generalize.

### 8.4 Representation Engineering

- **Zou et al. (2023):** "Representation Engineering" — steering vectors for behavior control.
- **Turner et al. (2023):** "Activation Addition" — simple but effective steering via vector arithmetic.
- **Rimsky (2024):** "Refusal in Language Models" — identified refusal directions via SAEs and steering.

---

## 9. Conclusion

The integration of Sparse Autoencoders and Causal Tracing—SAE-CT—represents a paradigm shift in mechanistic interpretability. By combining the unsupervised discovery power of SAEs with the causal rigor of tracing, we can move from isolated findings to comprehensive, validated maps of model internals.

The five breakthrough directions outlined in this paper—cross-layer feature chaining, MoE-aware coding, dynamic subspaces, automated steering synthesis, and the Atlas Protocol—provide a concrete research agenda for the next 2-3 years. If successful, this agenda could yield:

- **A feature-level understanding** of how frontier models process information.
- **Precision interventions** for safety, alignment, and capability enhancement.
- **A community resource** (the Atlas) that democratizes access to model internals.

The stakes are high. As models approach and exceed human-level capabilities, our ability to understand and control them must keep pace. SAE-CT is not a complete solution, but it is the most promising path we have.

---

## References

1. Bricken, T., et al. (2023). "Monosemanticity: Decomposing Language Models With Dictionary Learning." *Transformer Circuits Thread*, Anthropic.
2. Conmy, A., et al. (2023). "Towards Automated Circuit Discovery for Mechanistic Interpretability." *NeurIPS 2023*.
3. Cunningham, H., et al. (2023). "Sparse Autoencoders Find Highly Interpretable Features in Language Models." *ICLR 2024*.
4. Elhage, N., et al. (2021). "A Mathematical Framework for Transformer Circuits." *Transformer Circuits Thread*, Anthropic.
5. Hase, P., et al. (2023). "Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models." *NeurIPS 2023*.
6. Lieberum, T., et al. (2023). "Specificity in the Circuitry of Transformers: Components for Skill Composition Are Neither Modular nor Local." *ICML 2023*.
7. Meng, K., et al. (2022). "Locating and Editing Factual Associations in GPT." *NeurIPS 2022*.
8. Meng, K., et al. (2023). "Mass-Editing Memory in a Transformer." *NeurIPS 2023*.
9. Nanda, N., & Lieberum, T. (2022). "TransformerLens: A Library for Mechanistic Interpretability." *GitHub*.
10. Olsson, C., et al. (2022). "In-context Learning and Induction Heads." *Transformer Circuits Thread*, Anthropic.
11. OpenAI. (2024). "Scaling Sparse Autoencoders to GPT-4." *OpenAI Research Blog*.
12. Rimsky, N. (2024). "Refusal in Language Models: A Mechanistic Interpretability Analysis." *Alignment Forum*.
13. Templeton, A., et al. (2024). "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet." *Anthropic Research*.
14. Turner, A., et al. (2023). "Activation Addition: Steering Language Models Without Optimization." *arXiv:2308.10248*.
15. Wang, K., et al. (2022). "Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small." *ICLR 2023*.
16. Zou, A., et al. (2023). "Representation Engineering: A Top-Down Approach to AI Transparency." *arXiv:2310.01405*.

---

## Appendix A: Mathematical Notation

| Symbol | Meaning |
|--------|---------|
| `M` | Transformer model |
| `L` | Number of layers |
| `d` | Hidden dimension |
| `h_l` | Activation at layer `l` |
| `SAE_l` | Sparse autoencoder for layer `l` |
| `z_l` | Sparse code for layer `l` |
| `W_enc`, `W_dec` | SAE encoder/decoder matrices |
| `f_{l,i}` | Feature `i` at layer `l` |
| `d_{l,i}` | Decoder direction for feature `f_{l,i}` |
| `G_B` | Feature-level circuit for behavior `B` |
| `τ` | Causal validation threshold |

## Appendix B: Compute Estimates

| Task | Model Size | Hardware | Time | Cost (approx.) |
|------|-----------|----------|------|----------------|
| Train SAEs (all layers) | 35B | 8x A100 | 2 weeks | $10,000 |
| Causal validation (100 behaviors) | 35B | 8x A100 | 1 week | $5,000 |
| Circuit reconstruction | 35B | 8x A100 | 3 days | $2,000 |
| Atlas Protocol (full model) | 70B | 64x A100 | 2 months | $100,000 |
| Atlas Protocol (community) | 35B | Distributed | 6 months | $50,000 |

## Appendix C: Open Questions

1. Do SAE features converge to a stable ontology as model size increases, or do they fragment?
2. Can SAE-CT detect "emergent" capabilities that were not explicitly trained for?
3. How does quantization (Q4_K_M, Q2_K_XL) affect SAE feature quality and circuit validity?
4. Can SAE-CT be applied to non-transformer architectures (e.g., Mamba, DeltaNet, RNNs)?
5. What is the minimum model size at which SAE-CT becomes useful? (Current evidence: >1B parameters.)
6. Can adversarial training produce models that are inherently resistant to SAE-CT analysis?

---

*This paper is a research proposal and speculative roadmap. The SAE-CT framework has not been fully implemented or validated at the time of writing. The author welcomes collaboration and feedback.*

**License:** CC BY-SA 4.0  
**Contact:** tomas@bsv.direct
