# Operon PNN Architecture v0.1 — ML Companion to PDK Spec

**Purpose:** specifies how neural networks accelerate and extend the classical-physics PDK described in operon_pdk_spec_v0.1.md.

**Phasing summary:**

| Version | Scope | Timeline |
| :-: | :-: | :-: |
| v0.1 | Classical physics + literature-derived bridge math | months 0–6 |
| v0.2 | NN surrogates trained on synthetic data | months 6–12 |
| v0.3 | Graph attention neural marker | months 12–18 |
| v0.4 | Real-data fine-tuning from design-partner test results | months 18–24 |
| v0.5 | Continuous learning live data loop | months 24+ |

Each version is independently shippable. v0.2+ does not replace v0.1 — it accelerates it.

## 1. Why neural networks at all

The PDK doesn't have a historical training dataset because the kind of causally-traced GaN+CMOS PDK described in v0.1 has never existed. Real-world tape-out data is scarce ($M+ per data point) and won't accumulate fast enough to train NNs directly.

**Solution: physics-generated synthetic data.** Classical simulators (DFT, TCAD, SPICE) are too slow for interactive PDK use (minutes to hours per query) but they can be run *offline*, in parallel, over a parameterized design space. The output is a synthetic dataset that NN surrogates can train on. Once trained, the NNs run in milliseconds and can be queried interactively during design.

This pattern is established in materials science: GNoME, MaterialsProject ML, MACE, NequIP, Allegro, OpenCatalyst — all train on simulator outputs and deploy NN surrogates at 100–1000× the speed of the underlying physics.

## 2. Data generation pipeline

**Input:** the design space, defined as a Cartesian product (or constrained subset) of:

- Material stack parameters: AlGaN x ∈ [0.15, 0.35], d_AlGaN ∈ [10, 30] nm, channel doping, buffer composition
- Geometry parameters: L_g, W_g, L_GS, L_GD, recess depth, field plate dimensions
- Process parameters: V/III ratio, growth T, etch power and time, anneal T and time, passivation thickness
- Operating conditions: V_DS, V_GS, T_junction, f_sw, P_load

**Sampling strategy:**

- Initial coverage: Latin hypercube sampling, ~10K configurations
- Active learning expansion: focus on regions of high model uncertainty, ~40K additional configurations
- Targeted edge cases: high-voltage, high-temperature, high-stress regimes that the design space implies but physics may not have been validated against

**Simulators invoked per configuration:**

- DFT (Quantum ESPRESSO or VASP): trap formation energies, band offsets, polarization charge
- TCAD (Silvaco ATLAS or Sentaurus): full device I-V, C-V, transient response, thermal coupling
- SPICE (ngspice initially, Spectre later): circuit-level behavior at the Cell level

**Output:** labeled dataset stored as Parquet/HDF5. Schema:

    {
      config_hash: str,
      input_params: dict,
      dft_outputs: dict (energies, charges, band structure),
      tcad_outputs: dict (I-V curves, C-V curves, internal fields),
      spice_outputs: dict (transient response, switching loss, efficiency),
      simulator_versions: dict,
      compute_time: float
    }

## 3. NN model hierarchy

Five specialized NN models, each handling one layer of the PDK math. Trained sequentially — earlier models' outputs become features for later ones.

### 3.1 Atomistic surrogate
**Architecture:** MACE (equivariant message-passing GNN) or NequIP
**Input:** atomic positions + species for AlGaN/GaN heterointerface, defect configurations
**Output:** total energy, forces on atoms, charge density, band offsets
**Training data:** ~20K DFT-computed configurations
**Loss:** weighted MSE on energy + forces, physics-informed constraints (rotation equivariance, energy conservation)
**Speedup vs DFT:** ~1000× per query
**Use in PDK:** computing polarization charges and band offsets from material stack changes, much faster than a fresh DFT run

### 3.2 Device-level surrogate
**Architecture:** Fourier Neural Operator (FNO) for spatial fields, MLP for lumped parameters
**Input:** device geometry + material parameters + bias point
**Output:** I-V curves, C-V curves, charge distributions, electric field profiles
**Training data:** ~30K TCAD-computed configurations
**Loss:** MSE on field profiles + L2 on lumped parameters
**Speedup vs TCAD:** ~100× per query
**Use in PDK:** predicting device behavior across the operating envelope without re-running TCAD

### 3.3 Compact model fitter
**Architecture:** constrained MLP with physics-informed output ranges
**Input:** device-level outputs from 3.2 (I-V, C-V at multiple operating points)
**Output:** ASM-HEMT compact model parameters (~100 values: V_th, µ_eff, λ, θ, R_th, etc.)
**Training data:** ~30K device sims with hand-fitted ASM-HEMT models as ground truth
**Loss:** MSE on parameter values + reconstruction loss (sim I-V vs ASM-HEMT-predicted I-V)
**Speedup vs hand-fitting:** ~1000× per device
**Use in PDK:** automatically generating ASM-HEMT model cards from material stack + geometry input

### 3.4 Reliability predictor
**Architecture:** Neural ODE or transformer with time embedding
**Input:** initial device state + stress conditions over time
**Output:** parameter drift trajectory (ΔV_th(t), ΔR_on(t), failure probability vs time)
**Training data:** TCAD-simulated aging studies + accelerated test data when available
**Loss:** MSE on drift trajectories
**Use in PDK:** predicting 10-year lifetime behavior under datacenter operating conditions

### 3.5 Neural marker (graph attention network)
**Architecture:** Graph Attention Network (GAT) on the causal graph from §4–5 of the PDK spec
**Input:** marker placed on one or more nodes (design choice or process parameter)
**Output:** for every reachable node, a predicted state + confidence + most-informative path
**Training data:** simulated traversals on the synthetic graph with known-truth labels
**Loss:** contrastive + reconstruction on graph state propagation
**Use in PDK:** the actual marker mechanism described in the architecture diagram — forward and backward propagation with learned attention weights instead of hand-tuned sensitivities

## 4. Training procedure

**Stage 1 (months 6–9):** train atomistic surrogate (§3.1) on initial 20K DFT runs. Validation on held-out 2K configurations. Target: < 5 meV/atom energy error vs DFT.

**Stage 2 (months 8–11):** train device-level surrogate (§3.2) on 30K TCAD runs. Validation on held-out 3K. Target: < 3% RMS error on I-V across operating envelope.

**Stage 3 (months 10–13):** train compact model fitter (§3.3) using outputs of §3.2 as input. Target: < 2% error on extracted ASM-HEMT parameters vs hand-fit reference.

**Stage 4 (months 12–15):** train reliability predictor (§3.4). Target: < 10% error on Vth drift over simulated 10-year stress.

**Stage 5 (months 14–18):** train neural marker (§3.5) on full causal graph with simulated propagation truth. Target: matches hand-curated sensitivity propagation within 5% on validation queries.

Hardware: 8× A100 or equivalent for ~3 months of training across all stages. Cloud budget estimate: $40–80K.

## 5. Inference orchestration

At PDK query time, the orchestrator (extension of the marker logic from the v0.1 spec) decides per-query whether to use the NN surrogate or the underlying physics:

**Use the NN surrogate when:**
- Query is within the training distribution (checked via uncertainty estimate from the NN itself)
- Response time matters (interactive design exploration)
- Sufficient training data exists for the relevant node

**Fall back to physics when:**
- Query is out-of-distribution (NN uncertainty exceeds threshold)
- High-stakes prediction (final tape-out signoff, customer reliability report)
- Audit mode (customer explicitly requests physics-grade computation)

**Cross-check mode:**
- Both run in parallel; flag disagreement above threshold
- Used periodically to monitor NN accuracy and to identify regions where retraining is needed

Pseudocode:

    def predict(query, mode='auto'):
        if mode == 'physics' or query.requires_audit:
            return physics_simulator(query)
        nn_result, nn_uncertainty = nn_surrogate(query)
        if nn_uncertainty < threshold:
            return nn_result
        return physics_simulator(query)  # fallback

## 6. Refinement loop

Every real wafer characterization from a design partner produces a new ground-truth data point:

    (input_config, real_measurement) ∈ R^d

This data is much more valuable than synthetic data because it captures real-world non-idealities the simulators miss.

**Use in training:**
- Fine-tune NN models on real data with high weighting
- Identify systematic errors in the synthetic data (where physics simulators were wrong)
- Update simulator parameters or NN bias terms to align with reality

**Active learning loop:**
- NN identifies configurations where its uncertainty is highest
- Recommend those configurations as priority for next characterization run with design partners
- Partner's test data fills in the high-uncertainty regions

This is the live data loop that makes Operon's PDK get smarter than competitors with each customer engagement — they're contributing data even when they're consuming the model.

## 7. Compute budget

| Phase | Compute estimate | Wall-clock |
| :-: | :-: | :-: |
| DFT simulator sweep (20K runs) | ~200K core-hours | 2–4 weeks on cluster |
| TCAD simulator sweep (30K runs) | ~50K core-hours | 2–3 weeks |
| SPICE simulator sweep (50K runs) | ~5K core-hours | < 1 week |
| NN training (all five models) | ~5K GPU-hours (A100) | ~2 months |
| Inference per query (post-deployment) | ~milliseconds | real-time |

Cloud budget for full Phase 1 data generation + training: **$100–200K** over 6 months. Manageable with grant + seed funding.

Production inference compute (post-deployment): trivial — even high query rates run on a single GPU box.

## 8. Integration with v0.1 PDK spec

The v0.1 spec (operon_pdk_spec_v0.1.md) is fully implementable without any NN — using literature-derived sensitivity matrices and Bayesian edge weights as the bridge math.

The PNN layer described here is an *accelerator and refiner* sitting on top:

| v0.1 (classical) | + PNN (v0.2+) |
| :-: | :-: |
| Hand-curated edge sensitivities | Learned edge sensitivities from sim data |
| Per-query simulator call (minutes-hours) | NN surrogate call (milliseconds) |
| Static graph | Continuously refined graph from real data |
| Bayesian inference for backward queries | Graph attention for backward + forward |
| ASM-HEMT fit by hand per device | Compact model fitter auto-generates cards |

Same input/output interfaces, same EDA integration (Cadence, Synopsys consume the same format). PNN is internal optimization, invisible to the customer.

## 9. Open questions / risks

- **Simulator accuracy ceiling:** TCAD disagrees with reality at the 5–15% level on many GaN parameters. NN trained on TCAD inherits this gap. The fine-tuning step (§6) is what closes it — but requires real data which doesn't exist until Loop 2 design partners ship samples.
- **Domain shift in fab data:** every foundry's process produces slightly different materials and electrical signatures. NN trained on one foundry's data may not transfer cleanly to another. Mitigation: foundry-conditional embeddings, transfer learning protocols.
- **Compute cost scaling:** if the design space expands (more materials, more process variants), data generation cost scales. Active learning helps but doesn't eliminate the issue.
- **Auditability:** every NN prediction must be checkable against the underlying physics. Orchestrator §5 provides this, but customer trust requires we actually run the audit checks periodically and publish results.
- **NN models are also IP:** trained models are valuable assets. Need protection strategy (encrypted weights, license-bound deployment, etc.) before any open-source release.

*Operon Technologies — PNN Architecture v0.1 — internal companion to PDK spec*
