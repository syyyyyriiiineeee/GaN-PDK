# Operon PDK v0.1 — Mathematical Specification

**Scope:** Part 1 (EDA-facing). Fab integration (SPC, drift detection) is Part 2.

**Target chip:** GaN+CMOS co-packaged power IC for AI datacenter power delivery.

**Nodes:** ~0.25–0.5µm GaN gate length on 200mm GaN-on-Si wafer + 180nm BCD CMOS, heterogeneous co-packaged.

**Cell architecture:** 100 universal conversion cells, ~1mm² each, on 10×10mm die.

**Inputs to the PDK:** topology, operating spec, material stack, process flow.

**Outputs from the PDK:** ASM-HEMT compact model file, DRC rule deck, characterization recommendations, failure-mode probability report.

## 1. Topology Layer

**Input:** circuit graph G = (V, E) where V = components (HEMT switches, capacitors, inductors, resistors), E = electrical connections.

### 1.1 Circuit equations (Kirchhoff's laws)

- KCL at each node n: Σ I_in(n) = Σ I_out(n)
- KVL around each loop l: Σ V(l) = 0

### 1.2 State-space averaging for switching topology

For a switching converter with duty cycle D, state vector x = [i_L, v_C]:

    ẋ = A(D) x + B(D) u
    y = C(D) x

Buck topology example:

    A = [-R_L/L,  -1/L  ;  1/C,  -1/(RC)]
    B = [D/L     ;  0]

### 1.3 Conversion ratio M(D) per topology

| Topology | M(D) |
| :-: | :-: |
| Buck | D |
| Boost | 1/(1−D) |
| Buck-Boost | D/(1−D) |
| LLC resonant | f(f_sw/f_res, Q, n) |
| Full-bridge phase-shift | D × n_xfmr |
| Dual active bridge (bidirectional, your Cell) | D × n_xfmr |

### 1.4 Component stress

For each device i:

- V_stress(i) = max voltage across device over switching period
- I_stress(i) = max current through device
- I_rms(i) = √(1/T ∫ I(i,t)² dt)
- E_sw(i) = ½ × V_DS(i) × I_D(i) × t_sw × f_sw  (switching loss per cycle)
- P_cond(i) = I_rms(i)² × R_on(i)               (conduction loss)

**Output to next layer:** per-component spec requirements (V_breakdown, I_max, R_on_max, C_oss_max).

## 2. Operating Specs Layer

**Input:** V_in range, V_out, I_out, f_sw, T_amb range, efficiency target η, lifetime target.

### 2.1 Power and efficiency

    P_in = V_in × I_in
    P_out = V_out × I_out
    η = P_out / P_in
    P_loss = Σ_i P_cond(i) + Σ_i P_sw(i) + Σ_i P_mag(i)

For η > 95 % at 1 kW output → P_loss < 50 W total budget.

### 2.2 Magnetic component sizing

    L = V_L × Δt / ΔI_L

ΔI_L = allowed ripple, typically 20–30 % of I_avg.
B_max < B_sat of core material (to avoid saturation).
Air gap design: l_g = µ₀ × N² × A_e / L.

### 2.3 Capacitor sizing

    C_out = I_out × Δt / ΔV_out

ESR constraint: ΔV_ripple = I_ripple × ESR + I_ripple × T_sw / (2C).
Voltage rating: V_C_max ≥ V_out × 1.2 (derating).

### 2.4 Thermal budget

    ΔT_junction = P_dissipated × R_thermal_total
    R_thermal_total = R_jc + R_cs + R_sa

Constraint: T_junction < T_max ≈ 175 °C for GaN.

### 2.5 Reliability / lifetime model

Arrhenius + voltage acceleration:

    MTTF = A × exp(E_a / kT) × (V/V_ref)^(−n)

Required failure rate: FIT < 100 (failures per 10⁹ device-hours) for 10-year datacenter target.

**Output to next layer:** per-device thermal stress, voltage stress, cumulative damage targets.

## 3. Material Stack Layer

**Standard GaN-on-Si HEMT stack:**

| Layer | Thickness | Notes |
| :-: | :-: | :-: |
| Si substrate | 1000 µm | mechanical + thermal |
| AlN nucleation | 100–300 nm |   |
| AlGaN graded buffer | 2–5 µm | strain management |
| C-doped GaN buffer | 1–2 µm | vertical isolation |
| GaN channel | 100–200 nm | unintentionally doped |
| AlGaN barrier | 15–30 nm | Al composition x = 0.20–0.30 |
| GaN cap | 1–3 nm |   |
| SiN passivation | 50–100 nm | surface trap reduction |

### 3.1 Polarization charge at AlGaN/GaN interface

Spontaneous polarization (Ambacher 2000):

    P_sp(AlGaN) = −0.090 x − 0.034 (1−x) + 0.021 x (1−x)   [C/m²]
    P_sp(GaN)   = −0.034                                    [C/m²]
    ΔP_sp = P_sp(AlGaN) − P_sp(GaN)

Piezoelectric polarization (from strain):

    ε(x) = (a_GaN − a_AlGaN(x)) / a_AlGaN(x)
    P_pz(x) = 2 × ε(x) × (e_31(x) − e_33(x) × C_13(x)/C_33(x))

Total polarization-induced sheet charge:

    σ_pol = |ΔP_sp + P_pz(AlGaN)|

For x = 0.25: σ_pol ≈ 1.2 × 10¹³ cm⁻² × q ≈ 1.9 × 10⁻⁶ C/cm².

### 3.2 2DEG sheet charge density

    n_s = (σ_pol / q) − (ε_AlGaN × ε₀ / (q × d_AlGaN)) × (φ_b + E_F − ΔE_c)

For x = 0.25, d_AlGaN = 20 nm: n_s ≈ 1 × 10¹³ cm⁻².

### 3.3 Band offset

    ΔE_c(x) = 0.7 × [E_g(AlGaN) − E_g(GaN)]
    E_g(AlGaN) = x × E_g(AlN) + (1−x) × E_g(GaN) − x(1−x) × b

Bowing parameter b ≈ 1.0 eV.

### 3.4 Threshold voltage from material stack

    V_th = φ_b − ΔE_c − (q × n_s × d_AlGaN)/(ε_AlGaN × ε₀) − σ_pol × d_AlGaN / (ε_AlGaN × ε₀)

This feeds directly into the ASM-HEMT compact model.

### 3.5 2DEG mobility model

    1/µ_total = 1/µ_acoustic + 1/µ_polar_optical + 1/µ_interface_roughness + 1/µ_impurity

At T = 300 K, n_s = 10¹³ cm⁻²: µ_2DEG ≈ 1500–2000 cm²/V·s.

**Output to next layer:** V_th, µ_eff, n_s for each operating point.

## 4. Process Flow Layer

### 4.1 MOCVD epitaxial growth

Growth rate (Arrhenius):

    R = k₀ × P_TMGa × P_NH3^α × exp(−E_a / kT)

E_a ≈ 1.5 eV; T = 1050–1100 °C.

Defect generation (dislocation density):

    ρ_disl ∝ (V/III − V/III_opt)² + f(temperature uniformity)

Typical for GaN-on-Si: 10⁸–10⁹ cm⁻².

### 4.2 Plasma etch (gate recess)

Etch rate:

    R_etch = R_phys(E_ion) + R_chem(F_radical)

Surface trap density introduced:

    D_it = D_it,0 + k_damage × P_RF^β × t_etch

β ≈ 1.5 for Cl-based etch chemistry.

### 4.3 RTA anneal

Fick's second law:

    ∂C/∂t = D × ∂²C/∂x²
    D(T) = D₀ × exp(−Q / kT)

Dopant activation:

    η_act = 1 − exp(−t × ν × exp(−E_a / kT))

### 4.4 Metallization (ohmic contact formation)

Specific contact resistance (thermionic-field emission):

    ρ_c = (kT/q²) × √(m* × ε_s / N_D) × exp(2 × √(m* × ε_s) × φ_B / (ħ × √N_D))

For Ti/Al/Ni/Au on AlGaN/GaN after 850 °C anneal: ρ_c ≈ 10⁻⁶ Ω·cm².

### 4.5 Passivation (PECVD SiN or ALD Al₂O₃)

    D_it,passivated = D_it,unpassivated × (1 − η_passivation)

η_passivation depends on deposition chemistry, temperature, and stress.

**Output to bridge layer:** process-induced material modifications (dislocations, traps, dopants, contact resistance).

## 5. Bridge Equations (the novel work)

### 5.1 Process → Material sensitivities

| Sensitivity | Source |
| :-: | :-: |
| ∂ρ_disl / ∂(V/III) | MOCVD physics + literature fit |
| ∂D_it / ∂(P_etch) | empirical correlation (literature) |
| ∂n_s / ∂(d_AlGaN) | analytical from polarization eqns |
| ∂µ / ∂(ρ_disl) | scattering theory + literature fit |
| ∂ρ_c / ∂(T_anneal) | thermionic-field emission model |

### 5.2 Material → Device parameter mapping (feeds ASM-HEMT)

| ASM-HEMT parameter | Computed from |
| :-: | :-: |
| V_th | polarization + barrier thickness (§3.4) |
| µ_eff | scattering + 2DEG density (§3.5) |
| R_on | µ × n_s × W/L + contact resistance |
| g_m | derivative of I_D vs V_gs |
| C_gs, C_gd | geometry + dielectric constants |
| I_g (gate leakage) | Fowler-Nordheim tunneling through barrier |
| ΔV_th (current collapse) | trap density D_it (from process) |
| R_th (self-heating) | substrate thermal conductivity + die geometry |

### 5.3 Material → Failure mode propagation

Current collapse magnitude:

    ΔI_D / I_D = D_it × A_trap × (V_DS − V_kink) / (n_s × q)

Gate leakage (Fowler-Nordheim form):

    I_g = A × exp(−B / (V_g − V_th))

Vth shift over time (reliability degradation):

    ΔV_th(t) = α × t^n × exp(−E_a / kT) × (V_stress / V_ref)^β

n ≈ 0.2–0.3 for GaN HEMTs under DC bias stress.

## 6. Output Layer A: ASM-HEMT Compact Model

The PDK generates an ASM-HEMT model card (~100 parameters). Core equations:

Surface potential (solved self-consistently):

    V_gs − V_off = ψ_s + (q × n_s(ψ_s) × t_b) / ε_b

Charge:

    Q_ch = q × n_s × W × L

Drain current (with mobility degradation, velocity saturation, self-heating):

    I_D = (W × µ_eff × Q_ch / L) × V_DS_eff × (1 + λ × V_DS) / (1 + θ × (V_gs − V_th))

Self-heating coupling:

    T_chip = T_amb + I_D × V_DS × R_th
    µ_eff(T) = µ_300 × (T / 300)^(−α)

**Output format:** .lib or .scs file consumed by Spectre, HSPICE, LTSpice, ngspice.

## 7. Output Layer B: DRC Rules

DRC rules are derived directly from process-step capabilities:

| Rule | Source |
| :-: | :-: |
| Min gate length | plasma etch resolution |
| Min metal width | lithography resolution + metal step coverage |
| Min spacing | etch sidewall slope + lithography overlay |
| Density rules | CMP planarization requirement, stress uniformity |

**Output format:** rule deck (.lyp for KLayout, .cl for Calibre, .lvs for layout-vs-schematic).

## 8. Output Layer C: Characterization Recommendations

For every predicted failure mode, the PDK emits:

- Which characterization method confirms it (SEM, TEM, DLTS, pulsed I-V, C-V, …)
- Sampling plan (how many die, where on wafer, what test conditions)
- Acceptance limits (the value range above which the failure is flagged)

**Output format:** .json test plan + .pdf report.

## 9. Failure-mode coverage matrix (v0.1 EDA-facing scope)

| Failure mode | Material driver | Process driver(s) | Sim | Obs |
| :-: | :-: | :-: | :-: | :-: |
| Current collapse | D_it (traps) | plasma etch, passivation | TCAD + ASM-HEMT | pulsed I-V, DLTS |
| Gate leakage | barrier defects | barrier growth, gate metal | TCAD (tunneling) | I-V, C-V |
| V_th shift | trap-induced charge | passivation, anneal | ASM-HEMT (aging) | DC bias stress |
| R_on degradation | µ, contact resistance | growth, metallization | ASM-HEMT | I-V |
| Self-heating | R_th | substrate, die attach | thermal sim + ASM-HEMT | thermal imaging |
| Trap-state effects | D_it spectrum | etch, passivation | DLTS sim + TCAD | DLTS |
| Parasitic effects | layout R/L/C | metal stack, geometry | ANSYS Q3D + SPICE | S-parameter |
| Reliability degradation | aged D_it, ΔV_th | full process history | reliability sim | HTOL, HAST |

## 10. Open questions / assumptions for v0.1

- Voltage class not yet pinned (100 V / 200 V / 650 V class to be chosen based on target system)
- CMOS control die assumed in 180 nm BCD; could shift to 130 nm BCD if integration density needs it
- Foundry not yet selected; numbers above assume a GF 8GaN-class process on 200mm
- Bridge sensitivities curated from literature for v0.1 — refined with first-partner test data in v0.2
- NN surrogates introduced in v0.2 (trained on synthetic data from §6 sims; see separate ML architecture doc)

*Operon Technologies — PDK Technical Specification v0.1 — internal*
