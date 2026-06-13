# operon.pdk — Operon Technologies PDK v0.1 + Physics-Informed Neural Marker

A differentiable, **pure-Python (stdlib-only)** implementation of the Operon
Process Design Kit for the GaN+CMOS vertical power-distributor chip, plus the
**physics-informed neural marker** that diagnoses *what went wrong* in a design
emitted by the agentic chip-design AI.

It answers the core R&D question: when a Cell fails, **is it a TOPOLOGY/LAYOUT
issue or a MATERIAL/PROCESS (material-science) issue?** — by running the design
forward through the PDK physics and then back-propagating the observed failure
to every design knob.

## What's here

```
operon.pdk/
├── README.md
├── requirements.txt              # none — runs on CPython 3.8+ stdlib
├── run_demo.cmd                  # double-click / run to see it work
├── docs/
│   ├── operon_pdk_spec_v0.1.md       # the maths (fetched from Drive)
│   └── operon_pnn_architecture_v0.1.md
├── operon_pdk/                   # the package
│   ├── autograd.py               # tiny reverse-mode autodiff (the back-prop engine)
│   ├── constants.py              # physical + GaN/AlGaN constants
│   ├── material.py               # spec §3: polarization, 2DEG, V_th, mobility
│   ├── process.py                # spec §4 + §5.1: process → material bridge
│   ├── device.py                 # spec §5.2 + §6: ASM-HEMT params, R_on, self-heating
│   ├── failure.py                # spec §1.4/§2/§5.3: failure modes (mixed-domain)
│   ├── design.py                 # the design point from the agentic AI
│   └── pinn.py                   # the neural marker: forward predict + backward diagnose
└── examples/
    └── diagnose_demo.py          # four worked designs
```

## Run it

Needs Python 3.8+ on PATH (this machine has 3.12 installed via winget). Either:

```bat
run_demo.cmd
```

or directly:

```bat
python examples\diagnose_demo.py
```

If `python` isn't found in a fresh terminal, use the full path
`%LOCALAPPDATA%\Programs\Python\Python312\python.exe` or open a new terminal so
the updated PATH is picked up.

## How the diagnosis works (the "back-and-forth propagation")

The PDK is one long **differentiable function**:

```
process knobs ─▶ material (rho_disl, D_it, rho_c)
                     │
material knobs ─▶ device (n_s, V_th, mu, R_on)
                     │
topology/layout ─▶ failure modes (breakdown, overtemp, current_collapse, …)
```

1. **FORWARD** — evaluate the design through this graph and predict every
   failure mode. (`pinn.predict`)
2. **BACKWARD** — take the observed/worst failure scalar and call `.backward()`.
   Reverse-mode autodiff gives `d(failure)/d(knob)` for *every* knob in one
   pass. Each gradient is scaled into a unit-free **elasticity**
   `(Δfailure/failure)/(Δknob/knob)` and summed by domain.
3. **VERDICT** — the domain (MATERIAL/PROCESS vs TOPOLOGY/LAYOUT) with the
   larger summed contribution, with a confidence and the top offending knobs.

This is "physics-informed" because the graph edges are the PDK's **physical
equations**, not free neural weights. The only tunable weights are the
literature-curated bridge sensitivities in `process.py`. Per the PNN
architecture doc (§8), v0.2 swaps those edges for trained DFT/TCAD surrogates
**without changing this engine's interface**.

## Using it on a real AI design

```python
from operon_pdk import diagnose, predict, format_diagnosis

# whatever the agentic chip-design AI emitted (dict of knob -> value;
# any missing knob falls back to the known-good NOMINAL Cell)
ai_design = {
    "v_in": 110.0, "L_par": 1.2e-8, "f_sw": 2.0e6,   # layout knobs
    "p_rf": 60.0,  "t_etch": 30.0, "x": 0.25,         # material/process knobs
}

print(format_diagnosis(diagnose(ai_design)))   # auto-pick worst failure
print(format_diagnosis(diagnose(ai_design, failure_mode="breakdown")))
```

`diagnose()` accepts a `{knob: value}` dict, an ordered vector (aligned to
`design.NOMINAL`'s key order), or a `Design` object — see
`Design.from_ai_weights`.

## Knobs and their domains

| Domain | Knobs |
| --- | --- |
| MATERIAL/PROCESS | `x` (Al fraction), `d_algan` (barrier nm→m), `v_iii_ratio`, `p_rf`, `t_etch`, `t_anneal`, `eta_passivation` |
| TOPOLOGY/LAYOUT | `duty`, `v_in`, `f_sw`, `i_out`, `W_mm`, `L_um`, `R_th`, `L_par`, `n_xfmr` |

## Scope (v0.1)

- Implements the **classical-physics** PDK and the **diagnostic neural marker**
  on top. Both are runnable today with zero data and zero GPUs.
- The five DFT/TCAD/SPICE surrogate networks in the PNN doc (§3) are **v0.2** —
  they need a synthetic simulator dataset that does not exist yet (~$100–200K of
  offline compute). This package is the v0.1 substrate they plug into.
- Coefficients (breakdown field, trap-generation rates, aging prefactors) are
  literature-curated/calibrated for plausibility, to be refit against
  first-partner wafer data in v0.2 (PNN doc §6).

*Operon Technologies — internal R&D toolchain.*
