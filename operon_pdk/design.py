"""
operon_pdk.design — the design point produced by the agentic chip-design AI.

A Design is the set of decisions the upstream AI made, split into the two
domains the diagnostic must discriminate between:

  * MATERIAL / PROCESS   — epitaxy + fab knobs (Al fraction, barrier thickness,
                           V/III ratio, etch power/time, anneal T, passivation)
  * TOPOLOGY / LAYOUT    — circuit + physical layout knobs (duty cycle, input
                           voltage, switching frequency, output current, gate
                           geometry, package thermal resistance, loop parasitic)

Each scalar is held as an autograd.Value leaf so the diagnostic can read
d(failure)/d(leaf) for every knob in one backward pass and sum the contribution
by domain. `from_ai_weights` adapts a raw vector/dict emitted by the agentic AI
into a Design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import autograd as ag

MATERIAL = "MATERIAL/PROCESS"
LAYOUT = "TOPOLOGY/LAYOUT"

# which leaf belongs to which domain (drives attribution bucketing)
DOMAIN_OF = {
    # material / process
    "x": MATERIAL,
    "d_algan": MATERIAL,
    "v_iii_ratio": MATERIAL,
    "p_rf": MATERIAL,
    "t_etch": MATERIAL,
    "t_anneal": MATERIAL,
    "eta_passivation": MATERIAL,
    # topology / layout
    "duty": LAYOUT,
    "v_in": LAYOUT,
    "f_sw": LAYOUT,
    "i_out": LAYOUT,
    "W_mm": LAYOUT,
    "L_um": LAYOUT,
    "R_th": LAYOUT,
    "L_par": LAYOUT,
    "n_xfmr": LAYOUT,
}

# nominal, healthy reference design (a known-good Cell)
NOMINAL = {
    # material / process
    "x": 0.25,            # AlGaN Al fraction
    "d_algan": 20e-9,     # barrier thickness, m
    "v_iii_ratio": 1500.0,
    "p_rf": 50.0,         # etch RF power, W
    "t_etch": 30.0,       # etch time, s
    "t_anneal": 850.0 + 273.15,  # K
    "eta_passivation": 0.70,
    # topology / layout
    "duty": 0.5,          # duty cycle (dual active bridge)
    "v_in": 48.0,         # input bus voltage, V
    "f_sw": 1.0e6,        # switching frequency, Hz
    "i_out": 30.0,        # output current, A
    "W_mm": 10.0,         # total gate width, mm
    "L_um": 0.5,          # gate length, um
    "R_th": 0.5,          # junction-to-ambient thermal resistance, K/W
    "L_par": 1.0e-9,      # commutation-loop parasitic inductance, H
    "n_xfmr": 1.0,        # transformer turns ratio
}


@dataclass
class Design:
    """A traced design point. Each field name maps to an autograd leaf Value."""

    values: dict = field(default_factory=dict)   # name -> ag.Value (leaves)

    @classmethod
    def from_params(cls, params: dict) -> "Design":
        """Build a Design from a plain {name: float} dict, filling defaults."""
        merged = dict(NOMINAL)
        merged.update(params or {})
        leaves = {k: ag.value(v, label=k) for k, v in merged.items()}
        return cls(values=leaves)

    @classmethod
    def from_ai_weights(cls, ai_output) -> "Design":
        """
        Adapt the agentic chip-design AI's emitted design into a Design.

        Accepts either a {name: value} dict (preferred) or an ordered sequence
        aligned to NOMINAL's key order. Unknown keys are ignored; missing keys
        fall back to NOMINAL.
        """
        if isinstance(ai_output, dict):
            params = {k: float(v) for k, v in ai_output.items() if k in NOMINAL}
        else:
            keys = list(NOMINAL.keys())
            params = {k: float(v) for k, v in zip(keys, ai_output)}
        return cls.from_params(params)

    # convenience accessors -------------------------------------------------
    def __getitem__(self, name: str) -> ag.Value:
        return self.values[name]

    def leaves(self):
        return self.values.items()

    def reset_grads(self):
        for v in self.values.values():
            v.grad = 0.0

    def as_floats(self) -> dict:
        return {k: v.data for k, v in self.values.items()}
