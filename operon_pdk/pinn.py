"""
operon_pdk.pinn — the physics-informed neural marker (diagnostic engine).

This is the piece that "takes in the weights of the agentic chip-design AI and
helps us understand what went wrong." It implements the forward-and-backward
propagation described in the PNN architecture doc (section 3.5):

  FORWARD  : run the design through the differentiable physics graph
             (process -> material -> device -> failure) and predict every
             failure mode. This is the marker being *placed*.

  BACKWARD : take the observed (or worst predicted) failure, call .backward()
             on its scalar value, and read d(failure)/d(knob) for every design
             leaf. Scale each gradient into a unit-free *elasticity* and sum by
             domain.

The verdict is the domain with the larger summed contribution: a
TOPOLOGY/LAYOUT issue or a MATERIAL/PROCESS (material-science) issue — exactly
the discrimination the request asked for.

Why this is "physics-informed": the graph edges are not free linear-layer
weights, they are the PDK's physical equations. The only tunable weights are the
literature-curated bridge sensitivities in process.py. In v0.2 those edges get
replaced by trained surrogates (PNN doc section 8) without changing this engine.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import failure as fail
from .design import Design, DOMAIN_OF, MATERIAL, LAYOUT

# Human-readable causal chain per failure mode (for the report's "path" line).
CAUSAL_PATH = {
    "breakdown": "v_in/L_par/i_out -> V_stress  ||  L_um/rho_disl -> V_breakdown",
    "overtemp": "R_on(material)+f_sw/v_in/i_out(layout) -> P_loss x R_th -> T_j",
    "current_collapse": "p_rf/t_etch/passivation -> D_it ; x/d_algan -> n_s",
    "gate_leakage": "d_algan -> barrier ; v_in,V_th -> field -> F-N tunneling",
    "vth_shift_10yr": "D_it(process) x V_stress,T_j(layout) -> aging drift",
    "efficiency": "R_on(material) cond-loss + f_sw(layout) sw-loss",
}


@dataclass
class Contribution:
    leaf: str
    domain: str
    grad: float          # d(failure)/d(leaf)
    elasticity: float    # (d failure / failure) / (d leaf / leaf), unit-free
    share: float         # |elasticity| normalised to 1.0 across all leaves


@dataclass
class Diagnosis:
    failure_mode: str
    failure_value: float
    failed: bool
    margin: float
    verdict: str                       # MATERIAL or LAYOUT
    confidence: float                  # dominant-domain share in [0,1]
    domain_share: dict                 # {MATERIAL: x, LAYOUT: y}
    contributions: list                # sorted list[Contribution], descending |elasticity|
    path: str

    def top(self, n=5):
        return self.contributions[:n]


def _attribute(design: Design, metric: fail.FailureMetric):
    """Backward pass -> per-leaf elasticity and domain shares."""
    design.reset_grads()
    f = metric.value
    f.backward()
    fval = f.data if f.data != 0.0 else 1e-30

    contribs = []
    total = 0.0
    for name, leaf in design.leaves():
        g = leaf.grad
        elasticity = g * leaf.data / fval         # unit-free relative sensitivity
        contribs.append(Contribution(name, DOMAIN_OF[name], g, elasticity, 0.0))
        total += abs(elasticity)

    total = total if total > 0 else 1.0
    for c in contribs:
        c.share = abs(c.elasticity) / total

    domain_share = {MATERIAL: 0.0, LAYOUT: 0.0}
    for c in contribs:
        domain_share[c.domain] += c.share

    contribs.sort(key=lambda c: abs(c.elasticity), reverse=True)
    return contribs, domain_share


def diagnose(ai_design, failure_mode: str = None) -> Diagnosis:
    """
    Run the full forward+backward diagnosis.

    ai_design   : a Design, a {knob: value} dict, or a raw vector from the
                  agentic chip-design AI (see Design.from_ai_weights).
    failure_mode: which failure to attribute. If None, the worst (most-failed,
                  else least-margin) predicted mode is selected automatically.
    """
    design = ai_design if isinstance(ai_design, Design) else Design.from_ai_weights(ai_design)

    metrics = fail.evaluate(design)
    if failure_mode is None:
        failure_mode = max(metrics, key=lambda k: metrics[k].margin())
    metric = metrics[failure_mode]

    contribs, domain_share = _attribute(design, metric)
    verdict = MATERIAL if domain_share[MATERIAL] >= domain_share[LAYOUT] else LAYOUT
    confidence = domain_share[verdict]

    return Diagnosis(
        failure_mode=failure_mode,
        failure_value=metric.value.data,
        failed=metric.failed(),
        margin=metric.margin(),
        verdict=verdict,
        confidence=confidence,
        domain_share=domain_share,
        contributions=contribs,
        path=CAUSAL_PATH.get(failure_mode, ""),
    )


def predict(ai_design) -> dict:
    """Forward-only: predict every failure mode (the marker placement)."""
    design = ai_design if isinstance(ai_design, Design) else Design.from_ai_weights(ai_design)
    return fail.evaluate(design)


# ---------------------------------------------------------------- reporting
def format_prediction(metrics: dict) -> str:
    lines = ["FORWARD PREDICTION - failure-mode screen", "-" * 56]
    lines.append(f"{'mode':<18}{'value':>14}{'threshold':>12}  status")
    for name, m in metrics.items():
        status = "FAIL" if m.failed() else "ok"
        lines.append(f"{name:<18}{m.value.data:>14.4g}{m.threshold:>12.4g}  {status}")
    return "\n".join(lines)


def format_diagnosis(dx: Diagnosis) -> str:
    ms = dx.domain_share[MATERIAL] * 100
    ls = dx.domain_share[LAYOUT] * 100
    lines = []
    lines.append("=" * 60)
    lines.append("BACKWARD DIAGNOSIS - physics-informed neural marker")
    lines.append("=" * 60)
    state = "FAILED" if dx.failed else "within spec"
    lines.append(f"Failure mode  : {dx.failure_mode}  ({state}, severity {dx.margin:+.2%})")
    lines.append(f"Causal path   : {dx.path}")
    lines.append("")
    lines.append(f"Root-cause domain split:")
    lines.append(f"   MATERIAL/PROCESS : {ms:6.1f}%")
    lines.append(f"   TOPOLOGY/LAYOUT  : {ls:6.1f}%")
    lines.append("")
    lines.append(f">>> VERDICT: {dx.verdict} issue   (confidence {dx.confidence:.0%})")
    lines.append("")
    lines.append("Top contributing knobs (|elasticity| = relative sensitivity):")
    lines.append(f"   {'knob':<16}{'domain':<18}{'elasticity':>12}{'share':>9}")
    for c in dx.top(6):
        lines.append(f"   {c.leaf:<16}{c.domain:<18}{c.elasticity:>12.3f}{c.share:>8.1%}")
    return "\n".join(lines)
