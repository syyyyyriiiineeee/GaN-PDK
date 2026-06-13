"""
operon_pdk — Operon Technologies Process Design Kit, v0.1 (EDA-facing).

A differentiable, pure-Python implementation of the classical-physics PDK
(operon_pdk_spec_v0.1.md) plus the physics-informed neural marker that diagnoses
whether a failing design from the agentic chip-design AI is a TOPOLOGY/LAYOUT
problem or a MATERIAL/PROCESS problem (operon_pnn_architecture_v0.1.md, sec 3.5).

Quick start
-----------
    from operon_pdk import diagnose, predict, Design

    design = Design.from_ai_weights(ai_output_dict)
    print(predict(design))                 # forward: failure-mode screen
    dx = diagnose(design)                  # backward: root-cause attribution
    print(dx.verdict, dx.confidence)

No third-party dependencies. Runs on CPython 3.8+ stdlib only.
"""

from .design import Design, MATERIAL, LAYOUT, NOMINAL
from .pinn import (
    diagnose,
    predict,
    format_diagnosis,
    format_prediction,
    Diagnosis,
)

__all__ = [
    "Design", "MATERIAL", "LAYOUT", "NOMINAL",
    "diagnose", "predict", "Diagnosis",
    "format_diagnosis", "format_prediction",
]
__version__ = "0.1.0"
