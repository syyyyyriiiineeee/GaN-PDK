"""
diagnose_demo.py — end-to-end demo of the Operon PDK diagnostic.

Simulates three designs emitted by the agentic chip-design AI:

  1. A known-good Cell (baseline).
  2. A design that fails because of a TOPOLOGY/LAYOUT mistake (the AI picked a
     loop with huge parasitic inductance + aggressive switching -> overvoltage).
  3. A design that fails because of a MATERIAL/PROCESS mistake (the AI specified
     an over-aggressive gate etch -> high trap density -> current collapse).

For each, the demo runs the forward failure screen, then the backward neural
marker, and prints which domain the engine blames. Run:

    python examples/diagnose_demo.py
"""

import os
import sys

# render unicode cleanly even on a cp1252 Windows console
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# allow running from anywhere without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from operon_pdk import diagnose, predict, format_diagnosis, format_prediction, Design


def run(title, ai_output, forced_mode=None):
    print("\n" + "#" * 64)
    print("# " + title)
    print("#" * 64)
    design = Design.from_ai_weights(ai_output)
    metrics = predict(design)
    print(format_prediction(metrics))
    print()
    dx = diagnose(design, failure_mode=forced_mode)
    print(format_diagnosis(dx))
    return dx


def main():
    # 1) baseline healthy design - defaults from NOMINAL
    run("DESIGN 1 - baseline healthy Cell", {})

    # 2) layout fault: oversized commutation loop + fast, hard switching at high
    #    bus voltage. The breakdown mode should fire and blame TOPOLOGY/LAYOUT.
    layout_fault = {
        "v_in": 110.0,      # pushed bus voltage way up
        "L_par": 1.2e-8,    # 12 nH loop inductance (bad layout)
        "f_sw": 2.0e6,      # aggressive switching
        "i_out": 45.0,
    }
    run("DESIGN 2 - agentic AI made a TOPOLOGY/LAYOUT mistake",
        layout_fault, forced_mode="breakdown")

    # 3) material/process fault: over-etched gate recess (high RF power, long
    #    time) + poor passivation -> trap explosion -> current collapse.
    material_fault = {
        "p_rf": 180.0,          # very high etch RF power
        "t_etch": 90.0,         # long over-etch
        "eta_passivation": 0.35,  # poor passivation
        "v_iii_ratio": 2400.0,  # off-optimal growth -> dislocations
    }
    run("DESIGN 3 - agentic AI made a MATERIAL/PROCESS mistake",
        material_fault, forced_mode="current_collapse")

    # 4) auto mode: let the engine pick the worst failure itself
    run("DESIGN 4 - auto-detect worst failure (mixed bad design)",
        {"v_in": 120.0, "L_par": 1.5e-8, "p_rf": 160.0, "eta_passivation": 0.4})


if __name__ == "__main__":
    main()
