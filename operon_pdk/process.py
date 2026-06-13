"""
operon_pdk.process — Process Flow Layer (spec section 4) and the Process->Material
bridge sensitivities (spec section 5.1).

These functions turn process knobs (V/III ratio, etch RF power/time, anneal
temperature, passivation efficiency) into the material modifications that the
device and failure layers consume: dislocation density rho_disl, interface trap
density D_it, and ohmic contact resistance rho_c.

The coefficients here are the *bridge sensitivities* — literature-curated for
v0.1, to be replaced by learned edge weights in v0.2 (see PNN doc section 8).
Every function is differentiable, so d(D_it)/d(P_RF), d(rho_disl)/d(V/III), etc.
fall straight out of the backward pass.
"""

from __future__ import annotations

from . import constants as C
from . import autograd as ag

# --- tunable bridge coefficients (literature-curated, v0.1) ---
V_III_OPT = 1500.0          # optimal V/III ratio (MOCVD)
RHO_DISL_FLOOR = 1.0e8      # cm^-2, best-case dislocation density
K_VIII = 4.0e2             # rho_disl sensitivity to (V/III - opt)^2

D_IT_FLOOR = 5.0e11        # cm^-2 eV^-1, intrinsic interface trap density
K_ETCH = 3.0e6             # etch-damage trap-generation coefficient
ETCH_BETA = 1.5            # P_RF exponent for Cl-based chemistry (spec 4.2)

RHO_C_REF = 1.0e-6         # Ohm*cm^2, contact resistance at 850 C anneal
T_ANNEAL_REF = 850.0 + 273.15  # K
ANNEAL_EA = 0.6            # eV, effective activation for contact formation


# ---------------------------------------------------------------- 4.1
def dislocation_density(v_iii_ratio, temp_uniformity=1.0):
    """
    Dislocation density from MOCVD growth (spec 4.1) [cm^-2].

        rho_disl = floor + K*(V/III - V/III_opt)^2 / temp_uniformity

    temp_uniformity in (0,1], 1.0 = perfectly uniform wafer.
    """
    mis = v_iii_ratio - V_III_OPT
    return RHO_DISL_FLOOR + K_VIII * (mis * mis) / temp_uniformity


# ---------------------------------------------------------------- 4.2 + 4.5
def interface_trap_density(p_rf, t_etch, eta_passivation=0.7):
    """
    Interface trap density after gate-recess etch and passivation
    (spec 4.2 + 4.5) [cm^-2 eV^-1].

        D_it_raw = D_it_floor + K_etch * P_RF^beta * t_etch
        D_it     = D_it_raw * (1 - eta_passivation)

    p_rf in W, t_etch in s. eta_passivation in [0,1).
    """
    raw = D_IT_FLOOR + K_ETCH * (p_rf ** ETCH_BETA) * t_etch
    return raw * (1.0 - eta_passivation)


# ---------------------------------------------------------------- 4.4
def contact_resistance(t_anneal):
    """
    Ohmic contact resistance vs anneal temperature (spec 4.4) [Ohm*cm^2].

    Arrhenius-style improvement with temperature, normalised so that the
    850 C reference anneal reproduces rho_c ~ 1e-6 Ohm*cm^2.
    """
    # rho_c falls as anneal temperature rises toward/above the reference.
    accel = ag.exp(-ANNEAL_EA / C.kB_eV * (1.0 / t_anneal - 1.0 / T_ANNEAL_REF))
    return RHO_C_REF / accel


# ---------------------------------------------------------------- 5.1
def process_to_material(proc):
    """
    Evaluate the full Process->Material bridge (spec 5.1).

    `proc` is a dict-like with keys: v_iii_ratio, p_rf, t_etch, t_anneal,
    eta_passivation, temp_uniformity. Returns dict of material modifications.
    """
    rho_disl = dislocation_density(
        proc["v_iii_ratio"], proc.get("temp_uniformity", 1.0)
    )
    D_it = interface_trap_density(
        proc["p_rf"], proc["t_etch"], proc.get("eta_passivation", 0.7)
    )
    rho_c = contact_resistance(proc["t_anneal"])
    return {"rho_disl": rho_disl, "D_it": D_it, "rho_c": rho_c}
