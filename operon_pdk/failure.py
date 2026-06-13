"""
operon_pdk.failure — failure-mode layer.

Each failure metric is a differentiable function of the Design leaves and, by
construction, mixes the two domains so attribution is non-trivial:

  * breakdown        V_stress (layout: v_in, L_par, i_out, f_sw)
                     vs V_breakdown (material: geometry + dislocations)
  * overtemp         P_loss split into conduction (R_on, material) and
                     switching (f_sw/v_in/i_out, layout), x R_th (layout)
  * current_collapse D_it (process) and n_s (material), gated by V_DS (layout)
  * gate_leakage     barrier thickness (material) and drain-gate bias (layout)
  * vth_shift_10yr   trap density (process) x stress voltage/temperature (both)

Implements spec sections 1.4, 2.1, 2.4, 5.3. Returns FailureMetric objects
carrying the value, a "bad above/below" threshold, and a human description so
the diagnostic engine knows what counts as a fault.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import constants as C
from . import autograd as ag
from . import material as mat
from . import process as proc
from . import device as dev

# --- tunable failure coefficients ---
E_CRIT_GAN = 3.3e6          # V/cm, critical field
FIELD_PLATE_FACTOR = 5.0    # effective L_GD / L_g multiplier from field plate
BD_DISL_DERATE = 5.0e-11    # breakdown derating per cm^-2 of dislocations
T_SW = 5.0e-9              # s, switching transition time
V_KINK = 10.0             # V, current-collapse onset
A_TRAP = 7.0e-21          # cm^2, effective trap capture area (calibration)
A_FN = 1.0e-3             # gate-leakage prefactor
B_FN0 = 200.0             # gate-leakage Fowler-Nordheim slope at d=20nm
LIFETIME_S = 10.0 * 365.25 * 24 * 3600.0   # 10 years in seconds
AGING_N = 0.25
AGING_EA = 0.5            # eV
AGING_BETA = 1.0
ALPHA0 = 6.0e-3          # aging prefactor, calibrated to ~0.2 V at nominal
D_IT_NOMINAL = 1.6e11    # cm^-2 eV^-1, nominal post-passivation trap density


@dataclass
class FailureMetric:
    name: str
    value: ag.Value
    threshold: float
    worse: str          # 'high' => bad when value > threshold; 'low' => bad when value < threshold
    unit: str
    desc: str

    def margin(self) -> float:
        """Signed severity in (-inf, +inf): >0 means the metric is in failure."""
        v = self.value.data
        if self.worse == "high":
            return (v - self.threshold) / abs(self.threshold)
        return (self.threshold - v) / abs(self.threshold)

    def failed(self) -> bool:
        return self.margin() > 0.0


# ---------------------------------------------------------------- intermediates
def _device_params(d):
    """Run process->material->device on the design leaves; return dict of Values."""
    rho_disl = proc.dislocation_density(d["v_iii_ratio"])
    D_it = proc.interface_trap_density(d["p_rf"], d["t_etch"], d["eta_passivation"])
    rho_c = proc.contact_resistance(d["t_anneal"])
    n_s_m2 = mat.sheet_charge_2deg(d["x"], d["d_algan"])
    n_s_cm2 = mat.to_cm2(n_s_m2)
    Vth = mat.threshold_voltage(d["x"], d["d_algan"], n_s_m2)
    mu = mat.mobility_2deg(300.0, rho_disl, D_it)
    Ron = dev.r_on(n_s_cm2, mu, rho_c, d["W_mm"], d["L_um"])
    return {
        "rho_disl": rho_disl, "D_it": D_it, "rho_c": rho_c,
        "n_s_cm2": n_s_cm2, "V_th": Vth, "mu": mu, "R_on": Ron,
    }


def _losses(d, p):
    """Conduction + switching loss and efficiency (spec 2.1)."""
    # conduction loss: material-dominated (R_on), driven by layout current
    P_cond = (d["i_out"] ** 2) * p["R_on"]
    # switching loss: layout/operating-dominated (spec 1.4)
    P_sw = 0.5 * d["v_in"] * d["i_out"] * T_SW * d["f_sw"]
    P_loss = P_cond + P_sw
    M = d["duty"] * d["n_xfmr"]                 # dual active bridge ratio
    P_out = (M * d["v_in"]) * d["i_out"]
    eff = P_out / (P_out + P_loss)
    return {"P_cond": P_cond, "P_sw": P_sw, "P_loss": P_loss, "eff": eff}


def _v_stress(d):
    """Peak device voltage = bus + parasitic overshoot (spec 1.4 + 9)."""
    di_dt = d["i_out"] / T_SW
    overshoot = d["L_par"] * di_dt
    return d["v_in"] + overshoot


def _v_breakdown(d, p):
    """Lateral breakdown voltage; derated by dislocation density (material)."""
    L_gd_cm = d["L_um"] * 1e-4 * FIELD_PLATE_FACTOR
    derate = 1.0 - BD_DISL_DERATE * p["rho_disl"]
    return E_CRIT_GAN * L_gd_cm * derate


# ---------------------------------------------------------------- failure modes
def evaluate(d) -> dict:
    """
    Evaluate all failure modes for a Design `d`. Returns {name: FailureMetric}.
    Each metric is a live autograd.Value, ready for backward attribution.
    """
    p = _device_params(d)
    L = _losses(d, p)

    # 1) breakdown / overvoltage  -------------------------------------
    V_stress = _v_stress(d)
    V_bd = _v_breakdown(d, p)
    overstress = V_stress / V_bd          # >1 => breakdown

    # 2) thermal / overtemp  ------------------------------------------
    T_j = 300.0 + L["P_loss"] * d["R_th"]   # K
    overtemp = T_j / C.T_MAX_GAN            # >1 => over junction limit

    # 3) current collapse (spec 5.3)  ---------------------------------
    cc = p["D_it"] * A_TRAP * (d["v_in"] - V_KINK) / (p["n_s_cm2"] * C.q)

    # 4) gate leakage (Fowler-Nordheim, spec 5.3)  --------------------
    B_fn = B_FN0 * (d["d_algan"] / 20e-9)
    I_g = A_FN * ag.exp(-B_fn / (d["v_in"] - p["V_th"]))

    # 5) Vth shift over 10 yr (spec 5.3)  -----------------------------
    alpha = ALPHA0 * (p["D_it"] / D_IT_NOMINAL)
    accel_T = ag.exp(-AGING_EA / (C.kB_eV * T_j))   # T_j stays differentiable
    dVth = (alpha * (LIFETIME_S ** AGING_N) * accel_T
            * (V_stress / C.V_REF) ** AGING_BETA)

    return {
        "breakdown": FailureMetric(
            "breakdown", overstress, 1.0, "high", "ratio",
            "V_stress / V_breakdown (overvoltage / dielectric breakdown)"),
        "overtemp": FailureMetric(
            "overtemp", overtemp, 1.0, "high", "ratio",
            "T_junction / T_max (self-heating / thermal runaway)"),
        "current_collapse": FailureMetric(
            "current_collapse", cc, 0.10, "high", "fraction",
            "dynamic R_on increase / current collapse (trap-driven)"),
        "gate_leakage": FailureMetric(
            "gate_leakage", I_g, 1.0e-4, "high", "A",
            "gate leakage current (Fowler-Nordheim through barrier)"),
        "vth_shift_10yr": FailureMetric(
            "vth_shift_10yr", dVth, 0.5, "high", "V",
            "threshold-voltage drift over 10-year datacenter lifetime"),
        "efficiency": FailureMetric(
            "efficiency", L["eff"], 0.95, "low", "fraction",
            "conversion efficiency (target >= 95%)"),
    }
