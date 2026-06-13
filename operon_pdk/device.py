"""
operon_pdk.device — Material->Device mapping (spec 5.2) and the ASM-HEMT compact
model core (spec section 6).

Turns the 2DEG density / mobility / contact resistance from the material and
process layers into the device parameters an EDA tool consumes: R_on, the
on-state drain current, and the self-heating-coupled junction temperature.
"""

from __future__ import annotations

from . import constants as C
from . import autograd as ag
from . import material as mat


def sheet_resistance(n_s_cm2, mu_cm2Vs):
    """R_sheet = 1/(q * n_s * mu)  [Ohm/sq].  n_s in cm^-2, mu in cm^2/Vs."""
    return 1.0 / (C.q * n_s_cm2 * mu_cm2Vs)


def r_on(n_s_cm2, mu_cm2Vs, rho_c, W_mm=10.0, L_um=0.5, l_contact_um=2.0):
    """
    On-resistance (spec 5.2): channel + 2x ohmic contact.

        R_channel = R_sheet * (L_g / W)
        R_contact = rho_c / (W * l_contact)     (per contact, x2)

    Geometry: W_mm gate width, L_um gate length, l_contact_um contact length.
    """
    R_sh = sheet_resistance(n_s_cm2, mu_cm2Vs)
    # convert geometry to cm for rho_c [Ohm*cm^2]
    W_cm = W_mm * 0.1
    L_cm = L_um * 1e-4
    lc_cm = l_contact_um * 1e-4
    R_channel = R_sh * (L_cm / W_cm)
    R_contact = rho_c / (W_cm * lc_cm)
    return R_channel + 2.0 * R_contact


def thermal_resistance(die_side_mm=10.0, k_sub=130.0, t_sub_um=1000.0):
    """
    Junction-to-case thermal resistance R_th [K/W] (spec 2.4 / 5.2).

    1-D spreading approximation through the Si substrate:
        R_th = t_sub / (k_sub * A_die)
    k_sub ~ 130 W/mK for Si. Used in the self-heating loop below.
    """
    A = (die_side_mm * 1e-3) ** 2          # m^2
    t = t_sub_um * 1e-6                     # m
    return t / (k_sub * A)


def drain_current(Vgs, Vds, Vth, mu_cm2Vs, n_s_cm2,
                  W_mm=10.0, L_um=0.5, lam=0.02, theta=0.1):
    """
    ASM-HEMT on-state drain current (spec section 6), simplified to a single
    self-consistent bias evaluation [A].

        I_D = (W/L) * mu * q * n_s * Vov * V_DS_eff * (1+lam*Vds)
              / (1 + theta*Vov)

    Vov = (Vgs - Vth) overdrive; V_DS_eff = min(Vds, Vov) for saturation.
    Returned in A. Magnitudes are order-of-magnitude for v0.1.
    """
    Vov = Vgs - Vth
    # smooth saturation: V_DS_eff = Vov - 0.5*(Vov - Vds + |Vov-Vds|) ~ min()
    diff = Vov - Vds
    Vds_eff = Vds + 0.5 * (diff - diff.abs() if isinstance(diff, ag.Value) else (diff - abs(diff)))
    W_cm = W_mm * 0.1
    L_cm = L_um * 1e-4
    gain = (W_cm / L_cm) * mu_cm2Vs * C.q * n_s_cm2
    return gain * Vov * Vds_eff * (1.0 + lam * Vds) / (1.0 + theta * Vov)


def junction_temperature(P_diss, R_th, T_amb=300.0):
    """T_chip = T_amb + P_diss * R_th  (spec 6 self-heating)  [K]."""
    return T_amb + P_diss * R_th


def material_to_device(mat_mods, geom, bias, T=300.0):
    """
    Full Material->Device evaluation (spec 5.2).

    mat_mods: {rho_disl, D_it, rho_c} from process layer.
    geom:     {x, d_algan, W_mm, L_um}.
    bias:     {Vgs, Vds}.
    Returns device parameters including R_on, V_th, mu, n_s, I_D.
    """
    x = geom["x"]
    d = geom["d_algan"]
    n_s_m2 = mat.sheet_charge_2deg(x, d)
    n_s_cm2 = mat.to_cm2(n_s_m2)
    Vth = mat.threshold_voltage(x, d, n_s_m2)
    mu = mat.mobility_2deg(T, mat_mods["rho_disl"], mat_mods["D_it"])
    Ron = r_on(n_s_cm2, mu, mat_mods["rho_c"],
               geom.get("W_mm", 10.0), geom.get("L_um", 0.5))
    Id = drain_current(bias["Vgs"], bias["Vds"], Vth, mu, n_s_cm2,
                       geom.get("W_mm", 10.0), geom.get("L_um", 0.5))
    return {
        "n_s_cm2": n_s_cm2,
        "V_th": Vth,
        "mu_eff": mu,
        "R_on": Ron,
        "I_D": Id,
    }
