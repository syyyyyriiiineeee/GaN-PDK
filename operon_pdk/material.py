"""
operon_pdk.material — Material Stack Layer (PDK spec section 3).

Differentiable implementations of the AlGaN/GaN heterostructure physics:
polarization charge, 2DEG density, band offset, threshold voltage and 2DEG
mobility. Every function accepts plain floats or autograd.Value and returns the
same type, so the whole chain stays differentiable for backward attribution.

Conventions: SI internally (charge C/m^2, length m, density m^-2). n_s is
returned in m^-2; helper `to_cm2` converts for the failure-mode equations.
"""

from __future__ import annotations

from . import constants as C
from . import autograd as ag


def _abs(v):
    return v.abs() if isinstance(v, ag.Value) else abs(v)


def to_cm2(n_s_m2):
    """Convert an areal density from m^-2 to cm^-2."""
    return n_s_m2 / 1.0e4


# ---------------------------------------------------------------- 3.3
def bandgap_algan(x):
    """E_g(AlGaN) = x*E_g(AlN) + (1-x)*E_g(GaN) - x(1-x)*b   [eV]."""
    return x * C.EG_ALN + (1.0 - x) * C.EG_GAN - x * (1.0 - x) * C.BOWING_B


def band_offset(x):
    """Conduction band offset delta_E_c(x) = 0.7*(Eg_AlGaN - Eg_GaN) [eV]."""
    return 0.7 * (bandgap_algan(x) - C.EG_GAN)


# ---------------------------------------------------------------- 3.1
def spontaneous_polarization_algan(x):
    """P_sp(AlGaN) = -0.090 x - 0.034 (1-x) + 0.021 x (1-x)  [C/m^2]."""
    return -0.090 * x - 0.034 * (1.0 - x) + 0.021 * x * (1.0 - x)


def piezo_polarization(x):
    """Piezoelectric polarization of strained AlGaN on GaN [C/m^2]."""
    a_algan = x * C.A_ALN + (1.0 - x) * C.A_GAN          # Vegard's law
    strain = (C.A_GAN - a_algan) / a_algan                # eps(x)
    piezo_coeff = C.E31_GAN - C.E33_GAN * (C.C13_GAN / C.C33_GAN)
    return 2.0 * strain * piezo_coeff


def polarization_sheet_charge(x):
    """sigma_pol = |dP_sp + P_pz|  [C/m^2]   (spec 3.1)."""
    dpsp = spontaneous_polarization_algan(x) - C.PSP_GAN
    return _abs(dpsp + piezo_polarization(x))


# ---------------------------------------------------------------- 3.2
def sheet_charge_2deg(x, d_algan, E_F=0.1):
    """
    2DEG sheet density n_s [m^-2]  (spec 3.2).

        n_s = sigma_pol/q - (eps*eps0/(q*d)) * (phi_b + E_F - dEc)

    d_algan in metres. E_F (Fermi level above conduction band edge) defaults to
    0.1 eV for the v0.1 analytic model.
    """
    sigma = polarization_sheet_charge(x)
    eps = C.EPS_ALGAN * C.eps0
    depletion = (eps / (C.q * d_algan)) * (C.PHI_B + E_F - band_offset(x))
    return sigma / C.q - depletion


# ---------------------------------------------------------------- 3.4
def threshold_voltage(x, d_algan, n_s=None):
    """
    Threshold voltage from the material stack [V]  (spec 3.4).

        V_th = phi_b - dEc - q*n_s*d/(eps*eps0) - sigma_pol*d/(eps*eps0)

    Negative V_th => depletion-mode (normally-on) HEMT, expected for an
    un-recessed AlGaN/GaN stack.
    """
    if n_s is None:
        n_s = sheet_charge_2deg(x, d_algan)
    eps = C.EPS_ALGAN * C.eps0
    sigma = polarization_sheet_charge(x)
    return (
        C.PHI_B
        - band_offset(x)
        - (C.q * n_s * d_algan) / eps
        - (sigma * d_algan) / eps
    )


# ---------------------------------------------------------------- 3.5
# Per-channel scattering coefficients (Matthiessen). Tunable bridge params.
MU_PHONON_300 = 4000.0     # cm^2/Vs, polar-optical-phonon-limited mobility @300K
C_DISL = 5.0e12            # mu_disl = C_DISL / rho_disl  (rho in cm^-2)
C_IR = 6.0e15             # mu_ir   = C_IR  / D_it       (D_it in cm^-2 eV^-1)


def mobility_2deg(T=300.0, rho_disl=1.0e9, D_it=1.0e12):
    """
    2DEG mobility via Matthiessen's rule (spec 3.5)  [cm^2/Vs].

        1/mu = 1/mu_phonon(T) + 1/mu_disl(rho_disl) + 1/mu_ir(D_it)

    Higher dislocation density or interface trap density lowers mobility, which
    propagates into R_on and conduction loss downstream.
    """
    mu_phonon = MU_PHONON_300 * (T / 300.0) ** (-C.MU_TEMP_ALPHA)
    inv = (1.0 / mu_phonon) + (rho_disl / C_DISL) + (D_it / C_IR)
    return 1.0 / inv


def summary(x=0.25, d_algan=20e-9):
    """Convenience: nominal material-stack readout (plain floats)."""
    n_s = sheet_charge_2deg(x, d_algan)
    return {
        "x": x,
        "d_algan_nm": d_algan * 1e9,
        "sigma_pol_C_per_cm2": polarization_sheet_charge(x) / 1e4,
        "delta_Ec_eV": band_offset(x),
        "n_s_cm2": to_cm2(n_s),
        "V_th_V": threshold_voltage(x, d_algan, n_s),
        "mu_2deg_cm2Vs": mobility_2deg(),
    }
