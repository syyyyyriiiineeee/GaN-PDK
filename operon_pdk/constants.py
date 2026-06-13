"""
operon_pdk.constants — physical constants and GaN/AlGaN material parameters.

All values SI unless noted. Sources: Ambacher 2000 (polarization), standard
III-nitride references. These are the fixed coefficients of the v0.1 classical
physics; only the literature-uncertain *bridge sensitivities* (see process.py)
are treated as tunable in later versions.
"""

# --- universal constants ---
q = 1.602176634e-19        # C, elementary charge
eps0 = 8.8541878128e-12    # F/m, vacuum permittivity
kB = 1.380649e-23          # J/K, Boltzmann
kB_eV = 8.617333262e-5     # eV/K
hbar = 1.054571817e-34     # J*s

# --- AlGaN / GaN material constants ---
EPS_GAN = 8.9              # relative permittivity, GaN
EPS_ALGAN = 9.5            # relative permittivity, AlGaN (~x=0.25)
EG_GAN = 3.42              # eV, GaN bandgap
EG_ALN = 6.13             # eV, AlN bandgap
BOWING_B = 1.0            # eV, AlGaN bandgap bowing parameter (spec 3.3)

# lattice constants (a, m)
A_GAN = 3.189e-10
A_ALN = 3.112e-10

# spontaneous polarization endpoints (C/m^2), Ambacher 2000
PSP_GAN = -0.034
PSP_ALN = -0.090

# piezo / elastic (effective, lumped for the analytic 3.1 model, C/m^2 & GPa)
E31_GAN = -0.49
E33_GAN = 0.73
C13_GAN = 103.0
C33_GAN = 405.0

PHI_B = 1.3               # eV, Schottky barrier height (gate metal on AlGaN)
T_MAX_GAN = 175.0 + 273.15  # K, junction temperature ceiling (spec 2.4)

# --- reference operating point (used to normalise stress acceleration) ---
V_REF = 100.0            # V, reference voltage for reliability acceleration
T_REF = 300.0           # K

# mobility model (spec 3.5)
MU_300_MAX = 2000.0      # cm^2/Vs, intrinsic 2DEG mobility ceiling at 300 K
MU_TEMP_ALPHA = 1.5      # mu(T) = mu_300 * (T/300)^(-alpha)
