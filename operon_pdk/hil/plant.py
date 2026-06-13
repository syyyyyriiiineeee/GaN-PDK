"""
operon_pdk.hil.plant — switched state-space model of one GaN conversion cell.

This is the *plant* a hardware-in-the-loop (HIL) rig runs in real time so a
controller can be tested before silicon. Unlike the averaged model used for
control design (spec 1.2, x' = A(D)x + B(D)u), an HIL plant runs the **switched**
model: every fixed timestep it reads the gate signal and integrates the ON or
OFF dynamics. That is what reproduces real ripple, dead-time and switching
transients.

Reference topology: synchronous buck cell, state x = [i_L, v_C].
  high-side conducting (gate=1):  L di/dt = Vin - vC - i*(R_L + Ron_hs)
                                  C dvC/dt = i - vC/R_load
  low-side  conducting (gate=0):  L di/dt =     - vC - i*(R_L + Ron_ls)
                                  C dvC/dt = i - vC/R_load

Forward-Euler discretization is used because it maps to one multiply-accumulate
per state per FPGA clock (see hil/hdl.py). Pure Python, 2 states, no numpy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CellParams:
    """Passive + operating parameters of one buck conversion cell."""
    L: float = 2.2e-6        # H, output inductor
    C: float = 47e-6         # F, output capacitor
    R_load: float = 1.0      # Ohm, load
    R_L: float = 5e-3        # Ohm, inductor ESR
    V_in: float = 48.0       # V, input bus
    f_sw: float = 1.0e6      # Hz, switching frequency
    V_ref: float = 12.0      # V, regulation target (=> nominal duty 0.25)


def continuous_on(p: CellParams, Ron_hs: float):
    """Continuous (A, B) while the high-side switch conducts."""
    R = p.R_L + Ron_hs
    A = ((-R / p.L, -1.0 / p.L),
         (1.0 / p.C, -1.0 / (p.C * p.R_load)))
    B = (1.0 / p.L, 0.0)        # multiplies V_in
    return A, B


def continuous_off(p: CellParams, Ron_ls: float):
    """Continuous (A, B) while the low-side (sync) switch conducts."""
    R = p.R_L + Ron_ls
    A = ((-R / p.L, -1.0 / p.L),
         (1.0 / p.C, -1.0 / (p.C * p.R_load)))
    B = (0.0, 0.0)             # input disconnected during freewheel
    return A, B


def averaged(p: CellParams, duty: float, Ron: float):
    """
    Duty-averaged (A, B) for control design / discretization reference
    (spec 1.2). Returned A is 2x2 tuple, B is length-2 tuple multiplying V_in.
    """
    A_on, B_on = continuous_on(p, Ron)
    A_off, B_off = continuous_off(p, Ron)
    A = tuple(
        tuple(duty * A_on[i][j] + (1 - duty) * A_off[i][j] for j in range(2))
        for i in range(2)
    )
    B = tuple(duty * B_on[i] + (1 - duty) * B_off[i] for i in range(2))
    return A, B


def euler_step(x, A, B, u, Ts):
    """
    One forward-Euler step of x' = A x + B u.  x = [i_L, v_C].

        x[n+1] = x[n] + Ts*(A x[n] + B u)

    This is the exact arithmetic the FPGA datapath performs each clock.
    """
    iL, vC = x
    diL = A[0][0] * iL + A[0][1] * vC + B[0] * u
    dvC = A[1][0] * iL + A[1][1] * vC + B[1] * u
    return (iL + Ts * diL, vC + Ts * dvC)


def discrete_coeffs(A, B, Ts):
    """
    Forward-Euler discrete coefficients baked into the FPGA:
        A_d = I + A*Ts ,  B_d = B*Ts
    Returned as (A_d 2x2 tuple, B_d length-2 tuple).
    """
    A_d = ((1.0 + A[0][0] * Ts, A[0][1] * Ts),
           (A[1][0] * Ts, 1.0 + A[1][1] * Ts))
    B_d = (B[0] * Ts, B[1] * Ts)
    return A_d, B_d


def nominal_duty(p: CellParams) -> float:
    """Open-loop duty that targets V_ref (ideal buck M(D)=D)."""
    return p.V_ref / p.V_in
