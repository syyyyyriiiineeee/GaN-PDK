"""
operon_pdk.hil.emulator — the real-time GaN cell emulator (golden reference).

Steps the switched plant (plant.py) at a fixed timestep and injects the GaN
device non-idealities that come straight out of the PDK physics for a *specific
design*:

  * R_on(T)            — temperature-dependent on-resistance via 2DEG mobility
                         mu(T) (material.py), recomputed every step.
  * dynamic R_on       — trap-driven current-collapse multiplier from D_it
                         (failure.py), so an over-etched gate shows up as worse
                         loss/regulation here.
  * switching loss     — 0.5*Vds*iL*t_sw per edge, deposited as heat.
  * self-heating       — first-order thermal RC: dT/dt = (P_loss - (T-Tamb)/Rth)/Cth.

Because the plant carries the *diagnosable* device, this emulator is the bridge
between the diagnosis core and controller validation: design a controller that
survives the emulated degraded device, not an ideal switch.

This Python model is the bit-accurate golden reference for the generated Verilog
(hil/hdl.py): same forward-Euler arithmetic, so HDL can be checked against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import plant as P
from .. import material as mat
from .. import process as proc
from .. import device as dev
from .. import failure as fail
from .. import constants as C
from ..design import Design


@dataclass
class ThermalParams:
    T_amb: float = 300.0       # K
    R_th: float = 2.0          # K/W, junction-to-ambient (thermal, not the layout knob)
    C_th: float = 5.0e-4       # J/K, thermal capacitance
    t_sw: float = 5.0e-9       # s, switching transition time


class GanCellEmulator:
    """Fixed-step real-time emulator of one GaN buck cell for a given design."""

    def __init__(self, cell: P.CellParams = None, design=None,
                 thermal: ThermalParams = None):
        self.cell = cell or P.CellParams()
        self.th = thermal or ThermalParams()

        # resolve the design to plain floats and precompute device statics
        d = design if isinstance(design, Design) else Design.from_ai_weights(design or {})
        f = d.as_floats()
        self.f = f
        self.rho_disl = proc.dislocation_density(f["v_iii_ratio"])
        self.D_it = proc.interface_trap_density(f["p_rf"], f["t_etch"], f["eta_passivation"])
        self.rho_c = proc.contact_resistance(f["t_anneal"])
        self.n_s_cm2 = mat.to_cm2(mat.sheet_charge_2deg(f["x"], f["d_algan"]))
        self.W_mm = f["W_mm"]
        self.L_um = f["L_um"]

        # trap-driven dynamic-Ron multiplier (current collapse fraction)
        self.cc = (self.D_it * fail.A_TRAP * (self.cell.V_in - fail.V_KINK)
                   / (self.n_s_cm2 * C.q))

        # state
        self.x = (0.0, 0.0)        # [i_L, v_C]
        self.T = self.th.T_amb     # junction temperature, K
        self._last_gate = 0
        self.t = 0.0

    # -------------------------------------------------------------- device
    def r_on(self, T: float) -> float:
        """Static on-resistance at junction temperature T [Ohm]."""
        mu = mat.mobility_2deg(T, self.rho_disl, self.D_it)
        return dev.r_on(self.n_s_cm2, mu, self.rho_c, self.W_mm, self.L_um)

    def r_on_dynamic(self, T: float) -> float:
        """On-resistance including trap-driven current-collapse inflation."""
        return self.r_on(T) * (1.0 + self.cc)

    # -------------------------------------------------------------- step
    def step(self, gate: int, Ts: float):
        """
        Advance one timestep with the gate command (1=high-side on, 0=low-side).
        Returns a dict snapshot of the cell state.
        """
        Ron = self.r_on_dynamic(self.T)
        if gate:
            A, B = P.continuous_on(self.cell, Ron)
            u = self.cell.V_in
        else:
            A, B = P.continuous_off(self.cell, Ron)
            u = 0.0

        self.x = P.euler_step(self.x, A, B, u, Ts)
        iL, vC = self.x

        # losses -> heat
        P_cond = iL * iL * Ron
        edge = 1 if gate != self._last_gate else 0
        # average switching power = energy per edge * edge rate (2 edges/period)
        P_sw = 0.5 * self.cell.V_in * abs(iL) * self.th.t_sw * self.cell.f_sw
        P_loss = P_cond + P_sw

        # first-order thermal update
        self.T += Ts * (P_loss - (self.T - self.th.T_amb) / self.th.R_th) / self.th.C_th

        self._last_gate = gate
        self.t += Ts
        return {
            "t": self.t, "i_L": iL, "v_C": vC, "T": self.T,
            "R_on": Ron, "P_loss": P_loss, "gate": gate,
        }

    def snapshot(self):
        iL, vC = self.x
        return {"t": self.t, "i_L": iL, "v_C": vC, "T": self.T,
                "R_on": self.r_on_dynamic(self.T), "gate": self._last_gate}


class DigitalPI:
    """
    A digital PI voltage controller with anti-windup, the kind you would
    implement in the FPGA control fabric. Samples v_C, outputs a duty in [0,1].
    """

    def __init__(self, kp=0.02, ki=400.0, v_ref=12.0, d_min=0.02, d_max=0.95):
        self.kp, self.ki = kp, ki
        self.v_ref = v_ref
        self.d_min, self.d_max = d_min, d_max
        self.integ = 0.0

    def update(self, v_meas: float, dt: float) -> float:
        err = self.v_ref - v_meas
        self.integ += err * dt
        duty = self.kp * err + self.ki * self.integ
        # clamp + anti-windup
        if duty > self.d_max:
            duty = self.d_max
            self.integ -= err * dt
        elif duty < self.d_min:
            duty = self.d_min
            self.integ -= err * dt
        return duty


def run_closed_loop(emu: GanCellEmulator, ctrl: DigitalPI,
                    t_end: float, Ts: float, ctrl_div: int = 20):
    """
    Run a closed-loop HIL session: PWM (duty vs sawtooth carrier at f_sw) drives
    the gate; the PI updates every `ctrl_div` timesteps. Returns a downsampled
    trace plus final steady-state metrics.
    """
    n = int(t_end / Ts)
    carrier_period = 1.0 / emu.cell.f_sw
    duty = P.nominal_duty(emu.cell)
    trace = []
    sample_every = max(1, n // 400)

    for k in range(n):
        # digital control update at a slower rate
        if k % ctrl_div == 0:
            duty = ctrl.update(emu.x[1], Ts * ctrl_div)
        # PWM: gate high for the first `duty` fraction of each carrier period
        phase = (emu.t % carrier_period) / carrier_period
        gate = 1 if phase < duty else 0
        s = emu.step(gate, Ts)
        if k % sample_every == 0:
            trace.append(s)

    # steady-state metrics over the last 10% of the run
    tail = trace[int(0.9 * len(trace)):] or trace[-1:]
    vavg = sum(s["v_C"] for s in tail) / len(tail)
    vmax = max(s["v_C"] for s in tail)
    vmin = min(s["v_C"] for s in tail)
    metrics = {
        "v_out_avg": vavg,
        "v_ripple_pp": vmax - vmin,
        "v_err": vavg - ctrl.v_ref,
        "T_final": emu.T,
        "R_on_final": emu.r_on_dynamic(emu.T),
        "cc_multiplier": 1.0 + emu.cc,
    }
    return trace, metrics
