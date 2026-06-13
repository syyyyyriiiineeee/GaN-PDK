"""
spice_buck.py - real SPICE (ngspice via PySpice) simulation of the Operon GaN
buck cell, with visuals. This is the *circuit-level* counterpart to the
state-space HIL emulator: same topology (synchronous buck, L+C+load, two GaN
switches), but solved by an actual SPICE engine instead of forward-Euler.

Produces:
  build/spice/buck_overview.png   - startup + steady-state + di/dt anatomy
  build/spice/buck_health.png     - healthy vs degraded (high R_on) device

    python examples\\spice_buck.py
"""

import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import u_V, u_A, u_Ohm, u_H, u_F, u_us, u_ns, u_s

# ---- cell parameters (match operon_pdk.hil.plant.CellParams) ----
VIN = 48.0
VREF = 12.0
L = 2.2e-6
C = 47e-6
R_LOAD = 1.0
R_ESR_L = 5e-3
F_SW = 1.0e6
DUTY = VREF / VIN          # 0.25 ideal buck M(D)=D
PERIOD = 1.0 / F_SW
DEADTIME = 20e-9


def build_circuit(ron):
    """Synchronous buck cell with two GaN switches modelled as R_on switches."""
    c = Circuit(f"GaN buck cell (Ron={ron*1e3:.1f} mOhm)")
    c.V("in", "vin", c.gnd, VIN @ u_V)

    # gate drives: complementary with dead-time (avoids shoot-through)
    hs_on = DUTY * PERIOD
    c.PulseVoltageSource("ghs", "ghs", c.gnd,
                         initial_value=0 @ u_V, pulsed_value=5 @ u_V,
                         delay_time=0 @ u_s, rise_time=3 @ u_ns, fall_time=3 @ u_ns,
                         pulse_width=hs_on @ u_s, period=PERIOD @ u_s)
    ls_delay = hs_on + DEADTIME
    ls_width = PERIOD - hs_on - 2 * DEADTIME
    c.PulseVoltageSource("gls", "gls", c.gnd,
                         initial_value=0 @ u_V, pulsed_value=5 @ u_V,
                         delay_time=ls_delay @ u_s, rise_time=3 @ u_ns, fall_time=3 @ u_ns,
                         pulse_width=ls_width @ u_s, period=PERIOD @ u_s)

    # GaN switches: voltage-controlled switch with R_on / R_off
    c.model("SWMOD", "SW", ron=ron @ u_Ohm, roff=1e6 @ u_Ohm,
            vt=2.5 @ u_V, vh=0.2 @ u_V)
    c.VoltageControlledSwitch("hs", "vin", "sw", "ghs", c.gnd, model="SWMOD")
    c.VoltageControlledSwitch("ls", "sw", c.gnd, "gls", c.gnd, model="SWMOD")

    # GaN reverse-conduction / dead-time freewheel path (acts like the channel
    # conducting in reverse when both gates are low)
    c.model("DFW", "D", is_=1e-14, n=1, rs=2e-3)
    c.Diode("fw", c.gnd, "sw", model="DFW")

    # power train: switch node -> L (with ESR) -> output cap || load
    c.L("1", "sw", "lx", L @ u_H)
    c.R("Lesr", "lx", "vout", R_ESR_L @ u_Ohm)
    c.C("1", "vout", c.gnd, C @ u_F)
    c.R("load", "vout", c.gnd, R_LOAD @ u_Ohm)
    return c


def run(ron, end=520e-6, step=20e-9):
    c = build_circuit(ron)
    sim = c.simulator(temperature=25, nominal_temperature=25)
    sim.initial_condition(vout=0 @ u_V)           # cold start from 0 V
    an = sim.transient(step_time=step @ u_s, end_time=end @ u_s,
                       use_initial_condition=True)
    t = np.array(an.time)
    return {
        "t": t,
        "vout": np.array(an["vout"]),
        "sw": np.array(an["sw"]),
        "ghs": np.array(an["ghs"]),
        # inductor current = current through the ESR resistor RLesr
        "iL": np.array(an["lx"] - an["vout"]) / R_ESR_L,
    }


def near(t, t0):
    return int(np.argmin(np.abs(t - t0)))


def fig_overview(d):
    t = d["t"]
    tus = t * 1e6
    # steady-state zoom window: ~5 switching cycles near the end
    z0, z1 = 500e-6, 505e-6
    i0, i1 = near(t, z0), near(t, z1)
    sl = slice(i0, i1)
    tz = (t[sl] - z0) * 1e9    # ns within window

    fig, ax = plt.subplots(3, 2, figsize=(14, 9))
    fig.suptitle("Operon GaN buck cell - SPICE (ngspice)   "
                 f"Vin={VIN:g}V -> Vout~{VREF:g}V, D={DUTY:.2f}, fsw={F_SW/1e6:g}MHz",
                 fontsize=13, fontweight="bold")

    # --- column 1: full startup transient ---
    ax[0, 0].plot(tus, d["vout"], color="tab:blue", lw=0.8)
    ax[0, 0].axhline(VREF, color="k", ls="--", lw=0.8, label=f"target {VREF}V")
    ax[0, 0].set_ylabel("V_out (V)"); ax[0, 0].set_title("Startup: output voltage (open loop -> LC ring)")
    ax[0, 0].legend(loc="lower right"); ax[0, 0].grid(alpha=0.3)

    ax[1, 0].plot(tus, d["iL"], color="tab:red", lw=0.6)
    ax[1, 0].set_ylabel("i_L (A)"); ax[1, 0].set_title("Startup: inductor current (inrush + ring)")
    ax[1, 0].grid(alpha=0.3)

    ax[2, 0].plot(tus, d["sw"], color="tab:green", lw=0.4)
    ax[2, 0].set_ylabel("V_sw (V)"); ax[2, 0].set_xlabel("time (us)")
    ax[2, 0].set_title("Switch-node voltage (chopped 0<->Vin)")
    ax[2, 0].grid(alpha=0.3)

    # --- column 2: steady-state zoom (the di/dt anatomy) ---
    ax[0, 1].plot(tz, d["ghs"][sl], color="tab:purple", lw=1.5)
    ax[0, 1].set_ylabel("gate HS (V)"); ax[0, 1].set_title(f"Steady state zoom @ {z0*1e6:.0f} us")
    ax[0, 1].grid(alpha=0.3)

    ax[1, 1].plot(tz, d["sw"][sl], color="tab:green", lw=1.2)
    ax[1, 1].set_ylabel("V_sw (V)"); ax[1, 1].grid(alpha=0.3)
    ax[1, 1].set_title("HS on -> node=Vin ; LS on -> node=0")

    iLz = d["iL"][sl]
    ax[2, 1].plot(tz, iLz, color="tab:red", lw=1.4)
    ax[2, 1].set_ylabel("i_L (A)"); ax[2, 1].set_xlabel("time (ns within window)")
    didt_on = (VIN - VREF) / L / 1e6      # A/us
    didt_off = -VREF / L / 1e6
    ax[2, 1].set_title(f"di/dt: rising {didt_on:+.1f} A/us (HS on),  "
                       f"falling {didt_off:+.1f} A/us (LS on)")
    ax[2, 1].grid(alpha=0.3)
    # annotate the two slopes
    ax[2, 1].annotate("di/dt = (Vin-Vout)/L", xy=(0.15, 0.85), xycoords="axes fraction",
                      color="tab:red", fontsize=9)
    ax[2, 1].annotate("di/dt = -Vout/L", xy=(0.55, 0.25), xycoords="axes fraction",
                      color="tab:red", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def _win(d, z0, z1):
    """Slice a dataset to a time window using its OWN (adaptive) time axis."""
    t = d["t"]
    sl = slice(near(t, z0), near(t, z1))
    return (t[sl] * 1e6, d["vout"][sl], d["iL"][sl])


def fig_health(dh, dd, ron_h, ron_d):
    z0, z1 = 480e-6, 520e-6
    th, vh_t, ih_t = _win(dh, z0, z1)
    td, vd_t, id_t = _win(dd, z0, z1)

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Same controller drive, two devices: healthy vs degraded (high R_on)",
                 fontsize=13, fontweight="bold")

    ax[0].plot(th, vh_t, color="tab:blue", lw=1.0,
               label=f"healthy  Ron={ron_h*1e3:.1f} mOhm")
    ax[0].plot(td, vd_t, color="tab:orange", lw=1.0,
               label=f"degraded Ron={ron_d*1e3:.1f} mOhm")
    vh = vh_t.mean(); vd = vd_t.mean()
    ax[0].axhline(vh, color="tab:blue", ls=":", lw=0.8)
    ax[0].axhline(vd, color="tab:orange", ls=":", lw=0.8)
    ax[0].set_ylabel("V_out (V)")
    ax[0].set_title(f"output droop: healthy avg {vh:.3f} V  vs  degraded avg {vd:.3f} V "
                    f"({(vh-vd)*1e3:+.0f} mV)")
    ax[0].legend(loc="upper right"); ax[0].grid(alpha=0.3)

    ax[1].plot(th, ih_t, color="tab:blue", lw=0.8, label="healthy i_L")
    ax[1].plot(td, id_t, color="tab:orange", lw=0.8, label="degraded i_L")
    ax[1].set_ylabel("i_L (A)"); ax[1].set_xlabel("time (us)")
    ax[1].legend(loc="upper right"); ax[1].grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def power_metrics(d, ron, name):
    """Crude steady-state metrics over the last 5% of the run."""
    t = d["t"]; n = len(t)
    s = slice(int(0.95 * n), n)
    vout = d["vout"][s]; iL = d["iL"][s]
    vavg = vout.mean()
    ripple = vout.max() - vout.min()
    pout = vavg ** 2 / R_LOAD
    pcond = (iL ** 2).mean() * ron       # conduction loss in the conducting switch
    print(f"  {name:9}: Vout_avg={vavg:6.3f} V  ripple_pp={ripple*1e3:6.1f} mV  "
          f"iL_avg={iL.mean():5.2f} A  P_out={pout:5.1f} W  P_cond~{pcond:4.2f} W")
    return vavg


def main():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "build", "spice")
    os.makedirs(out, exist_ok=True)

    ron_h = 0.0218     # healthy hot R_on (from emulator)
    ron_d = 0.0311     # degraded hot R_on (over-etched gate)

    print("=" * 64)
    print("SPICE (ngspice) - GaN buck cell")
    print("=" * 64)
    print("Running healthy device ...")
    dh = run(ron_h)
    print("Running degraded device ...")
    dd = run(ron_d)

    print("\nSteady-state metrics (last 5% of run):")
    power_metrics(dh, ron_h, "healthy")
    power_metrics(dd, ron_d, "degraded")

    f1 = fig_overview(dh)
    p1 = os.path.join(out, "buck_overview.png")
    f1.savefig(p1, dpi=120); plt.close(f1)

    f2 = fig_health(dh, dd, ron_h, ron_d)
    p2 = os.path.join(out, "buck_health.png")
    f2.savefig(p2, dpi=120); plt.close(f2)

    print(f"\nwrote {os.path.relpath(p1)}")
    print(f"wrote {os.path.relpath(p2)}")


if __name__ == "__main__":
    main()
