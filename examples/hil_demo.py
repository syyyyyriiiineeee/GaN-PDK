"""
hil_demo.py - real-time HIL emulation of a GaN buck cell + FPGA artefact gen.

Shows the point of the HIL rig: the same digital PI controller is run against
two emulated plants that differ only in their *device physics* -

  A) a HEALTHY GaN cell (nominal process), and
  B) a DEGRADED cell from an over-etched gate (high RF power + poor passivation)
     -> high trap density -> current collapse inflates dynamic R_on.

The controller is identical; the emulator exposes how the bad device shows up as
worse regulation, bigger ripple and a hotter junction - exactly what you want to
catch before taping out. Then it emits the synthesizable Verilog plant and the
fixed-point sizing report.

    python examples\\hil_demo.py
"""

import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from operon_pdk.hil import (
    CellParams, GanCellEmulator, DigitalPI, ThermalParams, run_closed_loop,
    size_datapath, fixedpoint_report, write_verilog, QFormat,
)


def run_case(title, design):
    cell = CellParams(V_in=48.0, V_ref=12.0, f_sw=1.0e6, R_load=1.0)
    emu = GanCellEmulator(cell=cell, design=design, thermal=ThermalParams())
    ctrl = DigitalPI(kp=0.02, ki=400.0, v_ref=cell.V_ref)
    Ts = 5e-9                      # 5 ns step (200 MHz-class real-time)
    trace, m = run_closed_loop(emu, ctrl, t_end=3e-3, Ts=Ts, ctrl_div=40)

    print(f"\n--- {title} ---")
    print(f"  static R_on @300K     : {emu.r_on(300.0)*1e3:8.2f} mOhm")
    print(f"  current-collapse mult : {m['cc_multiplier']:8.3f} x")
    print(f"  V_out (avg)           : {m['v_out_avg']:8.3f} V   (target 12.000)")
    print(f"  regulation error      : {m['v_err']*1e3:8.2f} mV")
    print(f"  output ripple (pp)    : {m['v_ripple_pp']*1e3:8.2f} mV")
    print(f"  junction T (final)    : {m['T_final']-273.15:8.2f} C")
    print(f"  R_on hot (final)      : {m['R_on_final']*1e3:8.2f} mOhm")
    return m


def main():
    print("=" * 64)
    print("OPERON HIL - controller validation against the real GaN device")
    print("=" * 64)

    healthy = {}   # nominal Cell
    degraded = {   # over-etched gate -> trap explosion
        "p_rf": 180.0, "t_etch": 90.0, "eta_passivation": 0.35,
        "v_iii_ratio": 2400.0,
    }

    mh = run_case("A) HEALTHY GaN cell", healthy)
    md = run_case("B) DEGRADED GaN cell (over-etched gate)", degraded)

    print("\n" + "=" * 64)
    print("HIL VERDICT")
    print("=" * 64)
    dvr = (md["v_ripple_pp"] - mh["v_ripple_pp"]) * 1e3
    dT = md["T_final"] - mh["T_final"]
    print(f"  Same controller, degraded device:")
    print(f"    + {dvr:.1f} mV extra ripple,  + {dT:.1f} K hotter,  "
          f"R_on {md['R_on_final']/mh['R_on_final']:.2f}x higher")
    print("  -> the over-etch (a MATERIAL/PROCESS fault) is observable in the")
    print("     closed loop. Pair with operon_pdk.diagnose() for root cause.")

    # ---- emit FPGA artefacts ----
    print("\n" + "=" * 64)
    print("FPGA ARTEFACTS")
    print("=" * 64)
    sizing = size_datapath(i_max=80.0, v_max=64.0)
    print(fixedpoint_report(sizing))

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")
    os.makedirs(out_dir, exist_ok=True)
    cell = CellParams(V_in=48.0, V_ref=12.0, f_sw=1.0e6, R_load=1.0)

    # Bake the *degraded* device into the FPGA: its R_on(T) + trap-driven
    # current-collapse is fit into the on-chip electro-thermal feedback, so the
    # emulated plant droops/heats like the real bad die (regenerate per DUT).
    vpath = os.path.join(out_dir, "gan_cell_plant.v")
    write_verilog(vpath, cell, Ts=10e-9, state_q=sizing.state,
                  coeff_q=sizing.coeff, design=degraded)
    print(f"\n  wrote synthesizable Verilog -> {os.path.relpath(vpath)}")
    print("  (drive with a 100 MHz clk for real-time 1:1 emulation)")
    print("  v0.2: on-chip R_on(T) + dynamic-R_on + self-heating feedback")


if __name__ == "__main__":
    main()
