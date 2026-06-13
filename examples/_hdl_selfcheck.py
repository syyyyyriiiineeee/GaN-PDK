"""Self-check: integer RTL twin vs float reference + vs the golden emulator."""
import os, sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from operon_pdk.hil import CellParams, GanCellEmulator, ThermalParams, size_datapath
from operon_pdk.hil.plant import nominal_duty, continuous_on, continuous_off, euler_step
from operon_pdk.hil import hdl


def pwm_gates(cell, Ts, n, duty):
    period = 1.0 / cell.f_sw
    t = 0.0
    out = []
    for _ in range(n):
        phase = (t % period) / period
        out.append(1 if phase < duty else 0)
        t += Ts
    return out


def float_affine_ref(dp, cell, Ts, thermal, gates):
    """Float datapath using the SAME affine R_on(T) the RTL bakes (isolates
    quantization error from linearization error)."""
    R0 = dp.f["R_ON0"]; slope = dp.f["R_ON_SLOPE"]; Tamb = dp.f["T_amb"]
    Ksw = dp.f["K_SW"]; Kt1 = dp.f["K_TH1"]; Kt2 = dp.f["K_TH2"]
    iL = vC = 0.0
    T = Tamb
    last = None
    for g in gates:
        Ron = R0 + slope * (T - Tamb)
        if g:
            A, B = continuous_on(cell, Ron); u = cell.V_in
        else:
            A, B = continuous_off(cell, Ron); u = 0.0
        iL, vC = euler_step((iL, vC), A, B, u, Ts)
        P = iL * iL * Ron + Ksw * abs(iL)
        T = T + Kt1 * P - Kt2 * (T - Tamb)
    return iL, vC, T, R0 + slope * (T - Tamb)


def main():
    cell = CellParams(V_in=48.0, V_ref=12.0, f_sw=1.0e6, R_load=1.0)
    Ts = 10e-9
    sizing = size_datapath(i_max=80.0, v_max=64.0)
    thermal = ThermalParams()
    duty = nominal_duty(cell)

    for label, design in [("HEALTHY", {}),
                          ("DEGRADED", {"p_rf": 180.0, "t_etch": 90.0,
                                        "eta_passivation": 0.35,
                                        "v_iii_ratio": 2400.0})]:
        dp = hdl._build_constants(cell, Ts, sizing.state, sizing.coeff,
                                  design=design, thermal=thermal)
        n = 200000
        gates = pwm_gates(cell, Ts, n, duty)

        (iL_i, vC_i, T_i, R_i) = hdl.simulate_fixed(dp, gates)
        iL_f, vC_f, T_f, R_f = float_affine_ref(dp, cell, Ts, thermal, gates)

        # golden emulator (nonlinear R_on(T)) over the same gate pattern
        emu = GanCellEmulator(cell=cell, design=design, thermal=thermal)
        for g in gates:
            emu.step(g, Ts)
        iL_g, vC_g = emu.x
        T_g, R_g = emu.T, emu.r_on_dynamic(emu.T)

        print(f"\n--- {label}  (cc={dp.f['cc']:.4g}, "
              f"R_ON0={dp.f['R_ON0']*1e3:.3f} mOhm, "
              f"slope={dp.f['R_ON_SLOPE']*1e6:.3f} uOhm/K) ---")
        print(f"  {'':14} {'i_L (A)':>12} {'v_C (V)':>12} {'T (C)':>10} {'R_on(mO)':>10}")
        print(f"  {'int RTL twin':14} {iL_i:12.5f} {vC_i:12.5f} {T_i-273.15:10.4f} {R_i*1e3:10.4f}")
        print(f"  {'float affine':14} {iL_f:12.5f} {vC_f:12.5f} {T_f-273.15:10.4f} {R_f*1e3:10.4f}")
        print(f"  {'golden emu':14} {iL_g:12.5f} {vC_g:12.5f} {T_g-273.15:10.4f} {R_g*1e3:10.4f}")
        # quantization error (twin vs float-affine) should be tiny
        qv = abs(vC_i - vC_f)
        qt = abs(T_i - T_f)
        print(f"  quantization err (twin vs float-affine):  "
              f"dv_C={qv*1e3:.4f} mV   dT={qt*1e3:.4f} mK")
        # linearization error (float-affine vs golden nonlinear emulator)
        lr = abs(R_f - R_g)
        print(f"  linearization err (affine vs golden R_on): {lr*1e6:.3f} uOhm")


if __name__ == "__main__":
    main()
