"""
operon_pdk.hil.hdl — generate synthesizable Verilog for the FPGA HIL plant.

Emits a `gan_cell_plant` module that performs one forward-Euler state update per
clock (state = [i_L, v_C]) using fixed-point coefficients baked from the cell
parameters. At a 100 MHz clock with Ts=10 ns the emulator runs real time 1:1.

The arithmetic mirrors emulator.GanCellEmulator's float path, so that Python
model is the golden reference for this RTL.

v0.2 — electro-thermal feedback on-chip
---------------------------------------
v0.1 baked a *static* R_on into the coefficients. This version closes the same
feedback loop the Python emulator runs, in hardware:

    junction temp T  ──►  R_on(T) = R_ON0 + R_ON_SLOPE*(T - T_amb)   (affine fit,
                          already including the trap-driven current-collapse
                          multiplier (1+cc) from failure.py)
        ▲                         │
        │                         ▼
    self-heating  ◄── P_loss = i_L²·R_on + K_SW·|i_L|   (conduction + switching)
    T += K_TH1·P_loss − K_TH2·(T − T_amb)

R_on enters the plant only through the i_L self-damping term (the i·R_on voltage
drop), so the A-matrix is otherwise gate-independent; only B0 gates the input.
The affine R_on(T) fit is sampled from the emulator at generation time, so the
generated RTL is design-specific (a degraded device bakes its own slope/cc).

Fixed-point note: the electro-thermal path spans amps, volts, ohms, watts and
kelvin, so it uses several Q-formats with explicit realignment shifts. Every
shift below is reproduced bit-for-bit by `simulate_fixed`, which is checked
against the float emulator in tests / the demo self-check.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import plant as P
from .fixedpoint import QFormat


# ----------------------------------------------------------------------------
# Datapath constant builder (shared by the Verilog emitter and the integer twin)
# ----------------------------------------------------------------------------

@dataclass
class _DP:
    """All sized integer constants + Q-formats for the v0.2 datapath."""
    # Q-formats
    state_q: QFormat
    coeff_q: QFormat
    ron_q: QFormat
    temp_q: QFormat
    pow_q: QFormat
    gth_q: QFormat       # thermal gains K_TH1, K_TH2
    slope_q: QFormat     # R_ON_SLOPE
    ksw_q: QFormat       # switching-loss coefficient
    vdrop_fr: int        # frac bits of the (R_on*i_L) voltage-drop intermediate

    # integer constants
    VIN: int
    A00_BASE: int
    A01: int
    A10: int
    A11: int
    B0_ON: int
    K_RON: int
    R_ON0: int
    R_ON_SLOPE: int
    K_SW: int
    K_TH1: int
    K_TH2: int
    T_AMB: int
    # float echoes (for comments / fit transparency)
    f: dict


def _fit_ron_T(cell, design, thermal):
    """Sample r_on_dynamic(T) from the emulator -> affine (R_ON0, slope)."""
    from .emulator import GanCellEmulator, ThermalParams
    th = thermal or ThermalParams()
    emu = GanCellEmulator(cell=cell, design=design, thermal=th)
    T0 = th.T_amb
    T1 = th.T_amb + 50.0
    r0 = emu.r_on_dynamic(T0)
    r1 = emu.r_on_dynamic(T1)
    slope = (r1 - r0) / (T1 - T0)
    return r0, slope, emu.cc, th


def _build_constants(cell: P.CellParams, Ts: float,
                     state_q: QFormat, coeff_q: QFormat,
                     design=None, thermal=None) -> _DP:
    L, Cap, R_load, R_L = cell.L, cell.C, cell.R_load, cell.R_L

    # continuous-time coefficients (R_on-independent parts)
    A00_BASE = 1.0 - Ts * R_L / L          # i_L self term, minus the R_on drop
    A01 = -Ts / L
    A10 = Ts / Cap
    A11 = 1.0 - Ts / (R_load * Cap)
    B0 = Ts / L
    K_RON = Ts / L                          # multiplies the (R_on*i_L) drop

    # device feedback fit (design-specific; includes current-collapse mult)
    r0, slope, cc, th = _fit_ron_T(cell, design, thermal)

    # switching-loss coefficient on |i_L|: 0.5*Vin*t_sw*f_sw  (watts per amp)
    K_SW = 0.5 * cell.V_in * th.t_sw * cell.f_sw
    K_TH1 = Ts / th.C_th                    # K/(W) per step
    K_TH2 = Ts / (th.C_th * th.R_th)        # 1/step

    # Q-formats for the electro-thermal path
    ron_q = QFormat(1, 24)      # ohms: range +-2, res 6e-8
    temp_q = QFormat(9, 20)     # kelvin: range 512, res 1e-6 (fine enough for dT)
    pow_q = QFormat(10, 18)     # watts: range 1024, res 4e-6
    gth_q = QFormat(0, 30)      # tiny thermal gains
    slope_q = QFormat(0, 28)    # dR_on/dT
    ksw_q = QFormat(1, 16)      # ~0.1 W/A
    vdrop_fr = 20               # (R_on*i_L) intermediate, Q?.20 volts

    f = {
        "A00_BASE": A00_BASE, "A01": A01, "A10": A10, "A11": A11, "B0": B0,
        "K_RON": K_RON, "R_ON0": r0, "R_ON_SLOPE": slope, "cc": cc,
        "K_SW": K_SW, "K_TH1": K_TH1, "K_TH2": K_TH2, "T_amb": th.T_amb,
    }
    return _DP(
        state_q=state_q, coeff_q=coeff_q, ron_q=ron_q, temp_q=temp_q,
        pow_q=pow_q, gth_q=gth_q, slope_q=slope_q, ksw_q=ksw_q, vdrop_fr=vdrop_fr,
        VIN=state_q.to_fixed(cell.V_in),
        A00_BASE=coeff_q.to_fixed(A00_BASE),
        A01=coeff_q.to_fixed(A01),
        A10=coeff_q.to_fixed(A10),
        A11=coeff_q.to_fixed(A11),
        B0_ON=coeff_q.to_fixed(B0),
        K_RON=coeff_q.to_fixed(K_RON),
        R_ON0=ron_q.to_fixed(r0),
        R_ON_SLOPE=slope_q.to_fixed(slope),
        K_SW=ksw_q.to_fixed(K_SW),
        K_TH1=gth_q.to_fixed(K_TH1),
        K_TH2=gth_q.to_fixed(K_TH2),
        T_AMB=temp_q.to_fixed(th.T_amb),
        f=f,
    )


# ----------------------------------------------------------------------------
# Bit-exact Python twin of the RTL datapath (validation against float emulator)
# ----------------------------------------------------------------------------

def _sra(x: int, n: int) -> int:
    """Round-to-nearest right shift (matches the RTL: add half-LSB then >>>).

    Plain >>> floors toward -inf; over a long forward-Euler run that half-LSB
    bias integrates on the lightly-damped inductor current. Adding 2^(n-1)
    before the shift removes the systematic bias for one add per shift in HW.
    """
    if n <= 0:
        return x << (-n)
    return (x + (1 << (n - 1))) >> n


def simulate_fixed(dp: _DP, gates, *, return_trace=False):
    """
    Run the EXACT integer arithmetic the generated Verilog performs.

    `gates` is an iterable of 0/1 gate commands (one per clock). Returns the
    final (i_L, v_C, T_j, R_on) in real units; with return_trace=True also
    returns the per-step float-converted trace. This is the cross-check that the
    fixed-point datapath reproduces emulator.GanCellEmulator.
    """
    SF = dp.state_q.frac_bits
    FR = dp.coeff_q.frac_bits
    RF = dp.ron_q.frac_bits
    TF = dp.temp_q.frac_bits
    PF = dp.pow_q.frac_bits
    GF = dp.gth_q.frac_bits
    SLF = dp.slope_q.frac_bits
    KF = dp.ksw_q.frac_bits
    VF = dp.vdrop_fr

    iL = 0          # state frac SF
    vC = 0          # state frac SF
    T = dp.T_AMB    # temp frac TF
    trace = []

    for gate in gates:
        # --- R_on(T) = R_ON0 + slope*(T - T_amb)   (ron frac RF) ---
        dT = T - dp.T_AMB                                   # temp frac TF
        ron = dp.R_ON0 + _sra(dp.R_ON_SLOPE * dT, SLF + TF - RF)

        # --- voltage drop R_on*i_L  (vdrop frac VF) ---
        vdrop = _sra(ron * iL, RF + SF - VF)

        # --- state update ---
        b0 = dp.B0_ON if gate else 0
        p_a00 = dp.A00_BASE * iL                            # frac FR+SF
        p_a01 = dp.A01 * vC                                 # frac FR+SF
        p_b0 = b0 * dp.VIN                                  # frac FR+SF
        drop = dp.K_RON * vdrop                             # frac FR+VF
        iL_n = _sra(p_a00 + p_a01 + p_b0, FR) - _sra(drop, FR + VF - SF)
        p_a10 = dp.A10 * iL                                 # frac FR+SF
        p_a11 = dp.A11 * vC                                 # frac FR+SF
        vC_n = _sra(p_a10 + p_a11, FR)

        # --- losses (power frac PF) ---
        absiL = iL if iL >= 0 else -iL
        p_cond = _sra(iL * vdrop, SF + VF - PF)             # i_L*(R_on*i_L)
        p_sw = _sra(dp.K_SW * absiL, KF + SF - PF)
        p_loss = p_cond + p_sw

        # --- thermal update  T += K_TH1*P - K_TH2*(T-T_amb) ---
        term_h = _sra(dp.K_TH1 * p_loss, GF + PF - TF)
        term_c = _sra(dp.K_TH2 * dT, GF + TF - TF)          # = K_TH2*dT >> GF
        T = T + term_h - term_c

        iL, vC = iL_n, vC_n
        if return_trace:
            trace.append((iL / (1 << SF), vC / (1 << SF),
                          T / (1 << TF), ron / (1 << RF)))

    out = (iL / (1 << SF), vC / (1 << SF), T / (1 << TF), ron / (1 << RF))
    return (out, trace) if return_trace else out


# ----------------------------------------------------------------------------
# Verilog emission
# ----------------------------------------------------------------------------

def _lit(bits: int, value: int) -> str:
    """Standards-compliant signed Verilog literal (sign outside the base)."""
    if value < 0:
        return f"-{bits}'sd{-value}"
    return f"{bits}'sd{value}"


def _p(q: QFormat, name: str, value: int, comment: str) -> str:
    return f"    localparam signed [{q.total_bits-1}:0] {name} = " \
           f"{_lit(q.total_bits, value)};   // {comment}"


def generate_verilog(cell: P.CellParams, Ts: float,
                     state_q: QFormat, coeff_q: QFormat,
                     design=None, thermal=None, Ron: float = 0.03) -> str:
    """
    Return Verilog source for the buck-cell HIL plant datapath with on-chip
    electro-thermal feedback (R_on(T) + trap-driven dynamic R_on + self-heating).

    `design` selects the device whose R_on(T)/current-collapse is baked into the
    affine fit (defaults to nominal). `Ron` is retained only for the header note.
    """
    dp = _build_constants(cell, Ts, state_q, coeff_q, design, thermal)
    f = dp.f

    W = state_q.total_bits
    CW = coeff_q.total_bits
    FR = coeff_q.frac_bits
    SF = state_q.frac_bits
    RF = dp.ron_q.frac_bits
    TF = dp.temp_q.frac_bits
    PF = dp.pow_q.frac_bits
    GF = dp.gth_q.frac_bits
    SLF = dp.slope_q.frac_bits
    KF = dp.ksw_q.frac_bits
    VF = dp.vdrop_fr
    RW = dp.ron_q.total_bits
    TW = dp.temp_q.total_bits
    PW = dp.pow_q.total_bits

    params = "\n".join([
        _p(coeff_q, "A00_BASE", dp.A00_BASE, f"{f['A00_BASE']:+.6e}  (1 - Ts*R_L/L)"),
        _p(coeff_q, "A01",      dp.A01,      f"{f['A01']:+.6e}  (-Ts/L)"),
        _p(coeff_q, "A10",      dp.A10,      f"{f['A10']:+.6e}  (Ts/C)"),
        _p(coeff_q, "A11",      dp.A11,      f"{f['A11']:+.6e}  (1 - Ts/(R_load*C))"),
        _p(coeff_q, "B0_ON",    dp.B0_ON,    f"{f['B0']:+.6e}  (Ts/L)"),
        _p(coeff_q, "K_RON",    dp.K_RON,    f"{f['K_RON']:+.6e}  (Ts/L, scales R_on*i_L drop)"),
        _p(dp.ron_q, "R_ON0",     dp.R_ON0,     f"{f['R_ON0']:+.6e} ohm @T_amb (incl. cc={f['cc']:.4g})"),
        _p(dp.slope_q, "R_ON_SLOPE", dp.R_ON_SLOPE, f"{f['R_ON_SLOPE']:+.6e} ohm/K"),
        _p(dp.ksw_q, "K_SW",      dp.K_SW,      f"{f['K_SW']:+.6e} W/A (0.5*Vin*t_sw*f_sw)"),
        _p(dp.gth_q, "K_TH1",     dp.K_TH1,     f"{f['K_TH1']:+.6e} K/W/step (Ts/C_th)"),
        _p(dp.gth_q, "K_TH2",     dp.K_TH2,     f"{f['K_TH2']:+.6e} 1/step (Ts/(C_th*R_th))"),
        _p(dp.temp_q, "T_AMB",     dp.T_AMB,     f"{f['T_amb']:.2f} K ambient"),
    ])

    return f"""// ===========================================================================
// gan_cell_plant - real-time HIL emulator of one Operon GaN buck cell  (v0.2)
// Auto-generated by operon_pdk.hil.hdl. Golden reference: emulator.py
//
// Switched forward-Euler:  x[n+1] = A_d*x[n] + B_d(gate)*Vin
//   state  x = [i_L, v_C]   format {state_q}
//   on-chip electro-thermal feedback (NEW vs v0.1):
//     R_on(T) = R_ON0 + R_ON_SLOPE*(T - T_amb)   (affine fit, incl. dynamic
//               current-collapse mult cc = {f['cc']:.4g} from the device's traps)
//     P_loss  = i_L*(R_on*i_L) + K_SW*|i_L|      (conduction + switching)
//     T[n+1]  = T + K_TH1*P_loss - K_TH2*(T - T_amb)   (self-heating RC)
//   The R_on(T) drop feeds back into the i_L update, so a degraded (over-etched)
//   device shows up as more loss / droop / heat - same as the Python emulator.
//   Ts = {Ts:g} s   (drive with a {1.0/Ts/1e6:.1f} MHz clk for real-time 1:1)
//   Fit baked for the selected design (regenerate per device under test).
// ===========================================================================
module gan_cell_plant #(
    parameter integer W  = {W},      // state word width   ({state_q})
    parameter integer CW = {CW},     // coefficient word width ({coeff_q})
    parameter integer RW = {RW},     // R_on word width    ({dp.ron_q})
    parameter integer TW = {TW},     // temperature word width ({dp.temp_q})
    parameter integer PW = {PW}      // power word width   ({dp.pow_q})
) (
    input  wire                 clk,
    input  wire                 rst,      // sync, active high
    input  wire                 gate,     // 1 = high-side on, 0 = low-side
    output reg  signed [W-1:0]  i_L,      // inductor current  ({state_q})
    output reg  signed [W-1:0]  v_C,      // output voltage    ({state_q})
    output reg  signed [TW-1:0] T_j,      // junction temp K   ({dp.temp_q})
    output reg  signed [RW-1:0] r_on      // dynamic R_on ohm  ({dp.ron_q})
);
    localparam integer FR  = {FR};   // coeff fractional bits
    localparam integer SF  = {SF};   // state fractional bits
    localparam integer RF  = {RF};   // R_on fractional bits
    localparam integer TF  = {TF};   // temp fractional bits
    localparam integer PF  = {PF};   // power fractional bits
    localparam integer GF  = {GF};   // thermal-gain fractional bits
    localparam integer SLF = {SLF};  // R_on slope fractional bits
    localparam integer KF  = {KF};   // K_SW fractional bits
    localparam integer VF  = {VF};   // (R_on*i_L) drop fractional bits

    // realignment shift amounts and their round-to-nearest half-LSB biases
    localparam integer S_RON  = SLF + TF - RF;
    localparam integer S_VD   = RF + SF - VF;
    localparam integer S_DROP = FR + VF - SF;
    localparam integer S_PC   = SF + VF - PF;
    localparam integer S_PS   = KF + SF - PF;
    localparam integer S_TH1  = GF + PF - TF;
    localparam signed [63:0] RB_RON  = 64'sd1 <<< (S_RON  - 1);
    localparam signed [63:0] RB_VD   = 64'sd1 <<< (S_VD   - 1);
    localparam signed [63:0] RB_DROP = 64'sd1 <<< (S_DROP - 1);
    localparam signed [63:0] RB_FR   = 64'sd1 <<< (FR     - 1);
    localparam signed [63:0] RB_PC   = 64'sd1 <<< (S_PC   - 1);
    localparam signed [63:0] RB_PS   = 64'sd1 <<< (S_PS   - 1);
    localparam signed [63:0] RB_TH1  = 64'sd1 <<< (S_TH1  - 1);
    localparam signed [63:0] RB_TH2  = 64'sd1 <<< (GF     - 1);

    localparam signed [W-1:0] VIN = {W}'sd{dp.VIN};   // {cell.V_in:+.4g} V

{params}

    // wide intermediates (full precision before realignment)
    reg signed [63:0] p_a00, p_a01, p_b0, p_a10, p_a11;
    reg signed [63:0] drop, vdrop, p_cond, p_sw, p_loss;
    reg signed [63:0] ron_full, term_h, term_c;
    reg signed [TW-1:0] dT;
    wire signed [W-1:0] b0 = gate ? B0_ON : {CW}'sd0;
    wire signed [W-1:0] absiL = (i_L < 0) ? -i_L : i_L;

    always @(posedge clk) begin
        if (rst) begin
            i_L  <= 0;
            v_C  <= 0;
            T_j  <= T_AMB;
            r_on <= R_ON0;
        end else begin
            // ---- R_on(T) = R_ON0 + slope*(T - T_amb) ----  (rounded shifts)
            dT       = T_j - T_AMB;
            ron_full = R_ON0 + (($signed(R_ON_SLOPE) * dT + RB_RON) >>> S_RON);
            r_on    <= ron_full[RW-1:0];

            // ---- voltage drop R_on*i_L  (frac VF) ----
            vdrop = ($signed(ron_full) * i_L + RB_VD) >>> S_VD;

            // ---- state update (A-matrix gate-independent; only B0 gates) ----
            p_a00 = A00_BASE * i_L;
            p_a01 = A01 * v_C;
            p_b0  = b0  * VIN;
            drop  = K_RON * vdrop;
            i_L  <= ((p_a00 + p_a01 + p_b0 + RB_FR) >>> FR)
                    - ((drop + RB_DROP) >>> S_DROP);
            p_a10 = A10 * i_L;
            p_a11 = A11 * v_C;
            v_C  <= (p_a10 + p_a11 + RB_FR) >>> FR;

            // ---- losses -> heat ----
            p_cond = ($signed(i_L) * vdrop + RB_PC) >>> S_PC;
            p_sw   = (K_SW * absiL + RB_PS)         >>> S_PS;
            p_loss = p_cond + p_sw;

            // ---- self-heating: T += K_TH1*P_loss - K_TH2*(T - T_amb) ----
            term_h = (K_TH1 * p_loss + RB_TH1) >>> S_TH1;
            term_c = (K_TH2 * dT + RB_TH2)     >>> GF;
            T_j   <= T_j + term_h[TW-1:0] - term_c[TW-1:0];
        end
    end
endmodule
"""


def write_verilog(path: str, cell: P.CellParams, Ts: float,
                  state_q: QFormat, coeff_q: QFormat,
                  design=None, thermal=None, Ron: float = 0.03) -> str:
    src = generate_verilog(cell, Ts, state_q, coeff_q, design, thermal, Ron)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    return path
