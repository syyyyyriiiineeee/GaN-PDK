"""
operon_pdk.hil.fixedpoint — Q-format fixed-point helpers and datapath sizing.

An FPGA HIL plant runs in fixed-point (DSP slices), not float. This module sizes
the Q(int).(frac) word lengths from the physical signal ranges and reports the
quantization error so you can trade word width against fidelity before writing
HDL. Pure Python.

Q-format: a signed value stored as round(x * 2^frac) in a (1+int+frac)-bit
two's-complement word. Range ~ [-2^int, 2^int), resolution 2^-frac.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class QFormat:
    int_bits: int
    frac_bits: int

    @property
    def total_bits(self) -> int:
        return 1 + self.int_bits + self.frac_bits   # +1 sign

    @property
    def resolution(self) -> float:
        return 2.0 ** (-self.frac_bits)

    @property
    def max_value(self) -> float:
        return 2.0 ** self.int_bits - self.resolution

    def to_fixed(self, x: float) -> int:
        q = int(round(x * (1 << self.frac_bits)))
        lim = 1 << (self.total_bits - 1)
        return max(-lim, min(lim - 1, q))           # saturate

    def from_fixed(self, q: int) -> float:
        return q / (1 << self.frac_bits)

    def quantize(self, x: float) -> float:
        return self.from_fixed(self.to_fixed(x))

    def __str__(self):
        return f"Q{self.int_bits}.{self.frac_bits} ({self.total_bits}-bit signed)"


def size_for(max_abs: float, resolution: float, headroom_bits: int = 1) -> QFormat:
    """Pick a QFormat that holds +-max_abs with the requested resolution."""
    int_bits = max(0, int(math.ceil(math.log2(max(max_abs, 1e-12)))) + headroom_bits)
    frac_bits = max(0, int(math.ceil(-math.log2(resolution))))
    return QFormat(int_bits, frac_bits)


@dataclass
class DatapathSizing:
    state: QFormat        # i_L, v_C
    coeff: QFormat        # A_d, B_d coefficients
    notes: dict


def size_datapath(i_max=80.0, v_max=64.0, coeff_max=2.0,
                  state_res=1e-3, coeff_res=2.0 ** -16) -> DatapathSizing:
    """
    Recommend word lengths for the buck-cell HIL datapath.

    i_max/v_max : expected peak inductor current / cap voltage (set the integer
                  range). coeff_max bounds A_d/B_d magnitudes (~1 for Euler).
    """
    state_max = max(i_max, v_max)
    state_q = size_for(state_max, state_res)
    coeff_q = size_for(coeff_max, coeff_res)
    # product width before truncation = state + coeff total bits
    mul_width = state_q.total_bits + coeff_q.total_bits
    notes = {
        "state_range": f"+-{state_max:g} (i_max={i_max}, v_max={v_max})",
        "state_resolution": state_res,
        "coeff_resolution": coeff_res,
        "multiplier_full_width_bits": mul_width,
        "dsp_slice_friendly": mul_width <= 48,   # Xilinx DSP48 is 18x25 -> 48-bit acc
    }
    return DatapathSizing(state=state_q, coeff=coeff_q, notes=notes)


def report(sizing: DatapathSizing) -> str:
    lines = ["FIXED-POINT DATAPATH SIZING", "-" * 40]
    lines.append(f"  state words (i_L, v_C) : {sizing.state}")
    lines.append(f"  coefficient words      : {sizing.coeff}")
    lines.append(f"  state resolution       : {sizing.state.resolution:.3g}")
    lines.append(f"  coeff resolution       : {sizing.coeff.resolution:.3g}")
    for k, v in sizing.notes.items():
        lines.append(f"  {k:<24}: {v}")
    return "\n".join(lines)
