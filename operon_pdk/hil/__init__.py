"""
operon_pdk.hil — real-time hardware-in-the-loop (HIL) emulation of a GaN cell.

Runs the switched power-stage plant in real time so a controller can be
validated against the *actual diagnosable device* before silicon. The Python
emulator is the bit-accurate golden reference for the generated FPGA Verilog.

    from operon_pdk.hil import GanCellEmulator, DigitalPI, run_closed_loop
    from operon_pdk.hil import CellParams, size_datapath, generate_verilog
"""

from .plant import CellParams, continuous_on, continuous_off, averaged, \
    euler_step, discrete_coeffs, nominal_duty
from .emulator import GanCellEmulator, DigitalPI, ThermalParams, run_closed_loop
from .fixedpoint import QFormat, size_datapath, report as fixedpoint_report
from .hdl import generate_verilog, write_verilog

__all__ = [
    "CellParams", "continuous_on", "continuous_off", "averaged",
    "euler_step", "discrete_coeffs", "nominal_duty",
    "GanCellEmulator", "DigitalPI", "ThermalParams", "run_closed_loop",
    "QFormat", "size_datapath", "fixedpoint_report",
    "generate_verilog", "write_verilog",
]
