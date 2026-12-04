"""Lab data acquisition: Meadowlark PCIe phase SLM + Alkeria camera.

Hardware modules import their vendor libraries only when a device is opened,
so pattern, readout and loading code work on any machine.
"""

from .capture import check_setup, load_capture, open_devices, read_json, run_capture
from .laser import LaserSwitch, open_laser
from .patterns import MacropixelLayout, levels_to_field, random_levels
from .readout import PRESETS, ReadoutSpec, detector_signal

__all__ = [
    "LaserSwitch", "MacropixelLayout", "PRESETS", "ReadoutSpec", "check_setup", "detector_signal",
    "levels_to_field", "load_capture", "open_devices", "open_laser", "random_levels", "read_json",
    "run_capture",
]
