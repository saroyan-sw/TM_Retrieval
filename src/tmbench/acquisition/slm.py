"""Meadowlark PCIe phase SLM driver (Blink SDK via ctypes).

Ported from the legacy ``tm_engineering/utils/utils.py`` (open_slm,
write_slm_image, close). Two SDK generations are supported:

* ``blink_pcie_870`` - Blink Plus 1.1.4.870 (current 1024x1024 setup).
* ``legacy_pcie`` - Blink OverDrive Plus (older 1920x1152 setup).

Only Windows with the Meadowlark PCIe driver installed can open the device.
"""

from __future__ import annotations

import math
import os
from ctypes import (
    CDLL, POINTER, byref, c_bool, c_char_p, c_double, c_int, c_ubyte, c_uint,
)

import numpy as np

SDK_APIS = ("legacy_pcie", "blink_pcie_870")

# API signatures from the headers shipped with each PCIe SDK.
_COMMON_SIGNATURES = {
    "Delete_SDK": ([], None),
    "Get_last_error_message": ([], c_char_p),
    "Get_image_height": ([c_int], c_int),
    "Get_image_width": ([c_int], c_int),
    "Read_SLM_temperature": ([c_int], c_double),
    "Load_LUT_file": ([c_int, c_char_p], c_int),
    "ImageWriteComplete": ([c_int, c_uint], c_int),
}
_BOARD_OUTPUTS = [POINTER(c_uint), POINTER(c_int)]
_SDK_SIGNATURES = {
    "blink_pcie_870": {
        "Create_SDK": (_BOARD_OUTPUTS, None),
        "Write_image": ([c_int, POINTER(c_ubyte), c_uint], c_int),
        "Get_image_depth": ([c_int], c_int),
        "SetWaitForTrigger": ([c_int, c_bool], c_int),
        "SetFlipImmediate": ([c_int, c_bool], c_int),
        "SetOutputPulse": ([c_int, c_bool], c_int),
    },
    "legacy_pcie": {
        "Create_SDK": ([c_uint, *_BOARD_OUTPUTS, c_int, c_int, c_int, c_int, c_char_p], None),
        "Write_image": ([c_int, POINTER(c_ubyte), c_uint, c_int, c_int, c_int, c_uint], c_int),
    },
}


class MeadowlarkSLM:
    """Open one Meadowlark PCIe SLM board; use as a context manager."""

    def __init__(self, hardware: dict):
        paths = hardware["paths"]
        settings = hardware["slm"]
        self.sdk_api = settings.get("sdk_api", "legacy_pcie")
        if self.sdk_api not in SDK_APIS:
            raise ValueError(f"Unsupported Blink SDK API: {self.sdk_api}")

        dll_path = os.path.abspath(paths["blink_c_wrapper_path"])
        if not dll_path.lower().endswith(".dll"):
            dll_path += ".dll"
        if not os.path.isfile(dll_path):
            raise FileNotFoundError(f"PCIe SDK wrapper not found: {dll_path}")
        lut_path = paths["LUT_path"]
        if not os.path.isfile(lut_path):
            raise FileNotFoundError(f"SLM LUT file not found: {lut_path}")

        self.board = c_int(settings["board_number"])
        self.timeout_ms = c_uint(settings["timeout_ms"])
        trigger = bool(settings["trigger"])
        self._wait_for_trigger = c_int(settings["wait_for_trigger"])
        self._pulse_flip = c_int(settings["output_pulse_image_flip"] if trigger else 0)
        self._pulse_refresh = c_int(settings["output_pulse_image_refresh"] if trigger else 0)
        if self.sdk_api == "blink_pcie_870" and self._pulse_refresh.value:
            raise ValueError("Blink Plus 1.1.4.870 supports an output pulse on image flip only")

        boards_found = c_uint(0)
        constructed_ok = c_int(-1)
        self._dll_directory = os.add_dll_directory(os.path.dirname(dll_path))
        self._lib = None
        constructed = False
        try:
            lib = CDLL(dll_path)
            signatures = {**_COMMON_SIGNATURES, **_SDK_SIGNATURES[self.sdk_api]}
            for name, (argtypes, restype) in signatures.items():
                function = getattr(lib, name)
                function.argtypes = argtypes
                function.restype = restype
            if self.sdk_api == "blink_pcie_870":
                lib.Create_SDK(byref(boards_found), byref(constructed_ok))
            else:
                # A NULL regional LUT disables OverDrive in the legacy SDK.
                lib.Create_SDK(
                    settings["bit_depth"], byref(boards_found), byref(constructed_ok),
                    c_int(settings["is_nematic_type"]), c_int(settings["RAM_write_enable"]),
                    c_int(settings["use_GPU"]), c_int(settings["max_transients"]), None,
                )
            constructed = True
            self._lib = lib
            if constructed_ok.value <= 0 or not 1 <= self.board.value <= boards_found.value:
                raise RuntimeError(
                    f"Blink SDK initialization failed: {self._error()!r}; found "
                    f"{boards_found.value} controller(s), requested board {self.board.value}"
                )

            self.height = lib.Get_image_height(self.board)
            self.width = lib.Get_image_width(self.board)
            if (self.width, self.height) != (settings["width"], settings["height"]):
                raise RuntimeError(
                    f"SLM reports {self.width}x{self.height}; "
                    f"config expects {settings['width']}x{settings['height']}"
                )
            if self.sdk_api == "blink_pcie_870":
                self.bit_depth = lib.Get_image_depth(self.board)
                # The vendor example computes bytes per pixel as depth // 8.
                if self.bit_depth // 8 != 1:
                    raise RuntimeError(f"One byte per pixel required; SDK reports {self.bit_depth} bits")
                for name, value in (
                    ("SetWaitForTrigger", bool(self._wait_for_trigger.value)),
                    ("SetFlipImmediate", bool(settings.get("flip_immediate", False))),
                    ("SetOutputPulse", bool(self._pulse_flip.value)),
                ):
                    if getattr(lib, name)(self.board, value) != 1:
                        raise RuntimeError(f"{name} failed: {self._error()!r}")
            else:
                self.bit_depth = settings["bit_depth"]

            if lib.Load_LUT_file(self.board, os.fsencode(lut_path)) != 1:
                raise RuntimeError(f"Blink SDK LUT loading failed: {self._error()!r}")
        except Exception:
            try:
                if constructed:
                    lib.Delete_SDK()
            finally:
                self._lib = None
                self._dll_directory.close()
            raise
        self.boards_found = boards_found.value
        self.lut_path = lut_path

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def _error(self) -> bytes | None:
        return self._lib.Get_last_error_message() if self._lib is not None else None

    def write(self, frame: np.ndarray) -> None:
        """Write one uint8 (height, width) frame and wait until it is displayed."""
        if self._lib is None:
            raise RuntimeError("SLM is closed")
        pixels = np.ascontiguousarray(frame, dtype=np.uint8)
        if pixels.shape != self.shape:
            raise ValueError(f"SLM frame has shape {pixels.shape}; device expects {self.shape}")
        pointer = pixels.ctypes.data_as(POINTER(c_ubyte))
        if self.sdk_api == "blink_pcie_870":
            result = self._lib.Write_image(self.board, pointer, self.timeout_ms)
        else:
            result = self._lib.Write_image(
                self.board, pointer, pixels.size, self._wait_for_trigger,
                self._pulse_flip, self._pulse_refresh, self.timeout_ms,
            )
        if result != 1:
            raise RuntimeError(f"SLM image write failed: {self._error()!r}")
        if self._lib.ImageWriteComplete(self.board, self.timeout_ms) != 1:
            raise RuntimeError(f"SLM image write did not complete: {self._error()!r}")

    def temperature(self) -> float:
        if self._lib is None:
            return math.nan
        return float(self._lib.Read_SLM_temperature(self.board))

    def describe(self) -> dict:
        return {
            "device": "meadowlark_pcie",
            "sdk_api": self.sdk_api,
            "height": self.height,
            "width": self.width,
            "bit_depth": self.bit_depth,
            "board_number": self.board.value,
            "boards_found": self.boards_found,
            "lut_path": str(self.lut_path),
        }

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.Delete_SDK()
            finally:
                self._lib = None
                self._dll_directory.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
