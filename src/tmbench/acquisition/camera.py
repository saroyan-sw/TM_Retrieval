"""Alkeria Celera camera driver (``alkusb3`` vendor package).

Ported from the legacy ``tm_engineering/utils/utils.py`` (open_camera).
``alkusb3`` is not on PyPI; it ships with the Alkeria SDK and is currently
installed for Python 3.11 only.
"""

from __future__ import annotations

import numpy as np

# ADC resolution -> required raw color coding (digital gain must be 1024).
_CODING_FOR_ADC = {8: "raw8bit", 10: "raw16bit", 12: "raw16bit"}


def frame_from_bytes(raw: bytes, height: int, width: int, color_coding: str) -> np.ndarray:
    """Decode one raw camera buffer into a (height, width) array."""
    dtype = np.uint8 if color_coding == "raw8bit" else np.dtype("<u2")
    frame = np.frombuffer(raw, dtype=dtype)
    if frame.size != height * width:
        raise ValueError(f"Camera returned {frame.size} pixels; expected {height}x{width}")
    return frame.reshape(height, width).copy()


def validate_camera_settings(settings: dict) -> None:
    adc = settings["ADCResolution"]
    if adc not in _CODING_FOR_ADC:
        raise ValueError(f"Unsupported ADCResolution {adc}")
    if settings["color_coding"] != _CODING_FOR_ADC[adc]:
        raise ValueError(
            f"ADCResolution {adc} requires color_coding {_CODING_FOR_ADC[adc]!r}, "
            f"got {settings['color_coding']!r}"
        )
    if settings["digital_gain"] != 1024:
        raise ValueError("digital_gain must be 1024 (unity) for raw readout")


class AlkeriaCamera:
    """Open one Alkeria camera with a fixed crop and trigger; use as a context manager."""

    def __init__(self, hardware: dict):
        import alkusb3

        settings = hardware["camera"]
        validate_camera_settings(settings)
        cam = alkusb3.generic_camera()
        cam.camera = settings["camera"]
        cam.init()
        cam.acquire = False
        cam.video_mode = settings["video_mode"]
        cam.image_size_x = settings["image_size_x"]
        cam.image_size_y = settings["image_size_y"]
        cam.image_start_x = settings["image_start_x"]
        cam.image_start_y = settings["image_start_y"]
        cam.ADCResolution = settings["ADCResolution"]
        cam.digital_gain = settings["digital_gain"]
        if settings["trigger"]:
            # Frame start is driven by the SLM's output pulse on image flip.
            port = settings["external_input"]
            cam.pio_ports[port].debounce_time = settings["debounce_time"]
            cam.frame_start_trigger.source = alkusb3.trigger_source.external
            cam.frame_start_trigger.external_input = port
            cam.frame_start_trigger.detect_external_input_edge = settings["detect_external_input_edge"]
            cam.frame_start_trigger.invert_external_input = True
            cam.frame_start_trigger.delay = settings["delay"]
            cam.frame_start_trigger.enabled = True
        if settings["color_coding"] == "raw8bit":
            cam.color_coding = alkusb3.color_coding.raw8
        else:
            cam.color_coding = alkusb3.color_coding.raw16
        cam.shutter = settings["shutter"]
        cam.acquire = True
        cam.frame_rate = settings["frame_rate"]

        self._cam = cam
        self._settings = dict(settings)
        # image_size_x is the column count (width), image_size_y the row count.
        self.height = settings["image_size_y"]
        self.width = settings["image_size_x"]
        self.bit_depth = settings["ADCResolution"]

    @property
    def shutter(self) -> int:
        return self._cam.shutter

    @shutter.setter
    def shutter(self, value: int) -> None:
        self._cam.shutter = value
        self._settings["shutter"] = value

    def grab(self) -> np.ndarray:
        """Block until the next frame arrives and return it as (height, width)."""
        if self._cam is None:
            raise RuntimeError("Camera is closed")
        raw = self._cam.get_raw_data()
        return frame_from_bytes(raw, self.height, self.width, self._settings["color_coding"])

    def describe(self) -> dict:
        return {"device": "alkeria_alkusb3", "height": self.height, "width": self.width,
                "bit_depth": self.bit_depth, "settings": dict(self._settings)}

    def close(self) -> None:
        if self._cam is not None:
            self._cam.acquire = False
            self._cam = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
