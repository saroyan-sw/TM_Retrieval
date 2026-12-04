"""Software stand-ins for the SLM and camera, for dry runs and tests.

The simulated camera sees ``|E_in @ T + b|^2`` per pixel, where E_in is the
first-diffraction-order field of each macropixel actually written to the
simulated SLM. This is a plumbing check, not a physical model of the setup.
"""

from __future__ import annotations

import math

import numpy as np

from .patterns import LEVELS_PER_2PI, MacropixelLayout


class SimulatedSLM:
    def __init__(self, hardware: dict):
        settings = hardware["slm"]
        self.height, self.width = settings["height"], settings["width"]
        self.last_frame = np.zeros(self.shape, dtype=np.uint8)
        self.frames_written = 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def write(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame)
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 {self.shape} frame, got {frame.dtype} {frame.shape}")
        self.last_frame = frame.copy()
        self.frames_written += 1

    def temperature(self) -> float:
        return 25.0

    def describe(self) -> dict:
        return {"device": "simulated_slm", "height": self.height, "width": self.width}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SimulatedCamera:
    """Speckle camera with a fixed random TM over the active macropixels."""

    def __init__(self, hardware: dict, slm: SimulatedSLM, layout: MacropixelLayout,
                 seed: int = 0, peak_counts: float = 180.0, read_noise: float = 0.0):
        settings = hardware["camera"]
        self.height, self.width = settings["image_size_y"], settings["image_size_x"]
        self.bit_depth = settings["ADCResolution"]
        self._slm, self._layout = slm, layout
        rng = np.random.default_rng(seed)
        n, p = layout.n_modes, self.height * self.width
        self.T = (rng.normal(size=(n, p)) + 1j * rng.normal(size=(n, p))) / math.sqrt(2 * n)
        self.bias = (rng.normal(size=p) + 1j * rng.normal(size=p)) * 0.05
        self._scale = peak_counts / 3.0  # mean speckle intensity ~1 -> a third of peak
        self._noise = read_noise
        self._rng = rng
        self.light = True  # False stands for a blocked laser (dark frames)
        # Exposure scales the counts relative to the configured shutter.
        self.shutter = settings["shutter"]
        self._ref_shutter = settings["shutter"]
        # Like the hardware in trigger mode, a frame needs a new SLM image.
        self._triggered = bool(settings.get("trigger", False))
        self._seen_writes = slm.frames_written

    def macropixel_field(self) -> np.ndarray:
        """Mean complex field over each macropixel's active area."""
        lay = self._layout
        top, left = lay.origin
        rows, cols = lay.grid
        field = np.empty(rows * cols, dtype=complex)
        phase = np.exp(2j * np.pi * self._slm.last_frame.astype(float) / LEVELS_PER_2PI)
        # The +128 column grating sends the probe into the first diffraction
        # order; demodulate it with the alternating column sign.
        phase[:, 1::2] *= -1
        for k in range(rows * cols):
            i, j = divmod(k, cols)
            r0 = top + i * lay.block_height + lay.gap_pixels
            c0 = left + j * lay.block_width + lay.gap_pixels
            r1 = top + (i + 1) * lay.block_height
            c1 = left + (j + 1) * lay.block_width
            field[k] = phase[r0:r1, c0:c1].mean()
        return field[:lay.n_modes]

    def grab(self) -> np.ndarray:
        if self._triggered:
            if self._slm.frames_written == self._seen_writes:
                raise RuntimeError(
                    "Simulated camera: grab() without a new SLM image. In trigger mode the "
                    "real camera would wait forever here; write a frame before each grab.")
            self._seen_writes = self._slm.frames_written
        if self.light:
            intensity = (np.abs(self.macropixel_field() @ self.T + self.bias) ** 2 * self._scale
                         * self.shutter / self._ref_shutter)
        else:
            intensity = np.zeros(self.height * self.width)
        if self._noise:
            intensity = intensity + self._rng.normal(scale=self._noise, size=intensity.shape)
        top = 2 ** self.bit_depth - 1
        counts = np.clip(np.rint(intensity), 0, top)
        dtype = np.uint8 if self.bit_depth == 8 else np.uint16
        return counts.astype(dtype).reshape(self.height, self.width)

    def describe(self) -> dict:
        return {"device": "simulated_camera", "height": self.height, "width": self.width,
                "bit_depth": self.bit_depth}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SimulatedLaser:
    """Stand-in for ``ArduinoLaser``: switching it off makes the simulated camera dark."""

    def __init__(self, camera, config: dict | None = None):
        self.config = dict(config or {})
        self.port = "simulated"
        self._camera = camera
        self.is_on: bool | None = None
        self.commands: list[bool] = []

    def on(self) -> None:
        self._set(True)

    def off(self) -> None:
        self._set(False)

    def _set(self, on: bool) -> None:
        self.is_on = on
        self.commands.append(on)
        if self._camera is not None:
            self._camera.light = on

    def describe(self) -> dict:
        return {"device": "simulated_laser"}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
