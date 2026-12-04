"""Random phase probes and their macropixel SLM frames.

Ported from the legacy ``model/utils.py`` (generate_data, transform,
prepare_slm_data). Differences from the legacy code, all deliberate:

* Frames are rendered one at a time instead of holding every 1-megapixel
  frame in memory.
* Pixels outside the macropixel grid are 0. The legacy code started from
  ``np.empty`` and left them uninitialized.
* Probe levels come from ``numpy.random.default_rng(seed)``, so sequences do
  not match legacy ``np.random.seed`` draws for the same seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Legacy phase convention: level l on the SLM (after the LUT) is exp(2j*pi*l/255).
LEVELS_PER_2PI = 255


def random_levels(n_patterns: int, n_modes: int, max_level: int, seed: int) -> np.ndarray:
    """Draw uint8 phase levels uniformly from [0, max_level)."""
    if not 1 <= max_level <= 256:
        raise ValueError("max_level must be in [1, 256]")
    rng = np.random.default_rng(seed)
    return rng.integers(0, max_level, size=(n_patterns, n_modes), dtype=np.uint8)


def grating_frame(shape: tuple[int, int], level: int, bias_level: int = 128) -> np.ndarray:
    """Uniform ``level`` plus the bias grating on every other column (from column 0).

    Same convention as ``MacropixelLayout``: columns 0, 2, 4, ... get
    ``level + bias_level`` (mod 256), the others ``level``. With bias 128 this
    is the 0/128 grating that sends the light into the first diffraction order.
    """
    frame = np.full(shape, level % 256, dtype=np.uint8)
    frame[:, ::2] = (level + bias_level) % 256
    return frame


def levels_to_field(levels: np.ndarray) -> np.ndarray:
    """Unit-magnitude complex input field for each probe mode."""
    return np.exp(2j * np.pi * np.asarray(levels, dtype=np.float64) / LEVELS_PER_2PI)


def grid_shape(n_modes: int) -> tuple[int, int]:
    """Legacy ``transform`` grid: rows = ceil(sqrt(d)), cols = ceil(d / rows)."""
    rows = math.ceil(math.sqrt(n_modes))
    return rows, math.ceil(n_modes / rows)


@dataclass(frozen=True)
class MacropixelLayout:
    """Placement of probe modes as macropixels on the SLM."""

    slm_height: int
    slm_width: int
    n_modes: int
    gap_pixels: int = 5
    segment_factor: float = 1.0
    bias_level: int = 128
    _cache: tuple = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not 0 < self.segment_factor <= 1:
            raise ValueError("segment_factor must be in (0, 1]")
        if min(self.block_height, self.block_width) <= self.gap_pixels:
            rows, cols = self.grid
            raise ValueError(
                f"{rows}x{cols} macropixels of {self.block_height}x{self.block_width} px "
                f"leave no active area with a {self.gap_pixels} px gap"
            )

    @property
    def grid(self) -> tuple[int, int]:
        return grid_shape(self.n_modes)

    @property
    def block_height(self) -> int:
        return math.floor(self.slm_height * self.segment_factor / self.grid[0])

    @property
    def block_width(self) -> int:
        return math.floor(self.slm_width * self.segment_factor / self.grid[1])

    @property
    def origin(self) -> tuple[int, int]:
        return (int((self.slm_height - self.slm_height * self.segment_factor) // 2),
                int((self.slm_width - self.slm_width * self.segment_factor) // 2))

    def _static(self):
        """Bias grating and active-area mask over the grid region."""
        rows, cols = self.grid
        h, w = rows * self.block_height, cols * self.block_width
        grating = np.zeros((h, w), dtype=np.uint8)
        grating[:, ::2] = self.bias_level  # alternate columns, as in the legacy code
        mask = np.ones((h, w), dtype=np.uint8)
        for i in range(rows):
            mask[i * self.block_height:i * self.block_height + self.gap_pixels, :] = 0
        for j in range(cols):
            mask[:, j * self.block_width:j * self.block_width + self.gap_pixels] = 0
        return grating, mask

    def render(self, levels: np.ndarray) -> np.ndarray:
        """Return one uint8 (slm_height, slm_width) frame for a single probe."""
        levels = np.asarray(levels)
        if levels.shape != (self.n_modes,):
            raise ValueError(f"Expected {self.n_modes} levels, got shape {levels.shape}")
        if self._cache is None:
            object.__setattr__(self, "_cache", self._static())
        grating, mask = self._cache
        rows, cols = self.grid
        padded = np.zeros(rows * cols, dtype=np.uint8)
        padded[:self.n_modes] = levels
        blocks = np.repeat(np.repeat(padded.reshape(rows, cols), self.block_height, axis=0),
                           self.block_width, axis=1)
        # uint8 addition wraps modulo 256, i.e. modulo one phase period.
        region = (blocks + grating) * mask
        frame = np.zeros((self.slm_height, self.slm_width), dtype=np.uint8)
        top, left = self.origin
        frame[top:top + region.shape[0], left:left + region.shape[1]] = region
        return frame

    def describe(self) -> dict:
        return {
            "slm_height": self.slm_height, "slm_width": self.slm_width,
            "n_modes": self.n_modes, "grid": list(self.grid),
            "block_height": self.block_height, "block_width": self.block_width,
            "origin": list(self.origin), "gap_pixels": self.gap_pixels,
            "segment_factor": self.segment_factor, "bias_level": self.bias_level,
            "bias_grating": "bias_level added to every other SLM column, modulo 256",
            "outside_grid_level": 0,
            "phase_convention": f"exp(2j*pi*level/{LEVELS_PER_2PI})",
        }
