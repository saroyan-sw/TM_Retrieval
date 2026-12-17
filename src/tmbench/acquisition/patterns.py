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
from functools import cached_property

import numpy as np

# Legacy phase convention: level l on the SLM (after the LUT) is exp(2j*pi*l/255).
LEVELS_PER_2PI = 255
PLACEMENTS = ("grid", "zigzag", "shear", "jittered")
FOOTPRINTS = ("rectangle", "disk", "diamond", "hexagon")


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


def levels_to_field(levels: np.ndarray, active_modes: np.ndarray | None = None) -> np.ndarray:
    """Complex input field, with zero amplitude for modes absent from a probe."""
    field = np.exp(2j * np.pi * np.asarray(levels, dtype=np.float64) / LEVELS_PER_2PI)
    if active_modes is not None:
        if active_modes.shape != field.shape or active_modes.dtype != np.bool_:
            raise ValueError("active_modes must be a boolean mask matching the phase levels")
        field[~active_modes] = 0
    return field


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
    active_shape: tuple[int, int] | None = None
    footprint: str = "rectangle"
    active_area: int | None = None
    placement: str = "grid"
    offset_pixels: int = 0
    placement_seed: int = 0
    mode_origins: tuple[tuple[int, int], ...] | None = None
    _cache: tuple = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not 0 < self.segment_factor <= 1:
            raise ValueError("segment_factor must be in (0, 1]")
        if self.mode_origins is None and min(self.block_height, self.block_width) <= self.gap_pixels:
            rows, cols = self.grid
            raise ValueError(
                f"{rows}x{cols} macropixels of {self.block_height}x{self.block_width} px "
                f"leave no active area with a {self.gap_pixels} px gap"
            )
        if self.placement not in PLACEMENTS or self.footprint not in FOOTPRINTS:
            raise ValueError(f"Unknown placement or footprint: {self.placement}, {self.footprint}")
        if type(self.offset_pixels) is not int or self.offset_pixels < 0:
            raise ValueError("offset_pixels must be a nonnegative integer")
        if (self.placement == "grid") != (self.offset_pixels == 0):
            raise ValueError("Use a positive offset only for a non-grid placement")
        if self.active_shape is None:
            if (self.offset_pixels or self.footprint != "rectangle"
                    or self.active_area is not None or self.mode_origins is not None):
                raise ValueError("Custom placement and footprint require an explicit active_shape")
            return
        if len(self.active_shape) != 2 or any(type(size) is not int or size < 1
                                              for size in self.active_shape):
            raise ValueError("active_shape must contain two positive integers (height, width)")
        height, width = self.active_shape
        horizontal = self.offset_pixels if self.placement == "jittered" else 0
        if self.mode_origins is not None:
            self._validate_origins(height, width)
        elif (height + 2 * self.offset_pixels > self.block_height - self.gap_pixels
              or width + 2 * horizontal > self.block_width - self.gap_pixels):
            raise ValueError("Active macropixels and offsets must fit in each cell with its gap")
        if self.footprint == "rectangle":
            if self.active_area is not None and self.active_area != height * width:
                raise ValueError("A rectangular footprint fills its active_shape")
        elif (height % 2 or width % 2 or type(self.active_area) is not int
              or not 0 < self.active_area <= height * width or self.active_area % 4):
            raise ValueError("Shaped footprints require even dimensions and an area divisible by four")

    def _validate_origins(self, height: int, width: int) -> None:
        if self.placement != "grid" or len(self.mode_origins) != self.n_modes:
            raise ValueError("Explicit placement requires one origin per mode and no grid displacement")
        for row, col in self.mode_origins:
            if (type(row) is not int or type(col) is not int
                    or not 0 <= row <= self.slm_height - height
                    or not 0 <= col <= self.slm_width - width):
                raise ValueError("Each explicit macropixel must fit within the SLM")
        for i, (row, col) in enumerate(self.mode_origins):
            if any(abs(row - y) < height + self.gap_pixels and abs(col - x) < width + self.gap_pixels
                   for y, x in self.mode_origins[:i]):
                raise ValueError("Explicit macropixels overlap or violate their minimum gap")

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

    @cached_property
    def footprint_mask(self) -> np.ndarray | None:
        """For a shaped footprint, select symmetric pixel groups by distance to the center."""
        if self.footprint == "rectangle":
            return None
        height, width = self.active_shape
        y, x = np.ogrid[0.5:height / 2:1, 0.5:width / 2:1]
        if self.footprint == "disk":
            distance = x**2 + y**2
        elif self.footprint == "diamond":
            distance = x + y
        else:
            distance = np.maximum(2 * y / math.sqrt(3), x + y / math.sqrt(3))
        quadrant = np.zeros(distance.size, dtype=bool)
        quadrant[np.argsort(distance, axis=None, kind="stable")[:self.active_area // 4]] = True
        quadrant = quadrant.reshape(height // 2, width // 2)
        right_half = np.concatenate((quadrant[::-1], quadrant), axis=0)
        mask = np.concatenate((right_half[:, ::-1], right_half), axis=1)
        mask.setflags(write=False)
        return mask

    @cached_property
    def active_regions(self) -> tuple[tuple[slice, slice], ...]:
        """Physical pixel slices in the same order as the input mode vector."""
        if self.mode_origins is not None:
            height, width = self.active_shape
            return tuple((slice(y, y + height), slice(x, x + width)) for y, x in self.mode_origins)
        top, left = self.origin
        _, cols = self.grid
        if self.active_shape is None:
            height = self.block_height - self.gap_pixels
            width = self.block_width - self.gap_pixels
            offset_y = offset_x = self.gap_pixels
        else:
            height, width = self.active_shape
            offset_y = (self.block_height - height) // 2
            offset_x = (self.block_width - width) // 2
        shifts = np.zeros((self.n_modes, 2), dtype=int)
        columns = np.arange(self.n_modes) % cols
        if self.placement == "zigzag":
            shifts[:, 0] = np.where(columns % 2, self.offset_pixels, -self.offset_pixels)
        elif self.placement == "shear":
            shifts[:, 0] = np.rint(np.linspace(-self.offset_pixels, self.offset_pixels, cols))[columns]
        elif self.placement == "jittered":
            # Draw each component symmetrically for adjacent pairs to keep the array centered.
            rng = np.random.default_rng(self.placement_seed)
            shifts[::2] = rng.integers(-self.offset_pixels, self.offset_pixels + 1,
                                      size=shifts[::2].shape)
            shifts[1::2] = -shifts[:self.n_modes - 1:2]
            if self.n_modes % 2:
                shifts[-1] = 0
        regions = []
        for mode, (dy, dx) in enumerate(shifts):
            row, col = divmod(mode, cols)
            y = top + row * self.block_height + offset_y + int(dy)
            x = left + col * self.block_width + offset_x + int(dx)
            regions.append((slice(y, y + height), slice(x, x + width)))
        return tuple(regions)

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

    def render(self, levels: np.ndarray, active_modes: np.ndarray | None = None) -> np.ndarray:
        """Return one uint8 (slm_height, slm_width) frame for a single probe."""
        levels = np.asarray(levels)
        if levels.shape != (self.n_modes,):
            raise ValueError(f"Expected {self.n_modes} levels, got shape {levels.shape}")
        if active_modes is not None and (self.active_shape is None
                or active_modes.shape != levels.shape or active_modes.dtype != np.bool_):
            raise ValueError("Mode masks require an explicit active_shape and one boolean per mode")
        if self.active_shape is not None:
            frame = np.zeros((self.slm_height, self.slm_width), dtype=np.uint8)
            left = 0 if self.mode_origins is not None else self.origin[1]
            mask = self.footprint_mask
            modes = np.flatnonzero(active_modes) if active_modes is not None else range(self.n_modes)
            for mode in modes:
                rows, cols = self.active_regions[mode]
                level = int(levels[mode]) % 256
                frame[rows, cols] = level
                first_biased = cols.start + (cols.start - left) % 2
                frame[rows, first_biased:cols.stop:2] = (int(level) + self.bias_level) % 256
                if mask is not None:
                    frame[rows, cols][~mask] = 0
            return frame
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
            "active_shape": list(self.active_shape) if self.active_shape is not None else None,
            "active_area_per_mode": ((self.block_height - self.gap_pixels)
                                     * (self.block_width - self.gap_pixels)
                                     if self.active_shape is None else
                                     self.active_area or math.prod(self.active_shape)),
            "footprint": self.footprint, "placement": self.placement,
            "mode_origins": self.mode_origins,
            "offset_pixels": self.offset_pixels, "placement_seed": self.placement_seed,
            "bias_grating": "bias_level added to every other SLM column, modulo 256",
            "outside_grid_level": 0,
            "phase_convention": f"exp(2j*pi*level/{LEVELS_PER_2PI})",
        }
