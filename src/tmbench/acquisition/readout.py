"""Turn saved raw camera frames into per-detector measurements.

Captures store raw frames, so the readout is chosen after acquisition. The
camera has a 2x2 polarization mosaic; legacy notebook comments label the
sub-pixels as below (not independently verified).

Two presets reproduce the two legacy ``get_setup_output`` variants:

* ``legacy_library`` - ``utils/utils.py``: mean of the four sub-pixels,
  block average, amplitude ``sqrt(counts / 256)``.
* ``legacy_notebook`` - ``tm_retrieval_edvard.ipynb`` (used for the Nov 2026
  measurements): 0-degree sub-pixel only, every second block, first
  ``count`` detectors, intensity ``counts / 256``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# (row offset, column offset) of each polarizer angle in the 2x2 mosaic.
POLARIZATION_OFFSETS = {"90": (0, 0), "45": (0, 1), "135": (1, 0), "0": (1, 1)}


def polarization_channel(frames: np.ndarray, channel: str) -> np.ndarray:
    """Sub-pixels of one polarizer angle, or 'mean' of all four, as float64."""
    frames = np.asarray(frames, dtype=np.float64)
    if frames.shape[-2] % 2 or frames.shape[-1] % 2:
        raise ValueError("Frame height and width must be even for a 2x2 mosaic")
    if channel == "mean":
        return sum(frames[..., r::2, c::2] for r, c in POLARIZATION_OFFSETS.values()) / 4.0
    if channel == "all":
        return frames
    if channel not in POLARIZATION_OFFSETS:
        raise ValueError(f"Unknown channel {channel!r}")
    r, c = POLARIZATION_OFFSETS[channel]
    return frames[..., r::2, c::2]


def block_mean(images: np.ndarray, size: int) -> np.ndarray:
    """Average non-overlapping size x size blocks of (n, h, w) images."""
    n, h, w = images.shape
    if h % size or w % size:
        raise ValueError(f"Image size {h}x{w} is not divisible by block {size}")
    return images.reshape(n, h // size, size, w // size, size).mean(axis=(2, 4))


@dataclass(frozen=True)
class ReadoutSpec:
    channel: str = "0"            # '0', '45', '90', '135', 'mean' or 'all'
    block: int = 1                # block-average size after channel selection
    stride: int = 1               # keep every stride-th flattened detector
    count: int | None = None      # keep the first count detectors after striding
    quantity: str = "intensity"   # 'intensity' or 'amplitude' (sqrt)
    full_scale: float = 256.0     # counts are divided by this

    def describe(self) -> dict:
        return asdict(self)


PRESETS = {
    "legacy_library": ReadoutSpec(channel="mean", block=2, quantity="amplitude"),
    "legacy_notebook": ReadoutSpec(channel="0", block=1, stride=2, count=4),
    "raw_intensity": ReadoutSpec(channel="all", block=1),
}


def detector_signal(frames: np.ndarray, spec: ReadoutSpec) -> np.ndarray:
    """Return (n_patterns, n_detectors) measurements for the given readout."""
    if spec.quantity not in ("intensity", "amplitude"):
        raise ValueError(f"Unknown quantity {spec.quantity!r}")
    images = block_mean(polarization_channel(frames, spec.channel), spec.block)
    signal = images.reshape(images.shape[0], -1)[:, ::spec.stride]
    if spec.count is not None:
        if spec.count > signal.shape[1]:
            raise ValueError(f"Requested {spec.count} detectors; only {signal.shape[1]} available")
        signal = signal[:, :spec.count]
    signal = signal / spec.full_scale
    return np.sqrt(np.clip(signal, 0, None)) if spec.quantity == "amplitude" else signal
