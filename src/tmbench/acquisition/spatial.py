"""A shared synthetic complex material for comparing physical SLM layouts."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from .patterns import MacropixelLayout


def mode_projection(layout: MacropixelLayout, grid: int, beam_sigma: float = 0) -> csr_matrix:
    """Map macropixels to a latent SLM grid, using exact pixel coverage of each cell."""
    if grid < 1 or layout.slm_height % grid or layout.slm_width % grid:
        raise ValueError("The simulation grid must divide both SLM dimensions")
    cell_height, cell_width = layout.slm_height // grid, layout.slm_width // grid
    mask = layout.footprint_mask
    indices, weights, pointers = [], [], [0]
    for ys, xs in layout.active_regions:
        if mask is None:
            rows, ny = np.unique(np.arange(ys.start, ys.stop) // cell_height, return_counts=True)
            cols, nx = np.unique(np.arange(xs.start, xs.stop) // cell_width, return_counts=True)
            cells = (rows[:, None] * grid + cols).ravel()
            area = (ny[:, None] * nx).ravel()
        else:
            y, x = np.nonzero(mask)
            cells, area = np.unique((y + ys.start) // cell_height * grid + (x + xs.start) // cell_width,
                                    return_counts=True)
        value = area / (cell_height * cell_width)
        if beam_sigma:
            center_y = (cells // grid + .5) * cell_height - layout.slm_height / 2
            center_x = (cells % grid + .5) * cell_width - layout.slm_width / 2
            value *= np.exp(-(center_y**2 + center_x**2) / (2 * beam_sigma**2))
        indices.extend(cells)
        weights.extend(value)
        pointers.append(len(indices))
    return csr_matrix((np.asarray(weights, np.float32), indices, pointers),
                      shape=(layout.n_modes, grid**2))


@dataclass(frozen=True)
class SyntheticMaterial:
    transmission: np.ndarray
    background: np.ndarray

    def effective_tm(self, projection: csr_matrix) -> np.ndarray:
        return projection @ self.transmission


def draw_material(reference: csr_matrix, camera_pixels: int, input_grid: int, blur_cells: float,
                  mean_counts: float, background_fraction: float, seed: int) -> SyntheticMaterial:
    """Draw one material and set its exposure using the original grid as reference."""
    rng = np.random.default_rng(seed)
    shape = (camera_pixels, input_grid, input_grid)
    transmission = np.empty((input_grid**2, camera_pixels), dtype=np.complex64)
    for components in (transmission.real, transmission.imag):
        field = rng.standard_normal(shape, dtype=np.float32)
        if blur_cells:
            gaussian_filter(field, sigma=(0, blur_cells, blur_cells), mode="reflect", output=field)
        components[:] = field.reshape(camera_pixels, -1).T
    reference_tm = reference @ transmission
    reference_power = float((np.abs(reference_tm)**2).sum(axis=0).mean())
    if not np.isfinite(reference_power) or reference_power <= 0:
        raise ValueError("The reference grid must illuminate the material")
    transmission *= np.sqrt(mean_counts / reference_power)
    background = (rng.standard_normal(camera_pixels, dtype=np.float32)
                  + 1j * rng.standard_normal(camera_pixels, dtype=np.float32))
    background *= background_fraction * np.sqrt(mean_counts / 2)
    return SyntheticMaterial(transmission, background)


def expose(probes: np.ndarray, transmission: np.ndarray, background: np.ndarray,
           rng: np.random.Generator, *, read_noise: float, adc_bits: int,
           shot_noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Propagate the complex field, then return the expected and digitized intensities."""
    field = probes.astype(np.complex64, copy=False) @ transmission + background
    expected = np.abs(field)**2
    counts = rng.poisson(expected) if shot_noise else expected.copy()
    if read_noise:
        counts = counts + rng.normal(0, read_noise, expected.shape)
    top = 2**adc_bits - 1
    dtype = np.uint8 if adc_bits <= 8 else np.uint16
    return expected, np.clip(np.rint(counts), 0, top).astype(dtype)
