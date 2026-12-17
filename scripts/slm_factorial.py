"""Mode-count, padding, and distribution combinations for the 1024 px Meadowlark."""

from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np


PANEL = 1024
EDGE = 4
SIZES = {8: 32, 6: 52, 4: 96, 2: 224}
PADDING = {"tight": 0, "medium": 16, "wide": 32}
MAX_PADDING = max(PADDING.values())
APERTURE_PADDING = {"tight": 0, "medium": 32, "wide": 96}
DISTRIBUTIONS = {
    "spread": "Spread grid", "center": "Compact center", "top_left": "Top left",
    "top_right": "Top right", "bottom_left": "Bottom left", "bottom_right": "Bottom right",
    "clusters": "Four corner clusters", "disk": "Filled disk", "ring": "Ring",
}
APERTURE = "full_panel"


def condition_name(distribution, modes, padding):
    return f"{distribution}_{modes:02d}_{padding}"


def centered_axis(count, pitch, side, split=0):
    start = (PANEL - side - (count - 1) * pitch - split) // 2
    return [start + i * pitch + (split if i >= count // 2 else 0) for i in range(count)]


def radial_origins(count, side, pitch, ring):
    """Pick quarter-turn-symmetric sets of sites on a square lattice."""
    half_span = (PANEL - side) // 2 - EDGE
    wide_pitch = side + MAX_PADDING
    limit = half_span // wide_pitch
    quadrants = product(range(1, limit + 1), range(limit + 1))
    radius = 375 if ring else 0
    if count == 2:
        # Put the four sparse sites on the cardinal axes of the circle.
        radius = wide_pitch
    seeds = sorted(quadrants, key=lambda point: abs(np.hypot(*point) * wide_pitch - radius))
    seeds = seeds[:count**2 // 4]
    if ring:
        pitch += half_span // max(max(point) for point in seeds) - wide_pitch
    center = (PANEL - side) // 2
    return sorted((center + y * pitch, center + x * pitch) for a, b in seeds
                  for y, x in ((a, b), (b, -a), (-a, -b), (-b, a)))


def distributed_origins(distribution, count, side, gap):
    pitch = side + gap
    if distribution in ("disk", "ring"):
        return radial_origins(count, side, pitch, distribution == "ring")
    if distribution == "spread":
        pitch += (PANEL - 2 * EDGE - side) // (count - 1) - side - MAX_PADDING
    split = 0
    if distribution == "clusters":
        slack = PANEL - 2 * EDGE - side - (count - 1) * (side + MAX_PADDING)
        split = (3 * slack) // 4
    axis = centered_axis(count, pitch, side, split)
    if distribution in ("spread", "center", "clusters"):
        return list(product(axis, repeat=2))
    vertical, horizontal = distribution.split("_")
    near = [EDGE + i * pitch for i in range(count)]
    far = [PANEL - side - value for value in reversed(near)]
    return list(product(near if vertical == "top" else far, near if horizontal == "left" else far))


def factorial_conditions():
    conditions = {}
    for distribution, (count, size), (padding, gap) in product(
            (*DISTRIBUTIONS, APERTURE), SIZES.items(), PADDING.items()):
        if distribution == APERTURE:
            gap = APERTURE_PADDING[padding]
            # Keep both column parities equally represented within each mode.
            side = 2 * ((PANEL - (count - 1) * gap) // (2 * count))
            origins = list(product(centered_axis(count, side + gap, side), repeat=2))
        else:
            side = size
            origins = distributed_origins(distribution, count, side, gap)
        name = condition_name(distribution, count**2, padding)
        min_gap = min(max(abs(y - row), abs(x - col)) - side for i, (y, x) in enumerate(origins)
                      for row, col in origins[:i])
        factors = dict(distribution=distribution, modes=count**2, padding=padding,
                       square_side_pixels=side, padding_pixels=gap, minimum_gap_pixels=min_gap)
        conditions[name] = (DISTRIBUTIONS.get(distribution, "Full-panel reference"),
                            dict(n_modes=count**2, active_shape=(side, side), gap_pixels=gap,
                                 mode_origins=origins), factors)
    return conditions


def factorial_controls(factors):
    distribution, modes, padding = (factors[key] for key in ("distribution", "modes", "padding"))
    controls = [condition_name(distribution, 64, padding), condition_name(distribution, modes, "tight")]
    if distribution != APERTURE:
        controls.append(condition_name("spread", modes, padding))
    return controls


def plot_factorial(output: Path, layouts, conditions):
    import matplotlib.pyplot as plt

    individual = output / "images"
    individual.mkdir()
    levels = np.random.default_rng(42).uniform(.35, 1, 64)
    sheets = []
    for distribution in (*DISTRIBUTIONS, APERTURE):
        fig, axes = plt.subplots(len(SIZES), len(PADDING), figsize=(9, 11), layout="constrained")
        for i, count in enumerate(SIZES):
            for j, padding in enumerate(PADDING):
                name = condition_name(distribution, count**2, padding)
                layout, (_, _, factors) = layouts[name], conditions[name]
                image = np.zeros((PANEL, PANEL), np.float32)
                for level, region in zip(levels, layout.active_regions):
                    image[region] = level
                ax = axes[i, j]
                ax.imshow(image, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
                side, gap = factors["square_side_pixels"], factors["minimum_gap_pixels"]
                ax.set_title(f"{padding.title()} · {gap} px minimum gap", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    label = f"{count**2} modes" if distribution == APERTURE else f"{count**2} modes\n{side} × {side} px"
                    ax.set_ylabel(label, rotation=0, ha="right", va="center")
                if distribution == APERTURE:
                    ax.text(.02, .02, f"{side} × {side} px", transform=ax.transAxes,
                            color="white", fontsize=9, bbox=dict(facecolor="#222222", alpha=.9, edgecolor="none"))
                plt.imsave(individual / f"{name}.png", image, vmin=0, vmax=1, cmap="viridis")
        fig.suptitle(DISTRIBUTIONS.get(distribution, "Full-panel references"), fontsize=17)
        fig.supxlabel("Each image shows the complete 1,024 × 1,024 SLM panel. Colors identify modes.")
        path = output / f"layouts_{distribution}.png"
        fig.savefig(path, dpi=165)
        plt.close(fig)
        sheets.append(path)
    with ZipFile(output / "slm_layout_images.zip", "w") as archive:
        for path in [*sheets, *sorted(individual.glob("*.png"))]:
            archive.write(path, path.relative_to(output))
