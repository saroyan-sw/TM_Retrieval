"""Sparse gaps, corner combinations, and seeded irregular Meadowlark layouts."""

from itertools import combinations, product
from zipfile import ZipFile

import numpy as np

from slm_factorial import EDGE, PANEL, SIZES, distributed_origins


GAPS = (128, 256, 384, 512)
SPARSE_COUNTS = (2, 3, 4)
CORNERS = {"tl": "Top left", "tr": "Top right", "bl": "Bottom left", "br": "Bottom right"}
ORDERS = ("ordered", "jittered")
RANDOM_SETTINGS = ((4, 144, 240), (6, 120, 160), (8, 96, 100))
DENSE_RANDOM = ((12, 86, 60), (16, 72, 56), (24, 64, 44), (36, 52, 32), (48, 46, 24), (64, 40, 20))
STRUCTURES = {"ring": "Ring", "disk": "Filled disk", "spread": "Spread grid", "clusters": "Four clusters"}
STRUCTURED_COUNTS = (4, 6, 8)
PERTURBATIONS = {"mild": .35, "strong": .72}


def axis_clearance(origins, side):
    return int(min(max(abs(a - c), abs(b - d)) - side
                   for (a, b), (c, d) in combinations(origins, 2)))


def edge_distance(origins, side):
    return round(min(float(np.hypot(max(abs(a - c) - side, 0), max(abs(b - d) - side, 0)))
                     for (a, b), (c, d) in combinations(origins, 2)), 1)


def corner_bounds(corner):
    half = PANEL // 2
    return (EDGE if corner[0] == "t" else half + EDGE,
            EDGE if corner[1] == "l" else half + EDGE,
            half - EDGE if corner[0] == "t" else PANEL - EDGE,
            half - EDGE if corner[1] == "l" else PANEL - EDGE)


def centered_sites(bounds, side, gap, sites):
    top, left, bottom, right = bounds
    pitch = side + gap
    height = side + max(y for y, _ in sites) * pitch
    width = side + max(x for _, x in sites) * pitch
    y0, x0 = (bottom + top - height) // 2, (left + right - width) // 2
    return [(y0 + y * pitch, x0 + x * pitch) for y, x in sites]


def jitter_sites(origins, side, gap, bounds, rng):
    """Allow each block to move on both axes while preserving clearance and membership."""
    origins, bounds = np.asarray(origins), np.asarray(bounds)
    for _ in range(4096):
        shifts = rng.integers(-76, 77, size=origins.shape)
        candidate = origins + shifts
        if (np.all(candidate >= bounds[:, :2]) and np.all(candidate + side <= bounds[:, 2:])
                and np.max(np.abs(shifts)) >= 48
                and gap <= axis_clearance(candidate, side) <= gap + 28):
            return candidate.tolist()
    raise ValueError(f"Could not jitter the layout with a {gap} px minimum clearance")


def random_sites(count, side, gap, rng):
    """Sample positions throughout the panel without an underlying grid."""
    pitch = side + gap
    for _ in range(256):
        origins = []
        for y, x in rng.integers(EDGE, PANEL - EDGE - side + 1, size=(320, 2)):
            point = int(y), int(x)
            if all(max(abs(point[0] - row), abs(point[1] - col)) >= pitch for row, col in origins):
                origins.append(point)
                if len(origins) == count:
                    if min(np.ptp(origins, axis=0)) >= 420:
                        return origins
                    break
    raise ValueError(f"Could not place {count} irregular macropixels with {gap} px clearance")


def perturb_structure(origins, side, gap, limit, rng):
    """Move individual sites while keeping the larger layout recognizable."""
    sites = np.array(origins, dtype=int)
    for index in rng.permutation(len(sites)):
        original = sites[index].copy()
        low = np.maximum(original - limit, EDGE)
        high = np.minimum(original + limit, PANEL - EDGE - side)
        candidates = rng.integers(low, high + 1, size=(48, 2))
        distances = np.abs(candidates[:, None, :] - sites[None, :, :]).max(axis=2)
        distances[:, index] = PANEL
        valid = candidates[(distances >= side + gap).all(axis=1)]
        if len(valid):
            preferred = valid[np.max(np.abs(valid - original), axis=1) >= limit / 3]
            sites[index] = preferred[0] if len(preferred) else valid[0]
    return sites.tolist()


def placement_conditions(block):
    conditions = {}
    panel = (EDGE, EDGE, PANEL - EDGE, PANEL - EDGE)
    square = list(product(range(2), repeat=2))

    def add(name, family, side, gap, origins, label, order, control=None, seed=None):
        factors = dict(modes=len(origins), square_side_pixels=side, padding_pixels=gap,
                       minimum_gap_pixels=edge_distance(origins, side), placement=order,
                       label=label, control=control, placement_seed=seed)
        pattern = dict(n_modes=len(origins), active_shape=(side, side), gap_pixels=gap, mode_origins=origins)
        conditions[name] = (family, pattern, factors)

    def add_pair(name, family, side, gap, origins, bounds, label):
        seed = [block, len(conditions)]
        add(f"{name}_ordered", family, side, gap, origins, label, "ordered")
        jittered = jitter_sites(origins, side, gap, bounds, np.random.default_rng(seed))
        add(f"{name}_jittered", family, side, gap, jittered, label, "jittered", f"{name}_ordered", seed)

    for count, gap in product(SPARSE_COUNTS, GAPS):
        side = 160
        origins = centered_sites(panel, side, gap, square[:count])
        add_pair(f"gap_{count}_{gap}", "Sparse gaps", side, gap, origins, [panel] * count,
                 f"{count} modes · ≥{gap} px target")

    for corner, label in CORNERS.items():
        bounds = corner_bounds(corner)
        origins = centered_sites(bounds, 120, 48, square)
        add_pair(f"corner_{corner}", "Single corners", 120, 48, origins, [bounds] * 4, label)

    for a, b in combinations(CORNERS, 2):
        boxes = [corner_bounds(corner) for corner in (a, b)]
        origins = [origin for box in boxes for origin in centered_sites(box, 104, 48, square[:3])]
        bounds = [box for box in boxes for _ in range(3)]
        add_pair(f"corners_{a}_{b}", "Corner pairs", 104, 48, origins, bounds, f"{CORNERS[a]} + {CORNERS[b].lower()}")

    for count, side, gap in RANDOM_SETTINGS:
        for sample in (1, 2):
            seed = [block, count, sample]
            origins = random_sites(count, side, gap, np.random.default_rng(seed))
            add(f"random_{count}_{sample}", "Irregular spread", side, gap, origins,
                f"{count} modes · sample {sample}", "random", seed=seed)
    for count, side, gap in DENSE_RANDOM:
        for sample in (1, 2):
            seed = [block, count, sample]
            origins = random_sites(count, side, gap, np.random.default_rng(seed))
            add(f"random_{count}_{sample}", "Denser irregular spread", side, gap, origins,
                f"{count} blocks · sample {sample}", "random", seed=seed)
    for (shape_index, (shape, label)), count in product(enumerate(STRUCTURES.items()), STRUCTURED_COUNTS):
        side, gap = SIZES[count], 6
        original = distributed_origins(shape, count, side, gap=16)
        for variant_index, (strength, fraction) in enumerate(PERTURBATIONS.items()):
            seed = [block, 120, shape_index, count, variant_index]
            limit = round(side * fraction)
            origins = perturb_structure(original, side, gap, limit, np.random.default_rng(seed))
            name = f"perturbed_{shape}_{count**2}_{strength}"
            add(name, f"Perturbed {label.lower()}", side, gap, origins,
                f"{count**2} blocks · {strength} offsets", strength, seed=seed)
            conditions[name][2].update(structure=shape, maximum_offset_pixels=limit,
                                       median_offset_pixels=round(float(np.median(np.linalg.norm(
                                           np.asarray(origins) - original, axis=1))), 1))
    return conditions


def plot_placement(output, layouts, conditions):
    import matplotlib.pyplot as plt

    individual = output / "images"
    individual.mkdir(exist_ok=True)
    colors = np.random.default_rng(42).uniform(.35, 1, max(layout.n_modes for layout in layouts.values()))
    sheets = []

    def draw(section, header, names, columns):
        rows = len(names) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(2.75 * columns, 2.9 * rows + .5),
                                 layout="constrained")
        for ax, name in zip(axes.flat, names):
            _, _, info = conditions[name]
            image = np.zeros((PANEL, PANEL), np.float32)
            for color, region in zip(colors, layouts[name].active_regions):
                image[region] = color
            ax.imshow(image, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
            gap = info["minimum_gap_pixels"]
            ax.set_title(f"{info['label']}\n{gap:g} px closest edges", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.imsave(individual / f"{name}.png", image, vmin=0, vmax=1, cmap="viridis")
        fig.suptitle(header, fontsize=16)
        footer = ("Full 1,024 × 1,024 SLM · colors identify blocks" if columns == 2 else
                  "Each panel shows the complete 1,024 × 1,024 SLM. Colors distinguish blocks.")
        fig.supxlabel(footer)
        sheet = output / f"layouts_{section}.png"
        fig.savefig(sheet, dpi=165)
        plt.close(fig)
        sheets.append(sheet)

    for order in ORDERS:
        draw(f"large_gaps_{order}", f"2–4 blocks · 160 × 160 px · {order} placements",
             [f"gap_{count}_{gap}_{order}" for count, gap in product(SPARSE_COUNTS, GAPS)], len(GAPS))
        draw(f"corner_pairs_{order}", f"All six corner pairs · {order} placements",
             [f"corners_{a}_{b}_{order}" for a, b in combinations(CORNERS, 2)], 3)
    draw("all_four_corners", "All four corners · ordered above, jittered below",
         [f"corner_{corner}_{order}" for order, corner in product(ORDERS, CORNERS)], 4)
    draw("irregular_spread", "Random placements · two samples at each block count",
         [f"random_{count}_{sample}" for sample, (count, _, _) in product((1, 2), RANDOM_SETTINGS)], 3)
    draw("random_more_blocks", "Random placements · 12 to 64 blocks",
         [f"random_{count}_{sample}" for sample, (count, _, _) in product((1, 2), DENSE_RANDOM)], 6)
    for shape, label in STRUCTURES.items():
        draw(f"perturbed_{shape}", f"{label} with irregular block positions",
             [f"perturbed_{shape}_{count**2}_{strength}" for count, strength in
              product(STRUCTURED_COUNTS, PERTURBATIONS)], 2)
    with ZipFile(output / "slm_placement_images.zip", "w") as archive:
        for path in [*sheets, *(individual / f"{name}.png" for name in sorted(conditions))]:
            archive.write(path, path.relative_to(output))
