"""Prepare and score matched Meadowlark macropixel geometry captures."""

import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from run_lab_benchmark import capture_directory, valid_counts
from slm_factorial import SIZES, factorial_conditions, factorial_controls, plot_factorial
from slm_placement_variants import placement_conditions, plot_placement
from tmbench.acquisition.capture import layout_for, read_json
from tmbench.acquisition.patterns import LEVELS_PER_2PI, PLACEMENTS, levels_to_field, random_levels
from tmbench.acquisition.readout import POLARIZATION_OFFSETS
from tmbench.benchmark import prediction_metrics
from tmbench.fit import write_json
from tmbench.solvers.gs import GerchbergSaxton


ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT / "configs/hardware/meadowlark870_alkeria.json"
BASE_PROTOCOL = ROOT / "configs/acquisition/random_phase_64.json"
FOOTPRINTS = {
    "square": ("rectangle", (60, 60)),
    "horizontal": ("rectangle", (40, 90)),
    "vertical": ("rectangle", (90, 40)),
    "disk": ("disk", (90, 90)),
    "diamond": ("diamond", (90, 90)),
    "hexagon": ("hexagon", (90, 90)),
}
BUDGETS = (100, 200, 300, 400, 500, 600)
REGIONAL_BUDGETS = (*BUDGETS, 700, 800)
PLACEMENT_BUDGETS = (16, 32, 64, 80, 96, 128)
TEST_PROBES = 200
PLACEMENT_TEST_PROBES = 64
VARIABLE_MODE_SUITES = ("factorial", "placement")


def grid_origins(pitch, start, count=8):
    top, left = start
    return [(top + row * pitch, left + col * pitch)
            for row in range(count) for col in range(count)]


def spatial_conditions():
    # The Meadowlark in this sweep has a 1024 x 1024 active panel.
    side = 56
    edge = 4
    extent = side + 7 * (side + 8)
    far = 1024 - edge - extent
    corners = {"top_left": (edge, edge), "top_right": (edge, far),
               "bottom_left": (far, edge), "bottom_right": (far, far)}
    conditions = {}

    def add(name, family, size, gap, origins, control):
        conditions[name] = (family, dict(active_shape=(size, size), gap_pixels=gap, mode_origins=origins),
                            control)

    for size in (32, 48, 56, 72, 88, 104, 120):
        start = (128 - size) // 2
        add(f"size_{size:03d}", "Size at fixed pitch", size, 128 - size,
            grid_origins(128, (start, start)), "size_056")
    for size in (32, 48, 72, 88, 104):
        start = (1024 - size - 7 * (size + 8)) // 2
        add(f"size_gap8_{size:03d}", "Size at fixed gap", size, 8,
            grid_origins(size + 8, (start, start)), "padding_08")
    for gap in (0, 8, 16, 32, 48):
        start = (1024 - side - 7 * (side + gap)) // 2
        add(f"padding_{gap:02d}", "Padding", side, gap, grid_origins(side + gap, (start, start)),
            "padding_08")
    for location, start in corners.items():
        add(f"distribution_{location}", "Distribution", side, 8, grid_origins(side + 8, start),
            "padding_08")
    far_cluster = 1024 - edge - side - 3 * (side + 8)
    clusters = [origin for y in (edge, far_cluster) for x in (edge, far_cluster)
                for origin in grid_origins(side + 8, (y, x), count=4)]
    add("distribution_four_clusters", "Distribution", side, 8, sorted(clusters), "size_056")
    quadrant = grid_origins(88, (0, 0), count=6)
    for name, radius in (("disk", 0), ("ring", 380)):
        ordered = sorted(quadrant, key=lambda point: abs(np.hypot(*(p + side / 2 - 512 for p in point)) - radius))
        origins = sorted((r, c) for y, x in ordered[:16]
                         for r in (y, 1024 - side - y) for c in (x, 1024 - side - x))
        add(f"distribution_{name}", "Distribution", side, 8, origins, "size_056")
    return conditions


def protocol_definitions(suite, block=0):
    if suite == "placement":
        return placement_conditions(block)
    if suite == "factorial":
        return factorial_conditions()
    if suite == "geometry":
        return {f"{placement}_{shape}": (placement, dict(
            active_shape=bounds, footprint=footprint, active_area=3600, placement=placement,
            offset_pixels=16 if placement != "grid" else 0), None)
            for placement in PLACEMENTS for shape, (footprint, bounds) in FOOTPRINTS.items()}
    spatial = spatial_conditions()
    if suite == "spatial":
        return spatial
    if suite == "size":
        return {name: spec for name, spec in spatial.items() if name.startswith("size_") or name == "padding_08"}
    top = spatial["distribution_top_right"][1]["mode_origins"]
    bottom = spatial["distribution_bottom_left"][1]["mode_origins"]
    pattern = dict(n_modes=128, gap_pixels=8, active_shape=(56, 56), mode_origins=top + bottom)
    return {name: ("Joint regional TM", pattern, "regional_mixed")
            for name in ("regional_alternating", "regional_grouped", "regional_mixed")}


def factorial_seed_base(block):
    """Reserve disjoint probe sets up to global phase, even in the four-mode basis."""
    rng = np.random.default_rng([20261217, block])
    base = 100 * block
    while True:
        counts = (BUDGETS[-1], TEST_PROBES, 5, 1)
        offsets = (42, 40, 7, 0)
        for count in SIZES:
            levels = np.concatenate([random_levels(n, count**2, LEVELS_PER_2PI, base + offset)
                                     for n, offset in zip(counts, offsets)]).astype(int)
            if len(np.unique((levels - levels[:, :1]) % LEVELS_PER_2PI, axis=0)) != len(levels):
                break
        else:
            return base
        base = 100 * int(rng.integers(1_000_000, 2**32))


def combined_layout_archive(output):
    destination = output / "slm_all_layout_images.zip"
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w") as combined:
        for name in ("slm_layout_images.zip", "slm_placement_images.zip"):
            with ZipFile(output / name) as source:
                for member in source.namelist():
                    combined.writestr(member, source.read(member))
    temporary.replace(destination)


def regional_training(name, block):
    top, bottom, both = (0, 64), (64, 128), (0, 128)
    first, second = (top, bottom) if block % 2 == 0 else (bottom, top)
    batches = [first, second, both, first, second, both, first, second]
    order = [0, 3, 2, 6, 1, 5, 4, 7] if name == "regional_grouped" else list(range(8))
    if name == "regional_mixed":
        batches = [both] * 8
    return dict(n_patterns=REGIONAL_BUDGETS[-1], mode_batches=batches, batch_order=order)


def prepare(output, block, plot, suite="geometry", append=False):
    manifest_name = "manifest.json"
    if append:
        base = read_json(output / manifest_name)
        if suite != "placement" or base["suite"] != "factorial" or base["block"] != block:
            raise ValueError("Append the placement suite to a factorial folder from the same block")
        manifest_name = "manifest_placement.json"
    hardware = read_json(HARDWARE)
    protocols = {}
    layouts = {}
    definitions = protocol_definitions(suite, block)
    seed_base = factorial_seed_base(block) if suite == "factorial" else 100 * block
    for name, (family, pattern, comparison) in definitions.items():
        protocol = read_json(BASE_PROTOCOL)
        control = comparison
        if suite == "factorial":
            control = None
        elif suite == "placement":
            control = comparison["control"]
        protocol.update(protocol_id=name, geometry_block=block, geometry_suite=suite,
                        geometry_family=family, geometry_control=control,
                        notes="Matched geometry sweep on the Meadowlark phase SLM")
        if suite in VARIABLE_MODE_SUITES:
            protocol["geometry_factors"] = comparison
        protocol["pattern"].update(pattern, placement_seed=block)
        protocol["dark"].update(n_frames=25, check_seed=seed_base)
        protocol["repeats"].update(n_cycles=8, seed=seed_base + 7)
        train = protocol["splits"]["train"]
        train.update(n_patterns=BUDGETS[-1], seed=seed_base + 42)
        test = protocol["splits"]["test"]
        test.update(n_patterns=TEST_PROBES, seed=seed_base + 40)
        if suite == "placement":
            train_count = PLACEMENT_BUDGETS[-1]
            test_count = PLACEMENT_TEST_PROBES
            protocol["pattern"]["relative_phase_seed"] = seed_base + 9
            train.update(n_patterns=train_count, relative_phase_start=0)
            test.update(n_patterns=test_count, relative_phase_start=train_count)
            protocol["repeats"]["relative_phase_start"] = train_count + test_count
            protocol["dark"]["relative_phase_start"] = train_count + test_count + protocol["repeats"]["n_probes"]
        elif suite == "regional":
            # Alternate which corner leads by lab block while keeping canonical probe IDs fixed.
            schedule = regional_training(name, block)
            if name != "regional_grouped":
                del schedule["batch_order"]  # preserve the stored identity-order protocol format
            train.update(schedule)
        layouts[name] = layout_for(hardware, protocol)
        protocols[name] = protocol
    conditions = {name: f"{name}.json" for name in protocols}
    if append:
        for name, protocol in protocols.items():
            path = output / conditions[name]
            if path.exists() and json.dumps(read_json(path), sort_keys=True) != json.dumps(protocol, sort_keys=True):
                raise ValueError(f"Existing protocol has different contents: {path}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    for name, protocol in protocols.items():
        path = output / conditions[name]
        if not path.exists():
            write_json(path, protocol)
    rng = np.random.default_rng([20261216, block])
    order = rng.permutation(list(conditions)).tolist()
    manifest = dict(block=block, suite=suite, capture_order=order, protocols=conditions)
    if suite in VARIABLE_MODE_SUITES:
        manifest["factors"] = {name: protocol["geometry_factors"] for name, protocol in protocols.items()}
    write_json(output / manifest_name, manifest)
    if plot:
        if suite == "geometry":
            plot_layouts(output / "layouts.png", layouts)
        elif suite == "factorial":
            plot_factorial(output, layouts, definitions)
        elif suite == "placement":
            plot_placement(output, layouts, definitions)
            if append and (output / "slm_layout_images.zip").exists():
                combined_layout_archive(output)
        else:
            plot_new_layouts(output, layouts, suite)
    print(f"Prepared {len(conditions)} protocols in {output}")


def plot_layouts(path, layouts):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    levels = rng.uniform(.35, 1, 64)
    fig, axes = plt.subplots(len(PLACEMENTS), len(FOOTPRINTS), figsize=(12, 8), layout="constrained")
    for i, placement in enumerate(PLACEMENTS):
        for j, shape in enumerate(FOOTPRINTS):
            layout = layouts[f"{placement}_{shape}"]
            image = np.zeros((layout.slm_height, layout.slm_width), np.float32)
            for level, region in zip(levels, layout.active_regions):
                image[region] = level if layout.footprint_mask is None else level * layout.footprint_mask
            ax = axes[i, j]
            ax.imshow(image, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(shape.capitalize())
            if j == 0:
                ax.set_ylabel(placement.capitalize())
    fig.supxlabel("1,024 × 1,024 SLM pixels per panel · 3,600 active pixels per macropixel")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_new_layouts(output, layouts, suite):
    import matplotlib.pyplot as plt

    levels = np.random.default_rng(42).uniform(.35, 1, 64)

    def draw(filename, panels, columns):
        rows = (len(panels) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(2.45 * columns, 2.6 * rows),
                                 layout="constrained", squeeze=False)
        for ax, (title, name, values) in zip(axes.flat, panels):
            layout = layouts[name]
            image = np.zeros((layout.slm_height, layout.slm_width), np.float32)
            for level, region in zip(values, layout.active_regions):
                image[region] = level
            ax.imshow(image, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        fig.supxlabel("SLM coordinates · each panel shows the complete 1,024 × 1,024 array")
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    if suite == "regional":
        zeros = np.zeros(64)
        top, bottom = np.full(64, .85), np.full(64, .45)
        draw("layout_regional.png", [("Top right · 64 modes", "regional_alternating", np.r_[top, zeros]),
                                     ("Bottom left · 64 modes", "regional_alternating", np.r_[zeros, bottom]),
                                     ("Joint probe · 128 modes", "regional_alternating", np.r_[top, bottom])], 3)
        return
    sizes = (32, 48, 56, 72, 88, 104, 120)
    fixed_gap = {56: "padding_08", 120: "size_120"}
    draw("layout_sizes.png", [(f"{size} × {size}\n128 px pitch", f"size_{size:03d}", levels) for size in sizes]
         + [(f"{size} × {size}\n8 px gap", fixed_gap.get(size, f"size_gap8_{size:03d}"), levels)
            for size in sizes], len(sizes))
    if suite == "size":
        return
    draw("layout_padding.png", [(f"{gap} px gap", f"padding_{gap:02d}", levels) for gap in (0, 8, 16, 32, 48)]
         + [("72 px gap", "size_056", levels)], 6)
    distribution_panels = [("Spread grid", "size_056", levels), ("Compact center", "padding_08", levels)]
    distribution_panels.extend((name.removeprefix("distribution_").replace("_", " ").title(), name, levels)
                               for name in layouts if name.startswith("distribution_"))
    draw("layout_distributions.png", distribution_panels, 5)


def selected_pixels(path, rows, cols):
    frames = np.load(path, mmap_mode="r")
    return frames[:, rows, cols].astype(float)


def load_measurements(path, detector_count, channel):
    extras = ("dark/frames.npy", "train/timestamp_unix.npy", "train/active_modes.npy",
              "train/probe_index.npy", "test/active_modes.npy", "test/probe_index.npy")
    with capture_directory(path, extras) as directory:
        metadata = read_json(directory / "metadata.json")
        reports = metadata["splits"]
        for name in ("train", "test"):
            report = reports[name]
            if report["status"] != "complete" or report["n_completed"] != report["n_requested"]:
                raise ValueError(f"{path} has an incomplete {name} split")
        probe_frames = np.load(directory / "train/frames.npy", mmap_mode="r")
        height, width = probe_frames.shape[1:]
        del probe_frames
        offset_y, offset_x = POLARIZATION_OFFSETS[channel]
        rr, cc = np.meshgrid(np.arange(offset_y, height, 2), np.arange(offset_x, width, 2), indexing="ij")
        if detector_count > rr.size:
            raise ValueError(f"{path} has only {rr.size} detectors in channel {channel}")
        indices = np.linspace(0, rr.size - 1, detector_count, dtype=int)
        rows, cols = rr.ravel()[indices], cc.ravel()[indices]
        camera = metadata["devices"]["camera"]
        adc_max = 2 ** camera["bit_depth"] - 1
        dark_path = directory / "dark/frames.npy"
        dark = 0.0
        dark_subtracted = dark_path.exists() and reports.get("dark", {}).get("status") == "complete"
        if dark_subtracted:
            dark = selected_pixels(dark_path, rows, cols).mean(axis=0)
        data = {}
        keys = []
        for name in ("train", "test"):
            levels = np.load(directory / name / "levels.npy")
            raw = selected_pixels(directory / name / "frames.npy", rows, cols)
            if len(raw) != len(levels) or len(raw) != reports[name]["n_completed"]:
                raise ValueError(f"{path} has unpaired probes and camera frames in {name}")
            mask_path = directory / name / "active_modes.npy"
            id_path = directory / name / "probe_index.npy"
            if ("mode_batches" in metadata["protocol"].get("splits", {}).get(name, {})
                    and not (mask_path.exists() and id_path.exists())):
                raise ValueError(f"{path} is missing recorded masks or probe indices in {name}")
            active = np.load(mask_path) if mask_path.exists() else np.ones_like(levels, dtype=bool)
            ids = np.load(id_path) if id_path.exists() else np.arange(len(levels))
            if (active.shape != levels.shape or active.dtype != np.bool_ or not active.any(axis=1).all()
                    or ids.shape != (len(levels),) or not np.array_equal(np.sort(ids), np.arange(len(levels)))):
                raise ValueError(f"{path} has invalid probe masks or indices in {name}")
            unique = set()
            for commands, enabled in zip(levels.astype(int), active):
                commands = commands[enabled]
                relative_phase = (commands - commands[0]) % LEVELS_PER_2PI
                unique.add(np.packbits(enabled).tobytes() + relative_phase.astype(np.uint8).tobytes())
            if len(unique) != len(levels):
                raise ValueError(f"{path} has repeated {name} probes up to global phase")
            keys.append(unique)
            data[name] = dict(levels=levels, active=active, probe_ids=ids, intensity=np.maximum(raw - dark, 0),
                              valid=valid_counts(raw, adc_max))
        if keys[0] & keys[1]:
            raise ValueError(f"{path} has train/test overlap up to global phase")
        timestamps_path = directory / "train/timestamp_unix.npy"
        data["timestamps"] = np.load(timestamps_path) if timestamps_path.exists() else None
    data.update(source=str(path), name=metadata["protocol"]["protocol_id"], metadata=metadata,
                subtracted_dark=dark_subtracted,
                detector_ids=(rows * width + cols).tolist(), frame_shape=[height, width])
    return data


def validate_pairing(captures, budgets):
    reference = captures[0]
    names = set()
    settings = reference["metadata"]
    suite = settings["protocol"].get("geometry_suite", "geometry")
    variable_modes = suite in VARIABLE_MODE_SUITES
    by_modes = {}
    for capture in captures:
        metadata = capture["metadata"]
        if capture["name"] in names:
            raise ValueError("Use at most one capture per condition in a block")
        names.add(capture["name"])
        if (capture["frame_shape"] != reference["frame_shape"]
                or capture["subtracted_dark"] != reference["subtracted_dark"]
                or metadata["hardware"] != settings["hardware"]
                or metadata["devices"]["camera"] != settings["devices"]["camera"]
                or metadata["devices"]["slm"] != settings["devices"]["slm"]
                or metadata["protocol"].get("geometry_suite", "geometry") != suite
                or metadata["protocol"].get("geometry_block") != settings["protocol"].get("geometry_block")):
            raise ValueError("Use captures from the same hardware settings and experiment block")
        mode_count = capture["train"]["levels"].shape[1]
        matched = by_modes.setdefault(mode_count, capture) if variable_modes else reference
        for name in ("train", "test"):
            probe, control = capture[name], matched[name]
            if variable_modes and (len(probe["levels"]) != len(reference[name]["levels"])
                    or metadata["splits"][name]["seed"] != settings["splits"][name]["seed"]):
                raise ValueError("Captures must have equal probe counts and seeds across mode counts")
            if suite == "regional" and name == "train":
                matches = np.array_equal(probe["levels"][np.argsort(probe["probe_ids"])],
                                         control["levels"][np.argsort(control["probe_ids"])])
            else:
                matches = (np.array_equal(probe["levels"], control["levels"])
                           and np.array_equal(probe["active"], control["active"]))
            if not matches:
                raise ValueError(f"{capture['name']} has a different {name} probe sequence")
        if suite == "regional" and metadata["layout"]["mode_origins"] != settings["layout"]["mode_origins"]:
            raise ValueError("Joint regional comparisons require the same physical mode coordinates")
    if budgets[-1] > len(reference["train"]["levels"]):
        raise ValueError("The largest budget exceeds the number of captured training probes")


def estimate_prefix(design, amplitude, valid, detector_ids, iterations, starts, bridge_rows=None):
    begin = time.perf_counter()
    solvers = {}
    estimates = []
    for detector, (y, mask) in enumerate(zip(amplitude.T, valid.T)):
        if (mask.sum() < design.shape[1] or not np.any(y[mask])
                or (bridge_rows is not None and not np.any(bridge_rows & mask))):
            estimates.append(None)
            continue
        key = mask.tobytes()
        if key not in solvers:
            solvers[key] = GerchbergSaxton(design[mask], rcond=1e-12)
        solver = solvers[key]
        if solver.rank < design.shape[1]:
            estimates.append(None)
            continue
        best = None
        best_loss = np.inf
        for start in range(starts):
            result = solver.fit(y[mask], max_iter=iterations, seed=[42, detector_ids[detector], start])
            loss = result.history[-1]["relative_amplitude_residual"]
            if loss < best_loss:
                best, best_loss = result.x, loss
        estimates.append(best)
    return estimates, time.perf_counter() - begin


def paired_differences(results):
    """Within-block residual changes against the matching grid and square controls."""
    by_name = {entry["name"]: entry["curve"] for entry in results}
    differences = []
    controls = {entry["name"]: [entry["control"]] for entry in results if entry["control"]}
    controls.update({entry["name"]: factorial_controls(entry["factors"])
                     for entry in results if entry["factors"] and "distribution" in entry["factors"]})
    for placement in PLACEMENTS:
        for shape in FOOTPRINTS:
            controls[f"{placement}_{shape}"] = [f"grid_{shape}", f"{placement}_square"]
    if "regional_alternating" in controls:
        controls["regional_alternating"].append("regional_grouped")
    for condition, references in controls.items():
        for control in references:
            if control == condition or condition not in by_name or control not in by_name:
                continue
            for point, reference in zip(by_name[condition], by_name[control]):
                value = point["relative_amplitude_residual"]
                baseline = reference["relative_amplitude_residual"]
                differences.append(dict(condition=condition, control=control,
                                        train_probes=point["train_probes"],
                                        residual_change=value - baseline if value is not None
                                        and baseline is not None else None))
    return differences


def score(paths, budgets, detector_count, channel, iterations, starts):
    captures = [load_measurements(path, detector_count, channel) for path in paths]
    suite = captures[0]["metadata"]["protocol"].get("geometry_suite", "geometry")
    regional = suite == "regional"
    support_by_budget = regional or suite == "placement"
    if budgets is None:
        budgets = {"regional": REGIONAL_BUDGETS, "placement": PLACEMENT_BUDGETS}.get(suite, BUDGETS)
        if suite == "placement":
            largest_basis = max(c["train"]["levels"].shape[1] for c in captures)
            budgets = tuple(budget for budget in budgets if budget > largest_basis)
            if not budgets:
                raise ValueError("The largest basis exceeds the default calibration budgets")
    validate_pairing(captures, budgets)
    detector_ids = captures[0]["detector_ids"]
    train_mask, test_mask = (np.logical_and.reduce([c[name]["valid"] for c in captures])
                             for name in ("train", "test"))
    valid_test = np.logical_and.reduce([(c["test"]["intensity"] * test_mask).sum(axis=0) > 0 for c in captures])
    common_by_budget = {budget: valid_test.copy() for budget in budgets}
    fitted = {}
    for capture in captures:
        train_data = capture["train"]
        active = train_data["active"]
        train = levels_to_field(train_data["levels"], active)
        # The extra fitted coefficient represents a coherent static field at each detector.
        train = np.column_stack((train, np.ones(len(train))))
        bridge = active.all(axis=1) if regional else None
        valid_train = train_data["valid"] if regional else train_mask
        for budget in budgets:
            fit = estimate_prefix(train[:budget], np.sqrt(capture["train"]["intensity"][:budget]),
                                  valid_train[:budget], detector_ids, iterations, starts,
                                  bridge[:budget] if regional else None)
            fitted[capture["name"], budget] = fit
            common_by_budget[budget] &= [estimate is not None for estimate in fit[0]]
    common = (np.logical_or.reduce(list(common_by_budget.values())) if support_by_budget else
              np.logical_and.reduce(list(common_by_budget.values())))
    if not support_by_budget:
        common_by_budget = {budget: common for budget in budgets}

    results = []
    for capture in captures:
        curve = []
        observed = np.sqrt(capture["test"]["intensity"])
        test_data = capture["test"]
        test = levels_to_field(test_data["levels"], test_data["active"])
        mode_count = test.shape[1]
        test = np.column_stack((test, np.ones(len(test))))
        timestamps = capture["timestamps"]
        valid_train = capture["train"]["valid"] if regional else train_mask
        for budget in budgets:
            estimates, fit_seconds = fitted[capture["name"], budget]
            rows = []
            support = common_by_budget[budget]
            for i in np.flatnonzero(support):
                valid = test_mask[:, i]
                metric = prediction_metrics(test, estimates[i], observed[:, i], valid)
                mean_intensity = capture["train"]["intensity"][:budget, i][valid_train[:budget, i]].mean()
                baseline_sse = float(np.sum((np.sqrt(mean_intensity) - observed[valid, i])**2))
                rows.append(dict(detector_id=detector_ids[i], baseline_squared_error=baseline_sse, **metric))
            energy = sum(row["energy"] for row in rows)
            relative = np.sqrt(sum(row["squared_error"] for row in rows) / energy) if energy else None
            baseline = np.sqrt(sum(row["baseline_squared_error"] for row in rows) / energy) if energy else None
            curve.append(dict(train_probes=budget, probes_per_mode=budget / mode_count,
                              relative_amplitude_residual=relative,
                              mean_intensity_baseline_residual=baseline, fit_seconds=fit_seconds,
                              train_first_to_last_frame_seconds=float(timestamps[budget - 1] - timestamps[0])
                              if timestamps is not None else None,
                              train_observations=int(valid_train[:budget, support].sum()),
                              joint_train_probes=int(capture["train"]["active"][:budget].all(axis=1).sum())
                              if regional else None,
                              finite_detector_rows=sum(estimate is not None for estimate in estimates),
                              test_observations=sum(row["count"] for row in rows), rows=rows))
        metadata = capture["metadata"]
        protocol = metadata["protocol"]
        results.append(dict(name=capture["name"], source=capture["source"], layout=metadata["layout"],
                            family=protocol.get("geometry_family", metadata["layout"].get("placement", "archive")),
                            control=protocol.get("geometry_control"),
                            factors=protocol.get("geometry_factors"),
                            started=metadata["started"], sessions=len(metadata["sessions"]),
                            drift=metadata.get("drift"),
                            quality={name: {key: metadata["splits"][name].get(key)
                                            for key in ("frame_mean", "saturated_fraction", "noise", "light_check")}
                                     for name in metadata["splits"]}, curve=curve))
    return dict(block=captures[0]["metadata"]["protocol"].get("geometry_block"), suite=suite,
                device=captures[0]["metadata"]["devices"]["slm"]["device"],
                channel=channel, detector_ids=detector_ids,
                common_detector_ids=np.asarray(detector_ids)[common].tolist(),
                common_row_coverage=float(common.mean()),
                common_detector_ids_by_budget={str(budget): np.asarray(detector_ids)[support].tolist()
                                               for budget, support in common_by_budget.items()},
                common_train_observations={str(budget): int(train_mask[:budget, support].sum())
                                           for budget, support in common_by_budget.items()} if not regional else None,
                test_probes=len(captures[0]["test"]["levels"]), dark_subtracted=captures[0]["subtracted_dark"],
                calibration=dict(solver="Gerchberg–Saxton with coherent background", iterations=iterations,
                                 starts=starts, selection="lowest training residual"),
                captures=results, paired_differences=paired_differences(results))


def plot_curves(path, summary):
    import matplotlib.pyplot as plt

    groups = {}
    for entry in summary["captures"]:
        groups.setdefault(entry["family"], []).append(entry)
    variable_modes = summary["suite"] in VARIABLE_MODE_SUITES
    cols = min(len(groups), 5) if variable_modes else len(groups)
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), layout="constrained",
                             sharey=True, squeeze=False)
    colors = dict(zip(FOOTPRINTS, plt.get_cmap("tab10").colors))
    for ax, (placement, entries) in zip(axes.flat, groups.items()):
        for entry in entries:
            shape = entry["name"].removeprefix(f"{placement}_")
            if summary["suite"] == "factorial":
                factors = entry["factors"]
                shape = f"{factors['modes']} modes · {factors['padding']}"
            curve = entry["curve"]
            ax.plot([point["train_probes"] for point in curve],
                    [np.nan if point["relative_amplitude_residual"] is None
                     else point["relative_amplitude_residual"] for point in curve],
                    marker="o", label=shape, color=colors.get(shape))
        if len(summary["captures"]) == 1:
            ax.plot([point["train_probes"] for point in curve],
                    [np.nan if point["mean_intensity_baseline_residual"] is None
                     else point["mean_intensity_baseline_residual"] for point in curve],
                    linestyle="--", color="0.35", label="Constant train-mean intensity")
        ax.set_title(placement[0].upper() + placement[1:])
        ax.set_xlabel("Training probes")
        ax.grid(alpha=.2)
        ax.legend(fontsize="small" if variable_modes else None)
    for ax in axes.ravel()[len(groups):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("Held-out relative amplitude residual")
    fig.suptitle(f"{summary['device']} · {len(summary['common_detector_ids'])} common detector rows")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Write one block of matched acquisition protocols")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--block", type=int, default=0)
    prep.add_argument("--suite", choices=("geometry", "spatial", "size", "regional", "factorial", "placement"),
                      default="geometry")
    prep.add_argument("--plot", action="store_true")
    prep.add_argument("--append", action="store_true", help="Add placements to an existing factorial folder")
    metrics = commands.add_parser("score", help="Compare completed captures on held-out probes")
    metrics.add_argument("captures", type=Path, nargs="+")
    metrics.add_argument("--output", type=Path, required=True)
    metrics.add_argument("--budgets", type=int, nargs="+")
    metrics.add_argument("--detectors", type=int, default=32)
    metrics.add_argument("--channel", choices=tuple(POLARIZATION_OFFSETS), default="0")
    metrics.add_argument("--iterations", type=int, default=100)
    metrics.add_argument("--starts", type=int, default=3)
    metrics.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.block < 0:
            parser.error("--block must be nonnegative")
        prepare(args.output, args.block, args.plot, args.suite, append=args.append)
        return
    if min(*(args.budgets or []), args.detectors, args.iterations, args.starts) < 1:
        parser.error("Budgets, detectors, iterations and starts must be positive")
    summary = score(args.captures, sorted(set(args.budgets)) if args.budgets else None, args.detectors,
                    args.channel, args.iterations, args.starts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, summary)
    if args.plot:
        plot_curves(args.output.with_suffix(".png"), summary)
    print(f"Scored {len(args.captures)} captures with {len(summary['common_detector_ids'])} "
          f"of {args.detectors} detector rows on common support. Results in {args.output}")


if __name__ == "__main__":
    main()
