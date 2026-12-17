"""Run Meadowlark layout and acquisition-order comparisons through a shared material."""

import argparse
from pathlib import Path

import numpy as np

from run_slm_geometry import (BASE_PROTOCOL, HARDWARE, REGIONAL_BUDGETS, estimate_prefix, protocol_definitions,
                              regional_training)
from tmbench.acquisition.capture import layout_for, mode_batch_indices, read_json
from tmbench.acquisition.patterns import LEVELS_PER_2PI, levels_to_field
from tmbench.acquisition.spatial import draw_material, expose, mode_projection
from tmbench.fit import write_json


MODELS = {"iid": (0, 0), "gaussian": (280, 0), "correlated": (0, 32), "gaussian_correlated": (280, 32)}
CORE = ("lab_grid", "full_panel_64_tight", "full_panel_16_tight", "full_panel_04_tight",
        "center_64_medium", "top_left_64_medium", "top_right_64_medium", "bottom_left_64_medium",
        "bottom_right_64_medium", "ring_64_medium", "perturbed_ring_64_strong", "random_64_1",
        "gap_4_128_ordered", "gap_4_512_ordered", "size_032", "size_120")
REGIONAL = ("regional_alternating", "regional_grouped", "regional_mixed")
STATIC_BUDGETS = (100, 200, 400, 600)
EXAMPLES = ("lab_grid", "perturbed_ring_64_strong", "full_panel_16_tight", "full_panel_04_tight", REGIONAL[0])
CURVES = ("lab_grid", "full_panel_16_tight", "full_panel_04_tight", "top_right_64_medium",
          "ring_64_medium", "perturbed_ring_64_strong")


def layouts_for(hardware):
    baseline = read_json(BASE_PROTOCOL)
    all_layouts = {"lab_grid": layout_for(hardware, baseline)}
    for suite in ("geometry", "spatial", "factorial", "placement", "regional"):
        for name, (_, pattern, _) in protocol_definitions(suite).items():
            all_layouts[name] = layout_for(hardware, {"pattern": {**baseline["pattern"], **pattern}})
    return all_layouts


def paired_commands(train_count, test_count, modes, seed):
    """Share columns across layouts and keep the two-mode train and test phases disjoint."""
    rng = np.random.default_rng(seed)
    relative = rng.permutation(LEVELS_PER_2PI)
    train = rng.integers(0, LEVELS_PER_2PI, size=(train_count, modes), dtype=np.uint8)
    test = rng.integers(0, LEVELS_PER_2PI, size=(test_count, modes), dtype=np.uint8)
    train_offsets = np.resize(relative[test_count:], train_count)
    train[:, 1] = (train[:, 0].astype(int) + train_offsets) % LEVELS_PER_2PI
    test[:, 1] = (test[:, 0].astype(int) + relative[:test_count]) % LEVELS_PER_2PI
    return train, test


def residual(predicted, observed):
    denominator = np.linalg.norm(observed)
    return float(np.linalg.norm(predicted - observed) / denominator) if denominator else None


def score_budget(train, train_counts, test, counts, expected, truth, ids, budget, args, bridge=None):
    top = 2**args.adc_bits - 1
    train_counts = train_counts[:budget, ids].astype(float)
    observed = np.sqrt(counts[:, ids].astype(float))
    oracle = np.sqrt(expected[:, ids])
    estimates, fit_time = estimate_prefix(train[:budget], np.sqrt(train_counts), train_counts < top,
                                          ids, args.iterations, args.starts,
                                          bridge[:budget] if bridge is not None else None)
    fitted = np.array([estimate is not None for estimate in estimates])
    valid = counts[:, ids][:, fitted] < top
    info = dict(probes=budget, probes_per_mode=budget / (train.shape[1] - 1),
                detectors_fitted=int(fitted.sum()), fit_seconds=fit_time, held_out_observations=int(valid.sum()),
                joint_training_probes=None if bridge is None else int(bridge[:budget].sum()),
                measured_amplitude_error=None, clean_amplitude_error=None, oracle_measured_error=None,
                phase_aligned_tm_error=None)
    if not valid.any():
        return info
    matrix = np.column_stack([estimate for estimate in estimates if estimate is not None])
    prediction = np.abs(test @ matrix)
    expected_amp = oracle[:, fitted]
    true_modes, fitted_modes = truth[:-1, ids[fitted]], matrix[:-1]
    overlap = np.sum(fitted_modes.conj() * true_modes, axis=0)
    phase = np.divide(overlap, np.abs(overlap), out=np.ones_like(overlap), where=np.abs(overlap) > 0)
    info.update(measured_amplitude_error=residual(prediction[valid], observed[:, fitted][valid]),
                clean_amplitude_error=residual(prediction[valid], expected_amp[valid]),
                oracle_measured_error=residual(expected_amp[valid], observed[:, fitted][valid]),
                phase_aligned_tm_error=residual(fitted_modes * phase, true_modes))
    return info


def simulation(args, layouts):
    suites = {"core": CORE, "all": [name for name in layouts if name not in REGIONAL], "regional": REGIONAL}
    names = args.conditions or suites[args.suite]
    camera_shape = (args.camera_side, args.camera_side)
    pixels = int(np.prod(camera_shape))
    ids = np.linspace(0, pixels - 1, args.fit_detectors, dtype=int)
    has_regional = any(name in REGIONAL for name in names)
    budgets = sorted(set(args.budgets or (REGIONAL_BUDGETS if has_regional else STATIC_BUDGETS)))
    regional_frames = REGIONAL_BUDGETS[-1]
    if has_regional and budgets[-1] > regional_frames:
        raise ValueError("The regional schedules define only 800 calibration exposures")
    train_count = regional_frames if has_regional else budgets[-1]
    modes = max(layouts[name].n_modes for name in names)
    args.output.mkdir(parents=True, exist_ok=False)
    trials, previews = [], {}
    example_model = args.models[-1]
    matrices = {model: {} for model in args.models}
    for model in args.models:
        beam_sigma, blur_pixels = MODELS[model]
        projections = {name: mode_projection(layouts[name], args.input_grid, beam_sigma)
                       for name in set(names) | {"lab_grid"}}
        matrices[model] = dict(beam_amplitude_sigma_pixels=beam_sigma, blur_sigma_pixels=blur_pixels)
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            train_codes, test_codes = paired_commands(train_count, args.test_probes, modes, [seed, 1])
            material = draw_material(projections["lab_grid"], pixels, args.input_grid,
                                     blur_pixels * args.input_grid / layouts["lab_grid"].slm_height,
                                     args.mean_counts, args.background_fraction, seed)
            print(f"{model} · material seed {seed} · {len(names)} layouts", flush=True)
            for name in names:
                layout = layouts[name]
                n = layout.n_modes
                effective = material.effective_tm(projections[name])
                truth = np.vstack((effective, material.background))
                test_levels = test_codes[:, :n]
                test = levels_to_field(test_levels)
                bridge, extra_arrays = None, {}
                if name in REGIONAL:
                    schedule = regional_training(name, repeat)
                    ranges = schedule["mode_batches"]
                    indices, active = mode_batch_indices(regional_frames, n, ranges, schedule["batch_order"])
                    _, canonical_active = mode_batch_indices(regional_frames, n, ranges, list(range(len(ranges))))
                    train_levels = train_codes[:, :n]
                    train = levels_to_field(train_levels, canonical_active)
                    bridge = active.all(axis=1)
                    extra_arrays = dict(train_active_modes=active, train_probe_index=indices)
                else:
                    train_levels = train_codes[:budgets[-1], :n]
                    train = levels_to_field(train_levels)
                # Generate regional noise in canonical order so grouped and alternating captures
                # see the same measurements in a different order.
                _, raw_train = expose(train, effective, material.background, np.random.default_rng([seed, 2]),
                                      read_noise=args.read_noise, adc_bits=args.adc_bits)
                if name in REGIONAL:
                    train_levels, train, raw_train = train_levels[indices], train[indices], raw_train[indices]
                expected, raw_test = expose(test, effective, material.background, np.random.default_rng([seed, 3]),
                                            read_noise=args.read_noise, adc_bits=args.adc_bits)
                design = np.column_stack((train, np.ones(len(train))))
                test_design = np.column_stack((test, np.ones(len(test))))
                curve = [score_budget(design, raw_train, test_design, raw_test, expected, truth, ids, m, args, bridge)
                         for m in budgets]
                gram = effective @ effective.conj().T
                stable_rank = np.trace(gram).real / np.linalg.eigvalsh(gram)[-1]
                top = 2**args.adc_bits - 1
                trials.append(dict(model=model, material_seed=seed, condition=name, effective_tm_shape=[n, pixels],
                                   active_slm_pixels=layout.describe()["active_area_per_mode"] * n,
                                   effective_tm_stable_rank=float(stable_rank),
                                   mean_expected_camera_counts=float(expected.mean()),
                                   clipped_train_fraction=float((raw_train == top).mean()),
                                   clipped_test_fraction=float((raw_test == top).mean()), curve=curve))
                if model == example_model and repeat == 0 and name in EXAMPLES:
                    folder = args.output / "examples"
                    folder.mkdir(exist_ok=True)
                    np.savez_compressed(folder / f"{name}.npz", train_levels=train_levels, test_levels=test_levels,
                                        train_camera=raw_train.reshape(-1, *camera_shape),
                                        test_camera=raw_test.reshape(-1, *camera_shape),
                                        test_expected=expected.reshape(-1, *camera_shape),
                                        effective_tm=effective, background=material.background, **extra_arrays)
                    if name == REGIONAL[0]:
                        for label, mask in (("Top right", ~active[:, 64:].any(axis=1)),
                                            ("Bottom left", ~active[:, :64].any(axis=1)),
                                            ("Both regions", bridge)):
                            index = np.flatnonzero(mask)[0]
                            levels = np.where(active[index], train_levels[index], np.nan)
                            previews[label] = (name, levels, raw_train[index].reshape(camera_shape).copy())
                    else:
                        previews[name.replace("_", " ").capitalize()] = (
                            name, test_levels[0], raw_test[0].reshape(camera_shape).copy())
    settings = vars(args).copy()
    settings["output"] = str(settings["output"])
    settings["budgets"] = budgets
    summary = dict(settings=settings, latent_tm_shape=[args.input_grid**2, pixels],
                   camera_shape=list(camera_shape), detectors_used_for_fit=ids.tolist(),
                   models=matrices, trials=trials)
    write_json(args.output / "summary.json", summary)
    if args.plot:
        plot_simulation(args.output, summary, layouts, previews, example_model)
    print(f"Wrote {len(trials)} synthetic material/layout trials to {args.output}", flush=True)


def plot_simulation(output, summary, layouts, previews, example_model):
    import matplotlib.pyplot as plt

    from plot_lab_phase_probes import phase_legend, phase_panel, show_phase, turn_off_ticks

    if previews:
        fig, axes = plt.subplots(2, len(previews), figsize=(max(8, 3.3 * len(previews)), 6.5), squeeze=False)
        fig.subplots_adjust(left=.075, right=.98, top=.79, bottom=.19, wspace=.13, hspace=.22)
        fig.suptitle("One synthetic material, several SLM bases", fontsize=17)
        which = ("Sample calibration exposures" if any(name in REGIONAL for name, _, _ in previews.values())
                 else "First held-out exposure")
        fig.text(.5, .89, f"{which} · {example_model.replace('_', ' ')}", ha="center")
        upper = max(1, float(np.percentile(np.stack([frame for _, _, frame in previews.values()]), 99)))
        for column, (label, (name, levels, frame)) in enumerate(previews.items()):
            sample = show_phase(axes[0, column], phase_panel(layouts[name], levels))
            axes[0, column].set_title(f"{label}\n{np.isfinite(levels).sum()} commanded phases", fontsize=10)
            image = axes[1, column].imshow(frame, cmap="gray", vmin=0, vmax=upper, interpolation="nearest")
            turn_off_ticks(axes[1, column])
            axes[1, column].set_xlabel(f"Mean {frame.mean():.1f} counts", fontsize=9)
        axes[0, 0].set_ylabel("SLM phase")
        axes[1, 0].set_ylabel("Synthetic camera")
        phase_legend(fig, sample, [.12, .10, .35, .022])
        fig.colorbar(image, cax=fig.add_axes([.56, .10, .35, .022]), orientation="horizontal").set_label("Camera counts")
        fig.savefig(output / "simulated_camera.png", dpi=160)
        plt.close(fig)

    trials = summary["trials"]
    choices = [name for name in CURVES if any(t["condition"] == name for t in trials)]
    if not choices:
        choices = list(dict.fromkeys(t["condition"] for t in trials))[:6]
    models = list(summary["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(4.7 * len(models), 4), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, model in zip(axes[0], models):
        for name in choices:
            curves = [t["curve"] for t in trials if t["condition"] == name and t["model"] == model]
            probes, medians = [], []
            for points in zip(*curves):
                errors = [p["clean_amplitude_error"] for p in points if p["clean_amplitude_error"] is not None]
                probes.append(points[0]["probes"])
                medians.append(float(np.median(errors)) if errors else np.nan)
            ax.plot(probes, medians, marker="o", label=name.replace("_", " "))
        ax.set_title(model.replace("_", " ").capitalize())
        ax.set_xlabel("Training exposures")
        ax.grid(alpha=.2)
        ax.legend(fontsize="small")
    axes[0, 0].set_ylabel("Relative amplitude error vs. clean synthetic camera")
    fig.savefig(output / "simulation_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("core", "all", "regional"), default="core")
    parser.add_argument("--conditions", nargs="+", help="Run only the named geometry protocols")
    parser.add_argument("--models", choices=tuple(MODELS), nargs="+", default=("iid", "gaussian_correlated"))
    parser.add_argument("--input-grid", type=int, default=64)
    parser.add_argument("--camera-side", type=int, default=32)
    parser.add_argument("--fit-detectors", type=int, default=16)
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument("--test-probes", type=int, default=96)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mean-counts", type=float, default=120)
    parser.add_argument("--read-noise", type=float, default=1.5)
    parser.add_argument("--background-fraction", type=float, default=.05)
    parser.add_argument("--adc-bits", type=int, choices=(8, 10, 12, 16), default=12)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if min(args.input_grid, args.camera_side, args.fit_detectors, *(args.budgets or []),
           args.test_probes, args.iterations, args.starts, args.repeats) <= 0:
        parser.error("Grid sizes, probe budgets, solver settings, and repeats must be positive")
    if not 1 <= args.fit_detectors <= args.camera_side**2 or args.test_probes >= LEVELS_PER_2PI:
        parser.error("Fit detectors must fit inside the camera and test probes must leave two-mode training phases")
    if (args.seed < 0 or not np.all(np.isfinite([args.mean_counts, args.read_noise, args.background_fraction]))
            or args.mean_counts <= 0 or min(args.read_noise, args.background_fraction) < 0):
        parser.error("Use a nonnegative seed, positive exposure, and nonnegative noise and background")
    layouts = layouts_for(read_json(HARDWARE))
    if args.conditions and (len(set(args.conditions)) != len(args.conditions) or set(args.conditions) - layouts.keys()):
        parser.error("Condition names must be known and unique")
    if len(set(args.models)) != len(args.models):
        parser.error("Model names must be unique")
    simulation(args, layouts)


if __name__ == "__main__":
    main()
