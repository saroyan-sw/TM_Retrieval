"""Compare timed 32-pixel and full-camera fits on the same lab capture."""

import argparse
import json
from pathlib import Path

from matplotlib.colors import LogNorm
import numpy as np

import build_lab_speckle_report as report


BASE = report.BASELINE
BOOTSTRAP_SEED = 20261214
PHASE_PAIRS = (('phaselift', 'phaselift_zero'), ('phasemax', 'phasemax_random'))
FULL_LABELS = {
    'phaselift': 'PhaseLift · rank-one',
    'phaselift_zero': 'PhaseLift · zero',
    'phasemax': 'PhaseMax · spectral',
    'phasemax_random': 'PhaseMax · random',
}


def name(key):
    return FULL_LABELS.get(key[1], report.label(key))


def timing(path):
    with (path / 'timing.json').open(encoding='utf-8') as stream:
        sessions = json.load(stream)
    return sessions[0]['workers'], sum(run['total_wall_seconds'] for run in sessions), len(sessions)


def comparisons(full, sample, full_camera, sample_camera, clean_ids):
    _, ids, probes, valid, measured, _, _ = full_camera
    _, sampled_ids, sampled_probes, sampled_valid, sampled_measured, _, _ = sample_camera
    sample_columns = np.searchsorted(ids, sampled_ids)
    np.testing.assert_array_equal(ids[sample_columns], sampled_ids)
    np.testing.assert_array_equal(probes, sampled_probes)
    clean = np.isin(ids, clean_ids)
    available = np.flatnonzero(clean & valid.any(axis=0))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.stack([rng.choice(available, size=len(sampled_ids), replace=False) for _ in range(1000)])
    energy = np.nansum(measured, axis=0)
    result = {}
    for key, current in full.items():
        old = sample[key]
        amp_error = np.sqrt(current['predicted']) - np.sqrt(measured)
        squared = np.nansum(amp_error**2, axis=0)
        denom = energy[draws].sum(axis=1)
        intervals = np.percentile(np.sqrt(squared[draws].sum(axis=1)/denom), [2.5, 97.5])

        def residual(columns):
            return float(np.sqrt(squared[columns].sum()/energy[columns].sum()))

        paired = valid[:, sample_columns] & sampled_valid
        np.testing.assert_array_equal(measured[:, sample_columns][paired], sampled_measured[paired])
        predicted = current['predicted'][:, sample_columns][paired]
        repeated = old['predicted'][paired]
        detector_residual = np.sqrt(np.divide(squared, energy, out=np.full_like(energy, np.nan),
                                              where=energy > 0))
        worst = np.argsort(squared)[-10:][::-1]
        result[key] = dict(
            clean=residual(clean), had_clipped=residual(~clean),
            subset=residual(sample_columns), interval=intervals,
            shared_pairs=int(paired.sum()),
            same_predictions=bool(np.allclose(predicted, repeated, rtol=1e-8, atol=1e-8)),
            max_count_change=float(np.max(np.abs(predicted-repeated))),
            detector_residual=detector_residual, error_order=worst, error_fraction=squared/squared.sum(),
        )
    return result


def introduction(pdf, info, full, camera, counts):
    frames, ids, _, support, _, _, scale = camera
    best = min((key for key in full if key != BASE), key=lambda key: full[key]['scores']['residual'])
    result = full[best]['scores']
    n, rows, columns = frames.shape
    planned = sum(row['group']['attempted'] for key, row in full.items() if key != BASE)
    fitted = sum(row['group']['finite'] for key, row in full.items() if key != BASE)
    fig = report.page('Reference-free TM benchmark across the full camera',
                      'Lab random-phase capture • Nominal solver settings • Paired 32-pixel timing run')
    report.paragraph(fig, .05, .815,
                     f'{len(full)-1} solver configurations were tested at {len(ids):,} camera locations. '
                     f'{fitted:,} of {planned:,} fits produced finite TM rows. {name(best)} had the smallest '
                     f'pooled held-out amplitude residual ({result["residual"]:.4f}) on the common support.',
                     width=122)
    blocks = (
        ('Fit and test data',
         f'The saved crop is {rows} × {columns}. Each camera location has a separate TM row with '
         f'{info["input_modes"]} complex coefficients. The fit uses the same {info["train_probes"]:,} training '
         f'patterns and {n:,} held-out patterns as the original benchmark.'),
        ('Clipped readings',
         f'{info["raw_detector_count"]-info["train_clean_detector_count"]:,} pixels had at least one '
         f'training reading at the {info["adc_max"]}-count ceiling. We excluded {counts["train_clipped"]:,} '
         f'clipped training readings and fitted each pixel with {counts["train_min"]:,}–{counts["train_max"]:,} '
         f'patterns. We excluded {counts["test_clipped"]:,} clipped test readings. Rankings use '
         f'{support.sum():,} common test observations.'),
        ('Full-frame images',
         'The galleries pair each recorded speckle image with the corresponding model prediction. '
         'The following page shows their pixel-by-pixel signed brightness differences. '
         'Best and worst cases use the frame’s relative amplitude '
         f'residual. Random cases use the same seeded selection procedure as the 32-pixel report. '
         f'Brightness above {scale.vmax:.0f} counts uses the top display color.'),
        ('Predictive error',
         'The measured and predicted speckle intensities are compared at the same camera locations. '
         'Amplitude metrics use the square roots of the intensities. The predictive results test the TM on '
         'new patterns from this capture. Direct TM coefficient error requires a measured reference matrix.'),
    )
    for i, (title, description) in enumerate(blocks):
        y = .705 - i*.148
        fig.text(.05, y, title, fontsize=15, color=report.TEAL, weight='bold')
        report.paragraph(fig, .05, y-.032, description, width=130)
    report.save(pdf, fig)


def timing_page(pdf, full, sample, runs, workstation=None):
    subtitle = 'Same solver settings and single-threaded BLAS at both detector counts.'
    if workstation:
        subtitle += f'  •  {workstation["processor"]}, {workstation["logical_processors"]} logical CPUs'
    fig = report.page('Computation time across detector counts', subtitle)
    entries = [key for key in full if key != BASE]
    rows = []
    for key in entries:
        small, large = sample[key]['group'], full[key]['group']
        short = small['total_solve_cpu_seconds']
        long = large['total_solve_cpu_seconds']
        rows.append((name(key), report.number(short, 2), report.number(long, 2),
                     report.number(long/short, 1), report.number(small['solve_cpu_seconds']['median']),
                     report.number(large['solve_cpu_seconds']['median']),
                     report.number(large['total_preparation_cpu_seconds'], 2)))
    report.table(fig, [.05, .286, .90, .532],
                 ('Nominal configuration', '32 CPU s', 'Full CPU s', 'CPU ratio',
                  '32 median s/pixel', 'Full median s/pixel', 'Full prep CPU s'),
                 rows, (.22, .105, .115, .10, .15, .155, .155))
    summaries = []
    for description, small_path, full_path in runs:
        small_workers, small_wall, small_sessions = timing(small_path)
        full_workers, full_wall, full_sessions = timing(full_path)
        summaries.append(f'{description} took {small_wall:.1f} s for 32 pixels and '
                         f'{full_wall/60:.1f} min at full size, a {full_wall/small_wall:.1f}× wall-time ratio. '
                         f'Worker counts were {small_workers}/{full_workers}. Timed invocations were '
                         f'{small_sessions}/{full_sessions}.')
    for index, line in enumerate(summaries):
        report.paragraph(fig, .05, .254-index*.052, line, width=130, size=11)
    report.paragraph(fig, .05, .112, 'CPU seconds are summed over pixel solves and include solver initialization. '
                     'Preparation is shared where the probe matrices match and is listed separately. Wall time '
                     'includes input, starting workers, checkpointing, and writing the summary.', width=140, size=10)
    report.save(pdf, fig)


def sampling_page(pdf, full, sample, paired):
    fig = report.page('How well do 32 pixels represent the full-frame error?',
                      'Scores pool the same 500 held-out patterns and use the valid test readings.')
    keys = sorted(full, key=lambda key: full[key]['scores']['residual'])
    rows = []
    for key in keys:
        a, b = sample[key]['scores'], full[key]['scores']
        p = paired[key]
        rows.append((name(key), report.number(a['residual']), report.number(p['subset']),
                     report.number(b['residual']), f"{a['residual']-b['residual']:+.4f}",
                     report.number(a['pearson']), report.number(b['pearson']),
                     report.number(p['clean']), report.number(p['had_clipped'])))
    report.table(fig, [.05, .223, .90, .593],
                 ('Configuration', '32 residual', 'Full fit at 32', 'Full residual', '32 − full',
                  '32 Pearson', 'Full Pearson', 'Clean rows', 'Clipped in train'),
                 rows, (.214, .09, .105, .095, .08, .09, .09, .09, .146), size=10.5)
    identical = sum(item['same_predictions'] for key, item in paired.items() if key != BASE)
    comparable = {item['shared_pairs'] for item in paired.values()}
    max_difference = max(item['max_count_change'] for key, item in paired.items() if key != BASE)
    report.paragraph(fig, .05, .194, f'I replayed separately fitted and full-camera predictions at the original '
                     f'32 locations. {identical}/{len(full)-1} configurations matched to numerical tolerance on '
                     f'{min(comparable):,} shared test pairs. Maximum intensity difference across configurations '
                     f'was {max_difference:.3g} counts.', width=133, size=11)
    report.paragraph(fig, .05, .116, 'The last two columns give pooled residuals for full-camera detector '
                     'groups defined by the presence of any clipped training readings. Both groups use the '
                     'same held-out validity rule.', width=133, size=10.5)
    report.save(pdf, fig)


def intervals_page(pdf, full, sample, paired):
    fig = report.page('Sensitivity to the choice of 32 detector locations',
                      'Each interval summarizes 1,000 draws of 32 distinct pixels from the train-clean population.')
    keys = sorted((key for key in full if key != BASE), key=lambda key: full[key]['scores']['residual'])
    ax = fig.add_axes([.19, .18, .74, .65])
    for position, key in enumerate(keys):
        lo, hi = paired[key]['interval']
        ax.hlines(position, lo, hi, linewidth=4, color='#a5c8cc')
        ax.plot(full[key]['scores']['residual'], position, marker='D', color=report.TEAL, markersize=6)
        ax.plot(sample[key]['scores']['residual'], position, marker='o', color='#a34420', markersize=6)
    ax.plot([], [], marker='D', color=report.TEAL, linestyle='None', label='Full camera')
    ax.plot([], [], marker='o', color='#a34420', linestyle='None', label='Original 32 locations')
    ax.plot([], [], color='#a5c8cc', linewidth=4, label='Middle 95% of 32-pixel draws')
    ax.set(yticks=range(len(keys)), yticklabels=[name(key) for key in keys], xlabel='Pooled test amplitude residual')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.24)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncols=3, frameon=False)
    report.paragraph(fig, .05, .116, 'The intervals measure sampling variation within this capture. '
                     'Each draw uses the same test patterns and selects detector locations from the same pool '
                     'as the original sample.', width=132, size=11)
    report.save(pdf, fig)


def detector_tails_page(pdf, full, paired, camera, sampled_ids):
    frames, ids, _, _, _, _, _ = camera
    fig = report.page('When a few detector fits dominate the error',
                      'Per-pixel residuals pool over held-out patterns. The overall residual pools squared errors first.')
    keys = sorted(full, key=lambda key: full[key]['scores']['residual'])
    rows = []
    for key in keys:
        record = paired[key]
        median, p99 = np.nanpercentile(record['detector_residual'], [50, 99])
        fraction = record['error_fraction'][record['error_order']].sum()
        rows.append((name(key), report.number(median, 3), report.number(p99, 3), f'{fraction:.1%}'))
    report.table(fig, [.05, .235, .465, .578],
                 ('Configuration', 'Median', '99th pct.', 'Top 10 SSE share'),
                 rows, (.39, .16, .17, .28), size=9.8)
    # Show the configuration with the largest concentration of squared error.
    key = max((key for key in keys if key != BASE),
              key=lambda key: paired[key]['error_fraction'][paired[key]['error_order']].sum())
    record = paired[key]
    shape = frames.shape[1:]
    image = record['detector_residual'].reshape(shape)
    ax = fig.add_axes([.58, .232, .31, .57])
    positive = image[np.isfinite(image) & (image > 0)]
    bounds = LogNorm(np.min(positive), np.max(positive))
    plotted = ax.imshow(image, cmap='viridis', norm=bounds, interpolation='nearest')
    fig.colorbar(plotted, ax=ax, shrink=.74, label='Relative amplitude residual')
    sr, sc = np.unravel_index(sampled_ids, shape)
    ax.scatter(sc, sr, s=23, facecolors='none', edgecolors='white', linewidths=.65,
               label='Original 32')
    wr, wc = np.unravel_index(ids[record['error_order'][:2]], shape)
    ax.scatter(wc, wr, s=63, marker='x', color='#fef0a5', linewidths=1.3, label='Two largest SSEs')
    ax.set(title=f'{name(key)} across the camera', xlabel='Camera column', ylabel='Camera row')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncols=2, frameon=False, fontsize=8)
    first = record['error_order'][0]
    share = record['error_fraction'][first]
    top = record['error_fraction'][record['error_order']].sum()
    report.paragraph(fig, .05, .162, f'For {name(key)}, detector ID {ids[first]} contributes {share:.1%} of '
                     f'the squared amplitude error. The ten largest contributors account for {top:.1%}. '
                     f'The original sample contains {np.intersect1d(ids[record["error_order"]], sampled_ids).size} '
                     'of those ten detector locations.', width=130, size=10.5)
    report.save(pdf, fig)


def initialization_page(pdf, full, sample):
    fig = report.page('PhaseLift and PhaseMax initialization comparison',
                      'Pairs use the same detector locations, data masks, and nominal iteration and CPU caps.')
    rows = []
    for pair in PHASE_PAIRS:
        for method in pair:
            key = 'nominal', method
            a, b = sample[key], full[key]
            rows.append((name(key), report.number(a['scores']['residual']), report.number(b['scores']['residual']),
                         report.number(b['scores']['mse']), report.number(b['scores']['pearson']),
                         report.number(b['group']['total_solve_cpu_seconds'], 1),
                         f"{b['group']['finite']:,}/{b['group']['attempted']:,}"))
    report.table(fig, [.05, .52, .90, .27],
                 ('Initialization', '32 residual', 'Full residual', 'Full MSE', 'Full Pearson', 'Full CPU s',
                  'Finite full fits'), rows, (.224, .125, .125, .105, .12, .13, .171))
    explanations = (
        ('PhaseLift',
         'The seeded start builds a rank-one positive semidefinite matrix from a random complex direction. '
         'The zero start begins from the zero matrix. Backtracking, regularization, and the objective are identical.'),
        ('PhaseMax',
         'The spectral anchor is estimated from the known training probes and their recorded intensities. '
         'The random anchor is drawn using a reproducible seed. The anchor sets the direction used in the objective.'),
    )
    for index, (heading, body) in enumerate(explanations):
        y = .456 - index*.134
        fig.text(.05, y, heading, fontsize=14, color=report.TEAL, weight='bold')
        report.paragraph(fig, .05, y-.037, body, width=127)
    report.save(pdf, fig)


def dense_gallery(pdf, key, model, camera):
    frames, ids, probes, _, _, cmap, scale = camera
    fig = report.page(f'{name(key)} · measured and predicted speckle',
                      'Each pair shows the recorded camera image on the left and the full-size prediction on the right.')
    fig.text(.05, .842, 'Labels show amplitude residual / Pearson r. White includes values above the display scale.',
             fontsize=10, color=report.MUTED)
    bar = fig.add_axes([.735, .836, .155, .014])
    fig.colorbar(report.plt.cm.ScalarMappable(norm=scale, cmap=cmap), cax=bar,
                 orientation='horizontal', extend='max', ticks=[0, 50, 100])
    bar.tick_params(labelsize=8, length=2)
    fig.text(.905, .838, 'counts', fontsize=8, color=report.MUTED)
    display = cmap.with_extremes(bad=report.MASK)
    for block, (title, indices) in enumerate(zip(('Best 5', 'Worst 5', 'Random 5'), model['picks'], strict=True)):
        top = .789 - .246*block
        fig.text(.05, top, title, fontsize=14, weight='bold', color=report.TEAL)
        for col, probe in enumerate(indices):
            left = .05 + .182*col
            fig.text(left+.087, top-.031, f"Probe {probes[probe]}  •  {model['frame_residual'][probe]:.3f} / "
                     f"{report.number(model['r'][probe], 3)}", ha='center', fontsize=9, color=report.INK)
            predicted = np.full(frames.shape[1:], np.nan)
            predicted.ravel()[ids] = model['gallery_intensity'][block, col]
            for panel, (image, caption) in enumerate(((frames[probe], 'Measured'), (predicted, 'Predicted'))):
                x = left + panel*.089
                ax = fig.add_axes([x, top-.192, .085, .139])
                ax.imshow(image, cmap=display, norm=scale, interpolation='nearest')
                ax.set_axis_off()
                fig.text(x+.0425, top-.208, caption, ha='center', fontsize=8, color=report.MUTED)
    report.save(pdf, fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, default=Path('runs/lab_full_camera'))
    parser.add_argument('--sample', type=Path, default=Path('runs/lab_full_camera_32'))
    parser.add_argument('--phase-full', type=Path, default=Path('runs/lab_convex_starts_full'))
    parser.add_argument('--phase-sample', type=Path, default=Path('runs/lab_convex_starts_32'))
    parser.add_argument('--output', type=Path, default=Path('docs/results/lab_full_camera_benchmark.pdf'))
    args = parser.parse_args()
    info, config, full, camera = report.replay(args.full, (args.phase_full,))
    sample_info, _, sample, sample_camera = report.replay(args.sample, (args.phase_sample,))
    if info['source_sha256'] != sample_info['source_sha256'] or full.keys() != sample.keys():
        raise ValueError('Expected the same capture and configurations at both detector counts.')
    if len(camera[1]) != np.prod(camera[0].shape[1:]):
        raise ValueError('The full run must cover every camera location.')
    limit = report.difference_scale(full)
    with np.load(args.full / 'lab_data.npz', allow_pickle=False) as data:
        paired = comparisons(full, sample, camera, sample_camera, data['train_clean_ids'])
        train_valid = data['train_valid']
        per_pixel = train_valid.sum(axis=0)
        counts = dict(train_clipped=train_valid.size-train_valid.sum(), train_min=per_pixel.min(),
                      train_max=per_pixel.max(), test_clipped=np.count_nonzero(~data['test_valid']))
    report.plt.rcParams['pdf.fonttype'] = 42
    args.output.parent.mkdir(parents=True, exist_ok=True)
    timing_runs = (
        ('Eight standard configurations', args.sample, args.full),
        ('Four initialization configurations', args.phase_sample, args.phase_full),
    )
    machine_file = args.full / 'workstation.json'
    workstation = json.loads(machine_file.read_text(encoding='utf-8')) if machine_file.is_file() else None
    with report.PdfPages(args.output, metadata={'Title': 'Full-camera lab speckle benchmark'}) as pdf:
        introduction(pdf, info, full, camera, counts)
        timing_page(pdf, full, sample, timing_runs, workstation)
        sampling_page(pdf, full, sample, paired)
        intervals_page(pdf, full, sample, paired)
        detector_tails_page(pdf, full, paired, camera, sample_camera[1])
        initialization_page(pdf, full, sample)
        for methods, family, steps, explanation in report.FAMILIES:
            entries = [key for key in full if key[1] in methods or
                       (key[1] == 'phaselift_zero' and 'phaselift' in methods) or
                       (key[1] == 'phasemax_random' and 'phasemax' in methods)]
            if entries:
                report.method_page(pdf, family, steps, explanation, entries, full, config)
                for key in entries:
                    dense_gallery(pdf, key, full[key], camera)
                    report.difference_gallery(pdf, name(key), full[key], camera, limit)
        report.rankings(pdf, full, display_name=name)
        report.all_metrics(pdf, full, display_name=name)
        print(f'Wrote {pdf.get_pagecount()} pages to {args.output}.')


if __name__ == '__main__':
    main()
