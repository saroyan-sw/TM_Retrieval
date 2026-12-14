"""Replay saved lab predictions and build the detailed speckle benchmark PDF."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy.stats import rankdata


INK = '#142637'
MUTED = '#465969'
TEAL = '#115c61'
RULE = '#bbd2d4'
PALE = '#edf5f5'
MASK = '#495e72'
SEED = 20261208
BASELINE = ('reference', 'train_mean_intensity')
NAMES = {
    'prgamp': 'prGAMP', 'prsamp': 'prSAMP', 'prvbem': 'prVBEM', 'prvamp': 'prVAMP',
    'gs50': 'GS-50', 'gs100': 'GS-100', 'wf50': 'WF-50', 'wf500': 'WF-500',
    'phaselift': 'PhaseLift', 'phasemax': 'PhaseMax', 'train_mean_intensity': 'Train mean',
    'phaselift_zero': 'PhaseLift (zero)', 'phasemax_random': 'PhaseMax (random anchor)',
}

FAMILIES = (
    (('prgamp',), 'prGAMP',
     ('Predict the field', 'Update using\nmeasured magnitudes', 'Pass corrections back\nto all coefficients'),
     'prGAMP passes approximate estimates between the optical model and the brightness measurements. '
     'It updates all coefficients together, then repeats the process with damping to stabilize the updates.'),
    (('prsamp',), 'prSAMP',
     ('Start from prVBEM', 'Update one coefficient\nat a time', 'Keep the lowest\ntraining-residual fit'),
     'prSAMP starts with a prVBEM estimate. It visits coefficients in a sweep, applying each change before '
     'working on the next coefficient. The lab implementation retains the iterate with the best training fit.'),
    (('prvbem',), 'prVBEM',
     ('Estimate missing\nfield phases', 'Update coefficient\nmeans and variances', 'Update the\nnoise estimate'),
     'prVBEM alternates between estimating the unknown output phases and updating the complex coefficients. '
     'It uses distributions to represent uncertainty and updates the noise estimate from the training data.'),
    (('prvamp',), 'prVAMP',
     ('Use the SVD of the\nSLM pattern matrix', 'Estimate the field\nfrom magnitudes', 'Exchange vector\nestimates'),
     'prVAMP alternates between a linear step that uses the SLM pattern matrix and a nonlinear step that '
     'uses the measured magnitudes. It passes vectors of estimates and uncertainty between those steps.'),
    (('gs50', 'gs100'), 'Gerchberg–Saxton',
     ('Predict the complex\nfield', 'Use measured amplitude\nand current phase', 'Fit coefficients with\na pseudoinverse'),
     'Gerchberg–Saxton predicts a field, keeps its current phase, and replaces its amplitude with the '
     'measured one. It then finds the coefficients that best fit that revised field. The nominal GS-50 '
     'and GS-100 configurations use 50 and 100 iterations.'),
    (('wf50', 'wf500'), 'Wirtinger Flow',
     ('Build a spectral\nstarting estimate', 'Calculate the camera\nintensity error', 'Take a complex\ngradient step'),
     'Wirtinger Flow starts with an estimate built from the probes and measured intensities. It changes '
     'the complex coefficients in the direction that reduces intensity error, using a normalized operator '
     'and adaptive steps in this run. WF-50 and WF-500 specify nominal iteration caps.'),
    (('phaselift',), 'PhaseLift',
     ('Represent coefficient\nproducts in a matrix', 'Fit a positive\nsemidefinite matrix', 'Extract a vector\nfrom its leading mode'),
     'PhaseLift estimates a matrix of coefficient products, making the predicted intensities linear in '
     'that matrix. The solver fits those intensities with a positive semidefinite constraint and trace '
     'penalty, then extracts a complex coefficient vector from the leading eigenpair.'),
    (('phasemax',), 'PhaseMax',
     ('Build a spectral\nanchor', 'Apply the measured\namplitude bounds', 'Choose a vector guided\nby the anchor'),
     'PhaseMax starts from a spectral direction estimated from the training data. It searches for a '
     'coefficient vector aligned with that direction while enforcing bounds derived from the measured amplitudes.'),
)


@dataclass(frozen=True)
class Metric:
    key: str
    name: str
    short: str
    digits: int
    higher: bool
    description: str


METRICS = (
    Metric('mse', 'Amplitude mean squared error', 'Amp MSE', 4, False,
           'Mean squared difference between predicted and measured square-root counts, pooled over pixels and probes.'),
    Metric('residual', 'Relative amplitude residual', 'Amp residual', 4, False,
           'Square root of the pooled squared amplitude error divided by the sum of measured intensities. '
           'It gives the same order as amplitude MSE on this common measurement set.'),
    Metric('mae', 'Intensity mean absolute error', 'Intensity MAE', 3, False,
           'Mean absolute predicted-minus-measured brightness difference in raw camera counts, pooled over all pairs.'),
    Metric('pearson', 'Pearson intensity correlation', 'Pearson r', 4, True,
           'Median across probes of the linear correlation across matched pixels. It compares the bright and dark '
           'pattern and is invariant to a positive gain and an additive offset within a frame.'),
    Metric('spearman', 'Spearman rank correlation', 'Spearman ρ', 4, True,
           'Median across probes of the Pearson correlation of the brightness ranks. Equal counts receive average ranks.'),
    Metric('concordance', 'Lin’s concordance correlation', 'Lin CCC', 4, True,
           'Median across probes of twice the covariance divided by the sum of both variances and the squared mean '
           'difference. It rewards matching brightness levels and spread as well as correlation.'),
    Metric('bias', 'Mean intensity bias', 'Bias (counts)', 3, False,
           'Mean predicted minus measured intensity, in raw counts. Negative values indicate dimmer predictions. '
           'The ranking uses distance from zero and displays the signed value.'),
    Metric('cpu', 'Median per-detector solver CPU time', 'CPU s', 4, False,
           'CPU time in seconds from the saved run. Solver initialization is included. Shared preparation time '
           'is listed in the algorithm results. Small differences can reflect timer resolution.'),
)


def label(key):
    arm, method = key
    if arm == 'matched':
        return {'gs50': 'GS', 'wf50': 'WF'}.get(method, NAMES[method])
    return NAMES[method]


def moments(reference, predicted):
    ref_mean, pred_mean = (np.nanmean(values, axis=1) for values in (reference, predicted))
    a, b = reference - ref_mean[:, None], predicted - pred_mean[:, None]
    v1, v2, covariance = (np.nanmean(values, axis=1) for values in (a*a, b*b, a*b))
    scale = np.sqrt(v1*v2)
    denom = v1 + v2 + (ref_mean - pred_mean)**2
    pearson = np.divide(covariance, scale, out=np.full_like(scale, np.nan), where=scale > 0)
    ccc = np.divide(2*covariance, denom, out=np.full_like(denom, np.nan), where=denom > 0)
    return pearson, ccc


def replay(run, extra_runs=()):
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    info = json.loads((run / 'data_info.json').read_text(encoding='utf-8'))
    config = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    groups = {(g['arm'], g['method']): g for g in summary['lab']}
    with (run / 'lab_data.npz').open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
        if digest.hexdigest() != info['data_sha256']:
            raise ValueError('The camera data cache differs from the saved run.')
    with np.load(run / 'lab_data.npz', allow_pickle=False) as data:
        frames, ids, probe_ids = (data[k] for k in ('test_frames', 'detector_ids', 'test_indices'))
        measured = data['test_intensity'].astype(float)
        valid = data['test_valid']
        design = data['test_X']
        intensity = data['train_intensity']
        train_valid = data['train_valid']
        baseline_counts = np.sum(intensity, where=train_valid, axis=0) / train_valid.sum(axis=0)
        baseline = np.broadcast_to(baseline_counts, measured.shape)
    np.testing.assert_array_equal(frames.reshape(len(frames), -1)[:, ids], measured)
    predictions = {}
    for folder in (run, *extra_runs):
        if folder != run:
            other = json.loads((folder / 'data_info.json').read_text(encoding='utf-8'))
            if other['data_sha256'] != info['data_sha256'] or other['source_sha256'] != info['source_sha256']:
                raise ValueError(f'{folder} uses a different capture or set of detectors.')
            other_summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            extra_groups = {(g['arm'], g['method']): g for g in other_summary['lab'] if g['arm'] != BASELINE[0]}
            if groups.keys() & extra_groups.keys():
                raise ValueError(f'{folder} repeats a solver configuration.')
            groups.update(extra_groups)
        with np.load(folder / 'estimates.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['detector_ids'], ids)
            for key in groups:
                name = '__'.join(key)
                if name in saved:
                    predictions[key] = np.abs(design @ saved[name].T)**2
    predictions[BASELINE] = baseline
    # Every ranking and gallery uses common support across all saved configurations.
    common = valid & np.logical_and.reduce([np.isfinite(p) for p in predictions.values()])
    if predictions.keys() != groups.keys():
        raise ValueError('Missing coefficients for a saved solver configuration.')
    reference = np.where(common, measured, np.nan)
    reference_ranks = rankdata(reference, axis=1, nan_policy='omit')
    energy = np.nansum(reference, axis=1)
    if (energy <= 0).any():
        raise ValueError('Every gallery frame needs positive camera energy on the common support.')
    order = np.random.default_rng(SEED).permutation(len(reference))
    results = {}
    for key, predicted in predictions.items():
        intensity = np.where(common, predicted, np.nan)
        error = intensity - reference
        sse = np.nansum((np.sqrt(intensity) - np.sqrt(reference))**2, axis=1)
        rho, ccc = moments(reference, intensity)
        ranks = rankdata(intensity, axis=1, nan_policy='omit')
        spearman, _ = moments(reference_ranks, ranks)
        residual = np.sqrt(sse / energy)
        best = np.lexsort((probe_ids, residual))[:5]
        worst = np.lexsort((probe_ids, -residual))[:5]
        random = order[~np.isin(order, np.r_[best, worst])][:5]
        assert len(np.unique(np.r_[best, worst, random])) == 15
        group = groups[key]
        scores = dict(mse=sse.sum()/common.sum(), residual=np.sqrt(sse.sum()/energy.sum()),
                      mae=np.nanmean(np.abs(error)), bias=np.nanmean(error), pearson=np.nanmedian(rho),
                      spearman=np.nanmedian(spearman), concordance=np.nanmedian(ccc),
                      cpu=group.get('solve_cpu_seconds', {}).get('median'))
        if common.sum() == group['test']['observations']:
            np.testing.assert_allclose([scores['mse'], scores['residual']],
                                       [group['test']['amplitude_mse'], group['test']['relative_residual']],
                                       rtol=1e-10, atol=1e-12)
        similarity = dict(pearson=rho, spearman=spearman, concordance=ccc)
        quartiles = {name: np.nanpercentile(values, [25, 75]) for name, values in similarity.items()}
        results[key] = dict(scores=scores, group=group, predicted=intensity, r=rho,
                            frame_residual=residual, picks=(best, worst, random), quartiles=quartiles,
                            gallery_intensity=predicted[[best, worst, random]],
                            abs_error_95=float(np.nanpercentile(np.abs(error), 95)),
                            test_pairs=int(common.sum()), scored_rows=int(common.any(axis=0).sum()))
    gray = plt.get_cmap('gray')
    scale = Normalize(0, max(1., np.percentile(frames, 99.5)))
    return info, config, results, (frames, ids, probe_ids, common, reference, gray, scale)


def page(title, subtitle):
    fig = plt.figure(figsize=(15, 10), facecolor='white')
    fig.add_artist(Rectangle((.05, .967), .90, .004, transform=fig.transFigure, color=TEAL))
    fig.text(.05, .915, title, fontsize=26, color=INK, weight='bold')
    fig.text(.05, .877, subtitle, fontsize=11, color=MUTED)
    return fig


def save(pdf, fig):
    fig.add_artist(Rectangle((.05, .043), .90, .001, transform=fig.transFigure, color=RULE))
    fig.text(.05, .023, 'LAB TRANSMISSION-MATRIX BENCHMARK', fontsize=8, color=MUTED)
    fig.text(.95, .023, str(pdf.get_pagecount() + 1), ha='right', fontsize=9, color=MUTED)
    pdf.savefig(fig, dpi=180)
    plt.close(fig)


def paragraph(fig, x, y, content, width=114, size=12):
    fig.text(x, y, fill(content, width), fontsize=size, color=INK, va='top', linespacing=1.45)


def table(fig, rect, headers, rows, widths, size=11, highlight=()):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    output = ax.table(cellText=rows, colLabels=headers, colWidths=widths,
                      cellLoc='right', colLoc='right', bbox=(0, 0, 1, 1))
    output.auto_set_font_size(False)
    output.set_fontsize(size)
    for (i, j), cell in output.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(TEAL if i == 0 else '#dbecec' if i in highlight else PALE if i % 2 else '#f7fafb')
        cell.get_text().set_color('white' if i == 0 else INK)
        if i == 0:
            cell.get_text().set_weight('bold')
        if j == 0:
            cell.get_text().set_ha('left')


def number(value, digits=4):
    return '—' if value is None or not np.isfinite(value) else f'{value:.{digits}f}'


def rank_key(results, key, metric):
    value = results[key]['scores'][metric.key]
    if value is None or not np.isfinite(value):
        return np.inf
    return abs(value) if metric.key == 'bias' else -value if metric.higher else value


def cover(pdf, info, config, results, common, has_dense_example):
    fig = page('Transmission-matrix retrieval on our lab data',
               f"{Path(info['capture'].replace(chr(92), '/')).name}  •  Measured reference-free calibration and held-out prediction")
    panels = ((f"{info['train_probes']:,}", 'training patterns'),
              (f"{info['test_probes']:,}", 'held-out patterns'),
              (f"{len(info['detector_ids']):,}", 'scored camera pixels'),
              (f'{common.sum():,}', 'scored test measurements'))
    for index, (value, name) in enumerate(panels):
        left = .05 + index*.232
        fig.add_artist(Rectangle((left, .711), .204, .114, transform=fig.transFigure, color=PALE))
        fig.text(left+.016, .763, value, fontsize=27, color=TEAL, weight='bold')
        fig.text(left+.016, .733, name, fontsize=11, color=MUTED)
    nominal = [key for key in results if key[0] == 'nominal']
    best = min(nominal, key=lambda key: results[key]['scores']['residual'])
    gs = results['nominal', 'gs50']['scores']
    ref = results[BASELINE]['scores']
    paragraph(fig, .05, .665, f"{label(best)} achieved the lowest nominal pooled test amplitude residual "
              f"({results[best]['scores']['residual']:.4f}). GS-50 was close at {gs['residual']:.4f}, with a "
              f"median per-pattern Pearson correlation of {gs['pearson']:.3f}. The train-mean baseline "
              f"had a residual of {ref['residual']:.4f}.")
    paragraph(fig, .05, .568, 'Each algorithm fits one complex coefficient vector per camera pixel from 3,000 '
              'known SLM patterns and the recorded brightness. The fitted TM then predicts speckle for the '
              '500 held-out patterns. The comparison evaluates agreement with the recorded camera frames. '
              'Direct coefficient accuracy would require a separately measured complex TM.')
    fig.text(.05, .438, 'Contents', fontsize=14, weight='bold', color=TEAL)
    first = 3
    for index, (methods, family, _, _) in enumerate(FAMILIES):
        x, y = (.05 if index < 4 else .38), .398 - (index % 4)*.048
        fig.text(x, y, f'{first:02d}   {family}', fontsize=11, color=INK)
        first += 1 + 2*sum(key[1] in methods for key in results)
    if has_dense_example:
        fig.text(.71, .398, f'{first:02d}   GS-50 camera-wide example', fontsize=11, color=INK)
    first += has_dense_example
    fig.text(.71, .350, f'{first:02d}   Rankings by metric', fontsize=11, color=INK)
    fig.text(.71, .302, f'{first+len(METRICS):02d}   All metrics', fontsize=11, color=INK)
    nominal_gamp = results.get(('nominal', 'prgamp'))
    matched_gamp = results.get(('matched', 'prgamp'))
    if nominal_gamp and matched_gamp:
        start = nominal_gamp['scores']['residual']
        end = matched_gamp['scores']['residual']
        paragraph(fig, .05, .193, f'prGAMP’s test residual moved from {start:.4f} in the nominal run to '
                  f'{end:.4f} in the matched run. The ranked tables also show how a model can preserve the '
                  'relative brightness pattern while shifting its overall intensity.', width=126, size=11)
    paragraph(fig, .05, .111, f"{len(config['tasks'])} saved configurations. The nominal arm uses method-specific "
              f"iteration caps and {config['cpu_limits_seconds']['nominal']:g} CPU seconds per pixel. The matched "
              f"arm uses a {config['cpu_limits_seconds']['matched']:g}-second cap and a "
              f"{config['matched_iterations']:,}-iteration ceiling across the eight methods run in that arm.",
              width=127, size=10)
    save(pdf, fig)


def protocol_page(pdf, info, common, scale):
    fig = page('From SLM commands to a speckle comparison',
               'Calibration uses paired SLM patterns and camera readings. Test predictions use the fixed fitted TM.')
    lines = (
        ('Input and output',
         f"The 8 × 8 SLM grid contributes {info['input_modes']} input modes. A stored command sets a unit-magnitude "
         f"complex field with phase 2π × command / {info['levels_per_2pi']}. Each camera pixel contributes one "
         'intensity reading per pattern. The output is one estimated complex TM row per selected pixel. '
         'Predicted brightness is the squared magnitude of the field predicted by the TM.'),
        ('Supported measurements',
         f"The {info['frame_shape'][0]} × {info['frame_shape'][1]} camera crop contains "
         f"{info['train_clean_detector_count']:,} pixels with complete unclipped training records. The run sampled "
         f"{len(info['detector_ids'])} of those. All configurations use the common held-out support. "
         f"The camera ceiling is {info['adc_max']} counts. "
         f"{common.size-common.sum():,} test reading falls outside that support."),
        ('Reading the galleries',
         'The first panel shows the full recorded camera frame. The next two are compact grids of the same '
         'sampled camera pixels, ordered by camera row and column. Compare each tile in the measured grid with '
         'the tile in the same position in the predicted grid. The following page shows the difference '
         f'at each tile. Blue-gray marks an excluded reading. Brightness uses 0–{scale.vmax:.0f} counts.'),
        ('Choosing the examples',
         'For each saved configuration, the five lowest and five highest per-pattern relative amplitude residuals '
         'define the best and worst cases. Probe ID breaks ties. The five random cases come from the remaining '
         f'probes, using one reproducible permutation with seed {SEED}. Gallery labels also give Pearson r.'),
        ('Reading the rankings',
         'MSE and relative residual compare amplitudes. MAE and bias compare raw counts. Pearson, Spearman and '
         'Lin concordance compare spatial brightness across matched locations within each exposure. Their summaries '
         'are medians over the held-out exposures. Results describe performance on this capture.'),
    )
    for index, (heading, body) in enumerate(lines):
        y = .810 - .141*index
        fig.text(.05, y, heading, fontsize=14, color=TEAL, weight='bold')
        paragraph(fig, .05, y-.031, body, width=135)
    save(pdf, fig)


def method_page(pdf, family, steps, explanation, entries, results, config):
    fig = page(family, 'One complex TM row per detector. The same held-out comparison follows for each saved configuration.')
    for index, step in enumerate(steps):
        x = .055 + index*.306
        fig.add_artist(FancyBboxPatch((x, .690), .274, .122, boxstyle='round,pad=0.006,rounding_size=.015',
                                      transform=fig.transFigure, facecolor=PALE, edgecolor=RULE))
        fig.text(x+.137, .751, step, ha='center', va='center', fontsize=15, color=TEAL, weight='bold')
        if index:
            fig.add_artist(FancyArrowPatch((x-.030, .751), (x-.008, .751), transform=fig.transFigure,
                                           arrowstyle='-|>', mutation_scale=15, color=TEAL))
    paragraph(fig, .055, .652, explanation, width=127, size=13)
    rows = []
    for key in entries:
        group = results[key]['group']
        score = results[key]['scores']
        ceiling = config['nominal_iterations'][key[1]] if key[0] == 'nominal' else config['matched_iterations']
        rows.append((label(key), key[0].title(), f'{ceiling:,}',
                     number(group['train']['relative_residual']), number(score['residual']),
                     number(score['mse']), number(score['pearson']), number(score['concordance']),
                     number(score['cpu']), f"{group['finite']}/{group['attempted']}"))
    table(fig, [.05, .47-.055*len(rows), .90, .055*(len(rows)+1)],
          ('Configuration', 'Arm', 'Iter. cap', 'Train res.', 'Test res.', 'Test MSE', 'Pearson', 'Lin CCC',
           'CPU s', 'Finite rows'), rows, (.15, .105, .085, .095, .095, .095, .095, .095, .09, .095))
    fig.text(.05, .258, 'Recorded solver outcomes', fontsize=13, color=TEAL, weight='bold')
    for i, key in enumerate(entries):
        group = results[key]['group']
        statuses = ', '.join(f"{n} {status.replace('_', ' ')}" for status, n in group['statuses'].items())
        prepare = number(group.get('prepare_cpu_seconds', {}).get('median'))
        iters = number(group.get('iterations', {}).get('median'), 1)
        paragraph(fig, .05, .226-i*.045, f'{label(key)} ({key[0]}). {statuses}. Median recorded iterations {iters}. '
                  f'Shared preparation CPU time {prepare} s.', width=141, size=10)
    save(pdf, fig)


def gallery(pdf, key, record, camera):
    frames, ids, probes, _, measured, cmap, scale = camera
    fig = page(f'{label(key)} · {key[0].title()} speckle predictions',
               f'The camera panel is the full frame. The next two grids show the same {len(ids)} sampled camera pixels.')
    fig.text(.05, .841, 'Match tiles by position. Blue-gray marks an excluded reading. Labels show residual / Pearson r.',
             fontsize=10, color=MUTED)
    bar = fig.add_axes([.735, .838, .155, .013])
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), cax=bar,
                 orientation='horizontal', extend='max', ticks=[0, 50, 100])
    bar.tick_params(labelsize=8, length=2)
    fig.text(.904, .839, 'counts', fontsize=8, color=MUTED)
    tile_cols = 8
    tile_rows = (len(ids) + tile_cols - 1)//tile_cols
    tile_map = cmap.with_extremes(bad=MASK)
    for block, (title, images) in enumerate(zip(('Best 5', 'Worst 5', 'Random 5'), record['picks'], strict=True)):
        top = .785 - .244*block
        fig.text(.05, top, title, fontsize=14, weight='bold', color=TEAL)
        for j, index in enumerate(images):
            left = .05 + .182*j
            fig.text(left+.086, top-.033, f"Probe {probes[index]}  •  {record['frame_residual'][index]:.3f} / "
                     f"{number(record['r'][index], 3)}", ha='center', fontsize=9, color=INK)
            for k, (offset, width, caption) in enumerate(((0, .052, 'Full camera'),
                                                         (.056, .057, 'Measured grid'),
                                                         (.117, .057, 'Predicted grid'))):
                x = left + offset
                height = .118 if k == 0 else .082
                ax = fig.add_axes([x, top-.119-height/2, width, height])
                if k == 0:
                    ax.imshow(frames[index], cmap=cmap, norm=scale, interpolation='nearest')
                else:
                    values = measured[index] if k == 1 else record['predicted'][index]
                    tiles = np.full((tile_rows, tile_cols), np.nan)
                    tiles.ravel()[:len(ids)] = values
                    ax.imshow(tiles, cmap=tile_map, norm=scale, interpolation='nearest', aspect='auto')
                    ax.set_xticks(np.arange(tile_cols + 1) - .5, minor=True)
                    ax.set_yticks(np.arange(tile_rows + 1) - .5, minor=True)
                    ax.grid(which='minor', color='#6f8696', alpha=.6, linewidth=.35)
                    ax.tick_params(which='minor', bottom=False, left=False)
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                fig.text(x+width/2, top-.200, caption, ha='center', fontsize=7.5, color=MUTED)
    save(pdf, fig)


def difference_scale(results):
    percentiles = [model['abs_error_95'] for key, model in results.items() if key != BASELINE]
    return max(5., 5*np.ceil(np.median(percentiles)/5))


def difference_gallery(pdf, title, model, camera, limit):
    frames, ids, probes, _, measured, _, _ = camera
    full_camera = len(ids) == np.prod(frames.shape[1:])
    fig = page(f'{title} · pixel-by-pixel difference',
               'Predicted brightness minus measured brightness in camera counts. Probe IDs match the preceding gallery.')
    fig.text(.05, .840, 'Blue is darker than measured. Red is brighter. Gray marks excluded readings.',
             fontsize=10, color=MUTED)
    cmap = plt.get_cmap('RdBu_r').with_extremes(bad='#a3a5ae')
    scale = Normalize(-limit, limit)
    bar = fig.add_axes([.722, .836, .172, .014])
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), cax=bar, orientation='horizontal',
                 extend='both', ticks=(-limit, 0, limit))
    bar.tick_params(labelsize=8, length=2)
    fig.text(.908, .839, 'counts', fontsize=8, color=MUTED)
    for block, (heading, indices) in enumerate(zip(('Best 5', 'Worst 5', 'Random 5'), model['picks'], strict=True)):
        top = .788 - .237*block
        fig.text(.05, top, heading, fontsize=14, color=TEAL, weight='bold')
        for column, index in enumerate(indices):
            left = .05 + .182*column
            difference = model['predicted'][index] - measured[index]
            mae = np.nanmean(np.abs(difference))
            outside = np.count_nonzero(np.abs(difference) > limit)
            fig.text(left+.086, top-.033, f'Probe {probes[index]}  •  MAE {mae:.1f} counts',
                     ha='center', fontsize=9, color=INK)
            if full_camera:
                image = np.full(frames.shape[1:], np.nan)
                image.ravel()[ids] = difference
            else:
                rows = (len(ids) + 7)//8
                image = np.full((rows, 8), np.nan)
                image.ravel()[:len(ids)] = difference
            ax = fig.add_axes([left+.016, top-.184, .14, .138])
            ax.imshow(image, cmap=cmap, norm=scale, interpolation='nearest')
            ax.set_axis_off()
            fig.text(left+.086, top-.201, f'{outside:,} beyond the color scale',
                     ha='center', fontsize=8, color=MUTED)
    paragraph(fig, .05, .079, 'The shared color limit uses the median of the configurations’ 95th-percentile '
              'absolute errors. Scores use the original values.',
              width=155, size=9)
    save(pdf, fig)


def rankings(pdf, results, *, display_name=label):
    arms = tuple(dict.fromkeys(key[0] for key in results if key != BASELINE))
    for metric in METRICS:
        show_quartiles = metric.key in results[BASELINE]['quartiles']
        direction = 'Higher is better.' if metric.higher else 'Lower is better.'
        fig = page(metric.name, 'Closer to zero ranks higher.' if metric.key == 'bias' else direction)
        paragraph(fig, .05, .831, metric.description, width=124)
        for index, arm in enumerate(arms):
            left = .05 + index*.46
            fig.text(left, .727, f'{arm.title()} budget', fontsize=15, color=TEAL, weight='bold')
            keys = sorted([key for key in results if key[0] == arm or key == BASELINE],
                          key=lambda key: rank_key(results, key, metric))
            rows, highlights = [], []
            for rank, key in enumerate(keys, 1):
                value = results[key]['scores'][metric.key]
                group = results[key]['group']
                row = (display_name(key), 'Reference' if key == BASELINE else 'Fit', number(value, metric.digits))
                if show_quartiles:
                    q1, q3 = results[key]['quartiles'][metric.key]
                    row += (f'{number(q1, 3)} to {number(q3, 3)}',)
                rows.append((*row, f"{results[key]['scored_rows']}/{group['attempted']}"))
                if rank == 1 or key == BASELINE:
                    highlights.append(rank)
            height = .045*(len(rows)+1)
            headers = ('Configuration', 'Type', metric.short, 'Middle 50%', 'Scored rows') if show_quartiles else (
                'Configuration', 'Type', metric.short, 'Scored rows')
            widths = (.24, .176, .165, .245, .174) if show_quartiles else (.34, .20, .22, .24)
            table_width = .69 if len(arms) == 1 else .44
            table(fig, [left, .694-height, table_width, height], headers, rows, widths, highlight=highlights)
        paragraph(fig, .05, .112, 'The train-mean reference predicts a constant per-pixel brightness estimated from '
                  'training frames. Each arm is ordered using the full-precision metric values.', width=126, size=10)
        save(pdf, fig)


def all_metrics(pdf, results, *, display_name=label):
    fig = page('All benchmark metrics',
               'Sorted by pooled test amplitude MSE within each budget. Similarity columns summarize spatial agreement per pattern.')
    keys = [key for arm in ('nominal', 'matched', 'reference')
            for key in sorted((key for key in results if key[0] == arm), key=lambda k: rank_key(results, k, METRICS[0]))]
    rows = [(display_name(key), key[0].title(), *(number(results[key]['scores'][metric.key], metric.digits)
                                           for metric in METRICS),
             f"{results[key]['test_pairs']:,}") for key in keys]
    headers = ('Configuration', 'Budget', *(metric.short for metric in METRICS), 'Test pairs')
    table(fig, [.05, .119, .90, .708], headers, rows,
          (.144, .067, .087, .091, .091, .08, .08, .079, .10, .071, .09), size=9.6,
          highlight=tuple(i for i, key in enumerate(keys, 1) if i == 1 or key[0] != keys[i-2][0]))
    paragraph(fig, .05, .091, 'Intensity MAE and bias are in raw camera counts. CPU time is the median per fitted '
              'detector. A dash marks timing that does not apply to the reference.', width=142, size=9)
    save(pdf, fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/lab_model_benchmark'))
    parser.add_argument('--output', type=Path, default=Path('docs/results/lab_speckle_benchmark_report.pdf'))
    args = parser.parse_args()
    plt.rcParams['pdf.fonttype'] = 42
    info, config, results, camera = replay(args.run)
    limit = difference_scale(results)
    dense = args.run / 'lab_held_out_camera_images.png'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output, metadata={'Title': 'Lab transmission-matrix and speckle benchmark'}) as pdf:
        cover(pdf, info, config, results, camera[3], dense.is_file())
        protocol_page(pdf, info, camera[3], camera[-1])
        for methods, family, steps, explanation in FAMILIES:
            entries = [key for key in results if key[1] in methods]
            method_page(pdf, family, steps, explanation, entries, results, config)
            for key in entries:
                gallery(pdf, key, results[key], camera)
                difference_gallery(pdf, f'{label(key)} · {key[0].title()}', results[key], camera, limit)
        if dense.is_file():
            fig = page('GS-50 comparison across the camera crop',
                       'Supplementary fit on 7,525 usable camera pixels, displayed for three held-out patterns.')
            ax = fig.add_axes([.15, .077, .70, .782])
            ax.imshow(plt.imread(dense))
            ax.set_axis_off()
            save(pdf, fig)
        rankings(pdf, results)
        all_metrics(pdf, results)
        print(f'Wrote {pdf.get_pagecount()} pages to {args.output}.')


if __name__ == '__main__':
    main()
