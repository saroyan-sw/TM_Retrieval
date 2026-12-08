"""Build a printable companion to the lab benchmark notebook."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


INK = '#1d2939'
MUTED = '#475467'
BLUE = '#176284'
ORANGE = '#a4451c'


def new_page(title, subtitle):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor='white')
    fig.text(.06, .934, title, fontsize=25, weight='bold', color=INK)
    fig.text(.06, .885, subtitle, fontsize=11, color=MUTED)
    return fig


def value(number, digits=3):
    return '—' if number is None or not np.isfinite(number) else f'{number:.{digits}f}'


def group_table(fig, rect, arm, groups, baseline):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set_title(arm.title(), loc='left', fontsize=14, weight='bold', color=INK, pad=9)
    headers = ('Model', 'Train RAR', 'Test RAR', 'Test MSE', 'Scored', 'CPU s')
    body = []
    for group in groups:
        train, test = group.get('train', {}), group.get('test', {})
        body.append((group['method'], value(train.get('relative_residual')),
                     value(test.get('relative_residual')), value(test.get('amplitude_mse')),
                     f"{test.get('evaluated', 0)}/{group['attempted']}",
                     value(group.get('solve_cpu_seconds', {}).get('median'))))
    if baseline:
        train, test = baseline['train'], baseline['test']
        body.append(('Mean intensity', value(train.get('relative_residual')),
                     value(test.get('relative_residual')), value(test.get('amplitude_mse')),
                     f"{test.get('evaluated', 0)}/{baseline['attempted']}", '—'))
    table = ax.table(cellText=body, colLabels=headers, loc='upper center', cellLoc='right',
                     colWidths=(.28, .15, .15, .15, .15, .12), bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(BLUE if row == 0 else '#edf4f7' if row % 2 else '#f8fafc')
        cell.get_text().set_color('white' if row == 0 else INK)
        if row == 0:
            cell.get_text().set_weight('bold')
        if column == 0:
            cell.get_text().set_ha('left')


def overview(pdf, metadata, groups, baseline):
    capture = Path(metadata['capture']).stem
    fig = new_page('Transmission-matrix benchmark on lab data',
                   f"{capture}  •  {metadata['input_modes']} input modes  •  "
                   f"{metadata['train_probes']:,} training probes  •  {metadata['test_probes']:,} held-out probes")
    group_table(fig, [.06, .37, .425, .43], 'nominal', groups['nominal'], baseline)
    group_table(fig, [.52, .37, .42, .43], 'matched', groups['matched'], baseline)
    notes = (
        'RAR is the pooled relative amplitude residual. MSE is the pooled amplitude mean squared error in camera counts. '
        'Lower is better.\n'
        'Scores use valid observations where a model returned a finite estimate. Scored counts use all selected detectors.\n'
        'CPU seconds are per-detector solver medians and include initialization. Operator preparation is recorded separately.\n'
        'Nominal uses the corrected iterations with the original measured 35-second cap. Matched permits 2,000 iterations\n'
        'and 8 CPU seconds per detector. Both use the corrected solvers. The mean-intensity baseline uses training counts.'
    )
    fig.text(.06, .315, notes, fontsize=10, color=MUTED, va='top', linespacing=1.55)
    for index, (arm, results) in enumerate(groups.items()):
        fully_scored = [row for row in results if row.get('test', {}).get('evaluated') == row['attempted']
                        and row['test'].get('relative_residual') is not None]
        if fully_scored:
            best = min(fully_scored, key=lambda row: row['test']['relative_residual'])
            fig.text(.06, .142 - index*.038, f"{arm.title()} lowest test RAR among fully scored fits is "
                     f"{value(best['test']['relative_residual'], 4)} ({best['method']}).", fontsize=10, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def outcomes(pdf, groups, rows, baseline):
    fig = new_page('Performance across detector positions',
                   'Each dot is one detector’s held-out relative amplitude residual. The line marks the pooled train-only baseline.')
    baseline_score = baseline['test']['relative_residual']
    shared_axis = None
    for i, arm in enumerate(('nominal', 'matched')):
        ax = fig.add_axes([.13 + .465*i, .16, .345, .64], sharex=shared_axis)
        shared_axis = ax
        labels = []
        for j, group in enumerate(groups[arm]):
            method = group['method']
            scores = [row['test']['relative_residual'] for row in rows if row['arm'] == arm
                      and row['method'] == method and row.get('test')
                      and row['test'].get('relative_residual') is not None]
            labels.append(f"{method} ({len(scores)}/{group['attempted']})")
            ax.scatter(scores, j + .13*np.sin(np.arange(len(scores))), s=13, color=BLUE, alpha=.48)
            if scores:
                pooled = group['test']['relative_residual']
                ax.plot(pooled, j, marker='D', color=INK, markersize=5)
        ax.axvline(baseline_score, linestyle='--', color=ORANGE, linewidth=1.4)
        ax.set(yticks=range(len(labels)), yticklabels=labels, title=arm.title(), xlabel='Relative amplitude residual')
        ax.invert_yaxis()
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.2)
    fig.text(.06, .062, 'Diamonds are pooled model scores. Detector-level scores and the pooled baseline can have different energy weights.',
             fontsize=9, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def prediction_examples(pdf, run, rows):
    indexed = {(row['arm'], row['method'], row['detector']): row for row in rows}
    paired = [row for row in rows if row['arm'] == 'nominal' and row['method'] == 'prgamp'
              and row.get('test') and indexed.get(('matched', 'prgamp', row['detector']), {}).get('test')]
    fixed_points = [row for row in rows if row['arm'] == 'matched' and row['method'] == 'prvamp'
                    and row['status'] == 'fixed_point_tolerance' and row.get('test')]
    if not paired or not fixed_points:
        return
    outlier = max(paired, key=lambda row: row['test']['relative_residual'])
    fixed = max(fixed_points, key=lambda row: row['test']['relative_residual'])
    fig = new_page('Two detector-level examples',
                   'Each point compares a measured amplitude and a model prediction for the same held-out probe.')
    with np.load(run / 'lab_data.npz', allow_pickle=False) as data:
        X, Y, valid = (data[f'test_{name}'] for name in ('X', 'Y', 'valid'))
        ids = data['detector_ids'].tolist()
    with np.load(run / 'estimates.npz', allow_pickle=False) as coefficients:
        for index, (example, keys) in enumerate((
            (outlier, [('nominal', 'prgamp'), ('matched', 'prgamp')]),
            (fixed, [('matched', 'prvamp'), ('nominal', 'gs50')]),
        )):
            detector = example['detector']
            position = ids.index(detector)
            mask = valid[:, position]
            observed = Y[mask, position]
            ax = fig.add_axes([.085 + index*.46, .28, .375, .48])
            highest = observed.max()
            for (arm, method), color in zip(keys, (ORANGE, BLUE)):
                trial = indexed.get((arm, method, detector))
                if not trial or not trial.get('test'):
                    continue
                predicted = np.abs(X[mask] @ coefficients[f'{arm}__{method}'][position])
                highest = max(highest, predicted.max())
                label = f"{method} {arm}  ({value(trial['test']['relative_residual'])} RAR)"
                ax.scatter(observed, predicted, s=12, alpha=.37, color=color, label=label)
            ax.plot([0, highest], [0, highest], '--', linewidth=1, color=MUTED)
            ax.set(xlabel='Observed amplitude (√counts)', ylabel='Predicted amplitude (√counts)',
                   title=f'Detector {detector}', xlim=(-.02*highest, 1.03*highest), ylim=(-.02*highest, 1.03*highest))
            ax.legend(loc='upper left', fontsize=8, frameon=False)
            ax.spines[['top', 'right']].set_visible(False)
    fig.text(.06, .15, 'The diagonal represents exact prediction. The labels report a relative residual over this detector’s valid test probes.',
             fontsize=10, color=MUTED)
    samp = [row for row in rows if row['method'] == 'prsamp' and row['finite']]
    if samp and all(row.get('best_iteration') == 0 for row in samp):
        fig.text(.06, .102, f'prSAMP retained the prVBEM initialization as its best iterate in all {len(samp)} returned fits.',
                 fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def scoring(pdf, metadata, groups):
    detector_count = len(metadata['detector_ids'])
    camera_count = metadata['raw_detector_count']
    nominal, matched = (sum(row['attempted'] for row in groups[arm]) for arm in ('nominal', 'matched'))
    fig = new_page('What the measurements can establish',
                   'The benchmark calibrates one coefficient vector per detector and scores predictions on the same camera session.')
    sections = [
        ('Inputs and predictions',
         'A probe is a vector of 64 commanded SLM phase levels. The acquisition decoder maps each level to a\n'
         'unit complex phasor. Each fit estimates 64 complex coefficients for one raw camera pixel. A held-out probe\n'
         'predicts amplitude as the magnitude of the complex field, and predicts intensity by squaring that magnitude.'),
        ('Observation mask and pooling',
         f'The benchmark fits {detector_count} train-clean detector positions sampled across the {camera_count:,}-pixel camera ROI. '
         'The original\ntrain and test splits are kept. Camera ceiling hits are masked per observation. Amplitude MSE divides\n'
         'the squared error sum by the number of valid observations. RAR divides the error sum by observed amplitude\n'
         'energy, then takes the square root. Detailed results include solver status, coverage, iterations and timing.'),
        ('Run coverage',
         f'{nominal} nominal detector fits and {matched} matched detector fits were planned. The notebook shows numerical failures,\n'
         'returned estimates at iteration or time limits, and the per-detector and per-probe error distributions.'),
        ('Reference metrics',
         'The lab capture supplies camera intensities and SLM commands. A complex reference transmission matrix or\n'
         'known object images would be needed to score coefficient NMSE, phase-aware recovery rates, or image sign\n'
         'accuracy. The measured residuals describe same-session intensity prediction under the acquisition model.'),
    ]
    y = .81
    for heading, paragraph in sections:
        fig.text(.06, y, heading, fontsize=13, weight='bold', color=INK, va='top')
        fig.text(.06, y-.049, paragraph, fontsize=11, color=MUTED, va='top', linespacing=1.4)
        y -= .183
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/lab_model_benchmark'))
    args = parser.parse_args()
    run = args.run
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if summary['completion']['attempted'] != summary['completion']['recorded']:
        parser.error('Finish recording all planned fits before generating the report.')
    with gzip.open(run / 'trials.jsonl.gz', 'rt', encoding='utf-8') as archive:
        rows = [json.loads(line) for line in archive]
    groups = {arm: [row for row in summary['lab'] if row['arm'] == arm]
              for arm in ('nominal', 'matched')}
    if not all(groups.values()):
        parser.error('The report needs both the nominal and matched arms.')
    baseline = next(row for row in summary['lab'] if row['method'] == 'train_mean_intensity')
    destination = run / 'lab_benchmark_report.pdf'
    with PdfPages(destination, metadata={'Title': 'Transmission-matrix benchmark on lab data'}) as pdf:
        overview(pdf, summary['metadata'], groups, baseline)
        outcomes(pdf, groups, rows, baseline)
        prediction_examples(pdf, run, rows)
        scoring(pdf, summary['metadata'], groups)
    print(destination)


if __name__ == '__main__':
    main()
