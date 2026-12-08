"""Compare the completed lab benchmark with the archived Rice I12 runs."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import textwrap

from build_lab_benchmark_report import BLUE, INK, MUTED, ORANGE, new_page, value
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


LABELS = {
    'prgamp': 'prGAMP', 'prsamp': 'prSAMP', 'prvbem': 'prVBEM', 'prvamp': 'prVAMP',
    'gs50': 'GS-50', 'gs100': 'GS-100', 'wf50': 'WF-50', 'wf500': 'WF-500',
    'phaselift': 'PhaseLift', 'phasemax': 'PhaseMax',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def baseline(cache, digest):
    if hashlib.sha256(cache.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Cache differs from benchmark provenance: {cache}')
    with np.load(cache, allow_pickle=False) as data:
        train = data['train_Y']
        valid = data['train_valid']
        prediction = np.sqrt(np.where(valid, train**2, 0).sum(axis=0) / valid.sum(axis=0))
        result = {'shape': {split: data[f'{split}_X'].shape for split in ('train', 'test')},
                  'detectors': len(data['detector_ids'])}
        for split in ('train', 'validation', 'test'):
            if f'{split}_Y' not in data or not len(data[f'{split}_Y']):
                continue
            y, mask = data[f'{split}_Y'], data[f'{split}_valid']
            sse = np.sum((y - prediction)[mask]**2)
            result[split] = dict(relative_residual=float(np.sqrt(sse / np.sum(y[mask]**2))),
                                 amplitude_mse=float(sse / mask.sum()),
                                 evaluated=int(mask.any(axis=0).sum()), observations=int(mask.sum()))
        if 'train_intensity' in data:
            np.testing.assert_allclose(prediction**2, data['train_intensity'].mean(axis=0))
    return result


def index(document, key):
    return {(row['arm'], row['method']): row for row in document[key]}


def score(record, split='test'):
    return record.get(split, {}).get('relative_residual')


def small_table(fig, rect, headers, rows, widths, textsize=9, section_headers=()):
    axis = fig.add_axes(rect)
    axis.set_axis_off()
    table = axis.table(cellText=rows, colLabels=headers, cellLoc='right', colWidths=widths, bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(textsize)
    for (row, col), cell in table.get_celld().items():
        header_color = ORANGE if section_headers and col in section_headers else BLUE
        cell.set_edgecolor('white')
        cell.set_facecolor(header_color if row == 0 else '#ecf2f6' if row % 2 else '#f7f9fb')
        cell.get_text().set_color('white' if row == 0 else INK)
        cell.get_text().set_weight('bold' if row == 0 else 'normal')
        if col == 0:
            cell.get_text().set_ha('left')
    return table


def paragraph(fig, y, text, heading=None, *, width=118):
    if heading:
        fig.text(.06, y, heading, fontsize=12, weight='bold', color=INK, va='top')
        y -= .032
    lines = textwrap.wrap(text, width=width)
    fig.text(.06, y, '\n'.join(lines), fontsize=10, color=MUTED, va='top', linespacing=1.45)


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def overview(pdf, lab, rice, lab_ref, rice_ref):
    fig = new_page('Lab capture versus downloaded Rice data',
                   'Transmission-matrix prediction from measured probes • nominal and matched I12 budgets')
    lab_measure, rice_measure = score(lab_ref), score(rice_ref)
    nominal = [(method, score(lab['nominal', method]), score(rice['nominal', method])) for method in LABELS]
    lab_wins = sum(local < lab_measure for _, local, public in nominal)
    rice_wins = sum(public < rice_measure for _, local, public in nominal)
    paragraph(fig, .816, f'{lab_wins}/10 nominal lab configurations and {rice_wins}/10 nominal Rice configurations '
              'beat a constant prediction estimated from training intensities. The plot shows test error relative to '
              'that baseline on each dataset, so points left of the line improve on it.')

    ax = fig.add_axes([.17, .307, .77, .424])
    y = np.arange(len(nominal))
    ax.scatter([local/lab_measure for _, local, _ in nominal], y-.12, color=BLUE, s=30, label='Lab · corrected')
    ax.scatter([public/rice_measure for _, _, public in nominal], y+.12, color=ORANGE, s=28, marker='s',
               label='Rice · historical I12')
    ax.axvline(1, color=MUTED, linewidth=1.2, linestyle='--')
    ax.set(yticks=y, yticklabels=list(LABELS.values()), xlabel='Model test residual ÷ same-dataset baseline')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower right', frameon=False, fontsize=9)

    lab_train, lab_modes = lab_ref['shape']['train']
    rice_train, rice_modes = rice_ref['shape']['train']
    paragraph(fig, .225, f"Lab uses {lab_modes:,} complex random-phase modes, {lab_train:,} training probes and "
              f"{lab_ref['shape']['test'][0]:,} test probes. Rice I12 uses {rice_modes:,} signed real modes, "
              f"{rice_train:,} training probes, 1,920 validation probes and {rice_ref['shape']['test'][0]:,} test probes. "
              f"The respective test sets contain {lab_ref['test']['observations']:,} and "
              f"{rice_ref['test']['observations']:,} valid readings across separately selected detector sets.",
              'Measured setups')
    paragraph(fig, .111, 'Differences in optical setup, input dimension, probes, test size, and solver settings all '
              'affect these scores. The comparison describes the archived runs and their generalization to the '
              'held-out probes from each setup.')
    save(pdf, fig)


def comparison_table(pdf, arm, lab, rice, lab_ref, rice_ref):
    fig = new_page(f'{arm.capitalize()} budget • all measured configurations',
                   'Lower errors are better. CPU time is the median per-detector solve time in seconds.')
    methods = [method for method in LABELS if (arm, method) in rice]
    records = [(LABELS[method], lab[arm, method], rice[arm, method]) for method in methods]
    records.append(('Train mean intensity', lab_ref, rice_ref))
    rows = []
    for label, local, public in records:
        row = [label]
        for record in (local, public):
            test = record.get('test', {})
            rows_scored = test.get('evaluated', 0)
            attempted = record.get('attempted', record.get('detectors'))
            median_cpu = record.get('solve_cpu_seconds', {}).get('median')
            row += [value(score(record, 'train'), 4), value(score(record), 4),
                    value(test.get('amplitude_mse')), value(median_cpu), f'{rows_scored}/{attempted}']
        rows.append(row)
    metrics = ('Train RAR', 'Test RAR', 'Test MSE', 'CPU s', 'Scored')
    rect = [.06, .34, .88, .43]
    widths = (.175, *([.0825] * 10))
    table = small_table(fig, rect, ('Configuration', *metrics, *metrics), rows, widths, 8.7,
                        section_headers=range(6, 11))
    fig.text(.214, .795, 'Lab capture · corrected', fontsize=12, color=BLUE, weight='bold')
    fig.text(.577, .795, 'Rice phase SLM · historical I12', fontsize=12, color=ORANGE, weight='bold')
    for row_idx, (_, local, public) in enumerate(records[:-1], 1):
        for col, record, reference in [(2, local, lab_ref), (7, public, rice_ref)]:
            test_score = score(record)
            if test_score is not None and test_score < score(reference):
                table[row_idx, col].set_facecolor('#dbf1eb')
                table[row_idx, col].get_text().set_weight('bold')
    paragraph(fig, .29, 'RAR is the square root of the pooled squared amplitude error divided by measured '
              'amplitude energy. MSE divides the same squared error by the valid observation count. Compare '
              'MSE in the native count scale of each dataset. Scored counts refer to detectors. Green test '
              'cells beat the baseline.', 'Reading the table')
    if arm == 'nominal':
        paragraph(fig, .165, 'The target nominal CPU cap is 35 seconds per fit in both runs. Lab uses the '
                  'corrected solvers and larger convex iteration caps. Historical Rice used the original solver '
                  'settings. WF-500 and PhaseLift reached the CPU cap in Rice. The archived Rice validation '
                  f"baseline is {score(rice_ref, 'validation'):.4f}, below every nominal model’s validation score.")
    else:
        paragraph(fig, .165, 'The matched arm uses an 8-second target CPU cap and 2,000 iteration ceiling. Rice '
                  'prSAMP exhausted its budget during warm-up on all 32 detectors. Updates can overrun the cap '
                  'before the next budget check. The lab and Rice fits have very different matrix sizes, so the '
                  'measured times describe these workloads.')
    save(pdf, fig)


def case_studies(pdf, lab_run, lab, rice, revised, corrected_ref):
    fig = new_page('What changed with the repaired solvers',
                   'The public repair reran three nominal configurations on the same detectors and five test probes.')
    rows = [(LABELS[method], value(score(lab['nominal', method]), 4),
             value(score(rice['nominal', method]), 4), value(score(revised['nominal', method]), 4))
            for method in ('prgamp', 'prvbem', 'prvamp')]
    rows.append(('Train mean intensity', value(score(lab['reference', 'train_mean_intensity']), 4),
                 value(score(rice['nominal', 'train_mean_intensity']), 4), value(score(corrected_ref), 4)))
    small_table(fig, [.06, .60, .88, .204], ('Configuration', 'Corrected lab RAR', 'Historical Rice RAR',
                'Corrected Rice RAR'), rows, (.29, .225, .235, .25), 9.6)
    paragraph(fig, .555, 'The repaired Rice run used all 19,200 calibration probes, a healthy training-only '
              'variance pilot and a 14,400-second nominal CPU ceiling. prGAMP and prVBEM improved materially. '
              'Each corrected Rice model remained above the constant baseline.',
              'Rice repair result')
    with gzip.open(lab_run / 'trials.jsonl.gz', 'rt', encoding='utf-8') as stream:
        records = defaultdict(dict)
        for row in map(json.loads, stream):
            records[row['arm'], row['method']][row['detector']] = row
    nominal = records['nominal', 'prgamp']
    worst = max(nominal, key=lambda d: score(nominal[d]))
    longer = records['matched', 'prgamp'][worst]
    fixed = sum(row['status'] == 'fixed_point_tolerance' and np.isclose(score(row), 1)
                for row in records['matched', 'prvamp'].values())
    paragraph(fig, .428, f'Lab prGAMP detector {worst} fell from {score(nominal[worst]):.3f} to {score(longer):.3f} '
              f'after the higher iteration allowance. {fixed} matched prVAMP fits returned test residuals near '
              'one at a solver fixed point. Lab prSAMP retained its prVBEM warm start in all 64 tested fits.',
              'Lab failure and recovery cases')
    paragraph(fig, .306, 'GS-50 delivered nearly the same error as prSAMP at far lower CPU cost on the lab capture. '
              'WF-500 had the lowest historical Rice test residual among the solvers. The Rice validation and test '
              'baseline comparisons also show why the winning solver rank alone gives an incomplete picture.',
              'Interpreting the rankings')
    paragraph(fig, .179, 'Sources include the lab summary and detector trials, I12 Rice summary, and corrected '
              'Rice Bayesian summary. Both Rice baselines were recomputed from the verified run caches using '
              'only training intensities. This report covers the full-suite Rice phase-SLM dataset.',
              'Source and scoring scope')
    save(pdf, fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    results = args.root / 'docs' / 'results'
    runs = args.root / 'runs'
    lab_run = runs / 'lab_model_benchmark'
    lab_json = read_json(lab_run / 'summary.json')
    rice_json = read_json(results / 'i12_summary.json')
    revised_json = read_json(results / 'repair_measured_bayes_summary.json')
    lab = index(lab_json, 'lab')
    rice = index(rice_json, 'rice')
    revised = index(revised_json, 'rice')
    lab_ref = baseline(lab_run / 'lab_data.npz', lab_json['metadata']['data_sha256'])
    rice_ref = baseline(runs / 'i12' / 'rice_data.npz', rice_json['rice_pilot']['cache_sha256'])
    corrected_ref = baseline(runs / 'repair_measured_bayes' / 'rice_data.npz',
                             revised_json['rice_pilot']['cache_sha256'])
    np.testing.assert_allclose(score(lab_ref), score(lab['reference', 'train_mean_intensity']))
    rice['nominal', 'train_mean_intensity'] = rice_ref
    destination = lab_run / 'lab_vs_rice_report.pdf'
    with PdfPages(destination, metadata={'Title': 'Lab capture versus downloaded Rice data'}) as pdf:
        overview(pdf, lab, rice, lab_ref, rice_ref)
        for arm in ('nominal', 'matched'):
            comparison_table(pdf, arm, lab, rice, lab_ref, rice_ref)
        case_studies(pdf, lab_run, lab, rice, revised, corrected_ref)
    print(destination)


if __name__ == '__main__':
    main()
