"""Render the updated ICCP comparison and an audit of changes and paired results."""

import argparse
import base64
import csv
import gzip
from html import escape
from io import BytesIO
import json
from pathlib import Path
import statistics
import subprocess

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from tmbench.solvers.prvamp.utils import align_phase

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'docs/results'
RUNS = ROOT / 'runs'
PAPER = 'https://doi.org/10.1109/ICCPHOT.2017.7951483'
RICE = 'https://rice.app.box.com/v/TransmissionMatrices/'
METHODS = {
    'prgamp': 'prGAMP', 'prsamp': 'prSAMP', 'prvbem': 'prVBEM', 'prvamp': 'prVAMP',
    'gs50': 'GS-50', 'gs100': 'GS-100', 'wf50': 'WF-50', 'wf500': 'WF-500',
    'phaselift': 'PhaseLift', 'phasemax': 'PhaseMax',
}
STUDIES = {
    'ratio_gaussian_12': 'Complex Gaussian, noiseless',
    'noise_phase_1': 'Signed binary, field noise σ = 1',
    'noise_amplitude_1': 'Amplitude binary, field noise σ = 1',
}
PHASE_ONLY = 'phase_nmse'
CONJUGATE = 'phase_conjugation_nmse'
PHASE_OLD = 'iccp2017_phase_images_filtered'
PHASE_NEW = 'repair_phase_real'
PHASE_AUTHOR = 'repair_phase_author_final'
AMP_AUTHOR = 'repair_amplitude_author'
REPLAY = RUNS / 'report_paired_replay'

STYLE = """
@page { size: A4; margin: 15mm 17mm 14mm; }
* { box-sizing: border-box; }
body { margin: 0; font: 10.5pt/1.42 Cambria, Georgia, serif; color: #17242d; }
.page { position: relative; min-height: 265mm; padding-bottom: 10mm; break-after: page; }
.page:last-child { break-after: auto; }
header, footer, table, .eyebrow, .panel, .cards { font-family: 'Segoe UI', sans-serif; }
header, footer { display: flex; justify-content: space-between; color: #4f626d; font-size: 8pt; }
header { border-bottom: 1px solid #a7b6be; padding-bottom: 2mm; margin-bottom: 7mm; }
footer { position: absolute; bottom: 0; width: 100%; border-top: 1px solid #a7b6be; padding-top: 2mm; }
h1, h2, h3 { line-height: 1.13; margin: 0 0 3mm; color: #132f42; }
h1 { font-size: 27pt; max-width: 165mm; }
h2 { font-size: 21pt; }
h3 { font-size: 12.5pt; margin-top: 4mm; }
p { margin: 0 0 3mm; }
.eyebrow { color: #17675d; font-size: 8pt; font-weight: 700; text-transform: uppercase;
           letter-spacing: .1em; margin-bottom: 2mm; }
.lead { font-size: 12pt; color: #374e5d; margin-bottom: 5mm; }
.note { background: #eef4f4; border-left: 2px solid #397b71; padding: 3mm 4mm; margin: 4mm 0; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; line-height: 1.28; margin: 3mm 0 4mm; }
th, td { text-align: left; padding: 1.28mm 1.7mm; border-bottom: .5px solid #ccd6dc; vertical-align: top; }
th { background: #e8eff3; color: #163447; font-weight: 650; }
.matrix th:not(:first-child), .matrix td:not(:first-child) { text-align: right; }
.changes td:first-child { width: 21mm; }
.changes td:nth-child(2) { width: 65mm; }
figure { margin: 3mm 0 4mm; break-inside: avoid; }
figcaption, .small { color: #465b68; font-size: 9pt; line-height: 1.35; }
figcaption { margin-top: 2mm; }
.chart { width: 100%; display: block; }
.montage { display: grid; gap: 1.5mm 2mm; align-items: start; margin: auto; }
.panel { text-align: center; font-size: 8pt; line-height: 1.25; color: #213e4f; }
.panel img { width: 100%; display: block; aspect-ratio: 1; object-fit: contain; image-rendering: pixelated; }
.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3mm; margin: 5mm 0; }
.cards div { padding: 3mm; background: #eaf2f3; font-size: 8.5pt; }
.cards strong { display: block; color: #13434b; font-size: 20pt; line-height: 1.2; }
a { color: #155e83; }
"""


def read(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def trials(name):
    with gzip.open(RESULTS / name, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def numeric(value):
    return '—' if value is None else f'{value:.3g}'


def pct(value):
    return f'{value:.1%}'


def table(headers, rows, cls='matrix'):
    head = ''.join(f'<th scope="col">{escape(str(item))}</th>' for item in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(item))}</td>' for item in row) + '</tr>'
                   for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def figure(content, label, caption):
    return f'<figure>{content}<figcaption><b>{label}.</b> {caption}</figcaption></figure>'


def panel(values, label, lo, hi):
    image = np.rint(255 * np.clip((values - lo) / max(hi - lo, 1e-15), 0, 1)).astype(np.uint8)
    stream = BytesIO()
    Image.fromarray(image).save(stream, format='PNG')
    uri = base64.b64encode(stream.getvalue()).decode('ascii')
    return f'<div class="panel"><img src="data:image/png;base64,{uri}" alt="{escape(label)}">{escape(label)}</div>'


def montage(headings, cells, width):
    labels = ''.join(f'<div class="panel"><b>{escape(label)}</b></div>' for label in headings)
    return (f'<div class="montage" style="grid-template-columns:repeat({len(headings)},1fr);'
            f'width:{width}mm">{labels}{"".join(cells)}</div>')


class Report:
    def __init__(self, title, footer):
        self.title = title
        self.footer = footer
        self.pages = []

    def page(self, section, title, content):
        heading = 'h1' if not self.pages else 'h2'
        self.pages.append(f"""
<section class="page">
<header><span>TM RETRIEVAL</span><span>BENCHMARK STUDY · DECEMBER 2026</span></header>
<div class="eyebrow">{section}</div>
<{heading}>{title}</{heading}>
{content}
<footer><span>{self.footer}</span><span>{len(self.pages) + 1}</span></footer>
</section>""")

    def write(self, path):
        path.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8">'
                        f'<title>{self.title}</title><style>{STYLE}</style>'
                        f'<body>{"".join(self.pages)}</body></html>', encoding='utf-8')


def match_key(row):
    return (row['study'], row['method'], row['trial'], row['variance_policy'],
            tuple(row['seed']), row['modes'], row['patterns'], row['sigma'])


def median(rows, metric):
    values = [row[metric] for row in rows if row['finite'] and row.get(metric) is not None]
    return statistics.median(values) if values else None


def coverage(rows):
    return f'{sum(row["finite"] for row in rows)}/{len(rows)}'


def outcome(rows, metric, limit=.01):
    count = sum(row['finite'] and row.get(metric) is not None and row[metric] <= limit for row in rows)
    return f'{count}/{len(rows)}'


def median_pair(before, after, metric):
    return f'{numeric(median(before, metric))} → {numeric(median(after, metric))}'


class Evidence:
    def __init__(self):
        historical_rows = [row for row in trials('i12_trials.jsonl.gz') if row.get('study') in STUDIES]
        original = {match_key(row): row for row in historical_rows}
        if len(original) != len(historical_rows):
            raise ValueError('Duplicate historical checkpoints')
        self.new = read('repair_validation_final_summary.json')
        self.after = trials('repair_validation_final_trials.jsonl.gz')
        self.before = {match_key(row): original[match_key(row)]
                       for row in self.after if row['study'] in STUDIES}
        if len(self.before) != 170 or len(self.after) != 200:
            raise ValueError('Unexpected simulation archive coverage')
        self.bayes_old = self.nominal_rice(read('i12_summary.json'))
        self.bayes_new = self.nominal_rice(read('repair_measured_bayes_summary.json'))
        self.calibration = read('repair_matched_detector_comparison.json')
        self.phase_old = read(f'{PHASE_OLD}_summary.json')
        self.phase_new = read(f'{PHASE_NEW}_summary.json')['results']
        self.phase_author = read(f'{PHASE_AUTHOR}_summary.json')['results']
        self.amplitude = read(f'{AMP_AUTHOR}_summary.json')['results']
        self.replay = self.read_replay('matched_with_image_replay.json')
        self.convex50 = {study: self.read_replay(f'{study}_corrected50.json') for study in STUDIES}
        self.rescored_images = self.read_replay('phase_imaging_rescored.json')
        with (RESULTS / 'iccp2017_reproduction_data.csv').open(encoding='utf-8-sig', newline='') as stream:
            self.paper = list(csv.DictReader(stream))

    @staticmethod
    def read_replay(name):
        return json.loads((REPLAY / name).read_text(encoding='utf-8'))

    @staticmethod
    def nominal_rice(summary):
        return {row['method']: row for row in summary['rice'] if row['arm'] == 'nominal'}

    def paired(self, study, method, policy=None):
        policies = ('oracle', 'none') if policy is None else (policy,)
        after = [row for row in self.after if row['study'] == study and row['method'] == method
                 and row['variance_policy'] in policies]
        if len(after) != 5 or len({row['trial'] for row in after}) != 5:
            raise ValueError(f'Expected five checkpoints for {study}, {method}')
        return [self.before[match_key(row)] for row in after], after

    def paper_endpoint(self, method, item='Figure 3'):
        rows = [row for row in self.paper if row['paper_item'] == item
                and row['method'] == METHODS[method] and row['patterns'] == '3072'
                and float(row['noise_sigma']) == (0 if item == 'Figure 3' else 1)]
        if len(rows) != 1:
            return '—'
        row = rows[0]
        if 'baseline' in row['paper_reading']:
            return 'Baseline'
        if row['paper_reading'] == 'axis ceiling':
            return 'Axis ceiling'
        return f'≈ {float(row["paper_value"]):.3g}'


def reconstruction(directory, index, side, *, raw_real=False):
    with np.load(RUNS / directory / f'test_{index}.npz', allow_pickle=False) as saved:
        target = saved['target']
        estimate = saved['estimate']
    display = estimate.real if raw_real else align_phase(estimate, target).real
    return target.reshape((side, side), order='F'), display.reshape((side, side), order='F')


def gs_residual(directory, current_summary):
    protocol = current_summary['protocol']
    data = Path(protocol['data_path'])
    ids = np.asarray(protocol['detectors'])
    with np.load(RUNS / directory / 'gs.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['detector_ids'], ids)
        coefficients = saved['A']
    with h5py.File(data / 'XH_test.mat') as handle:
        targets = handle['XH_test'][...].T.astype(float) / 255
    with h5py.File(data / 'YH_squared_test.mat') as handle:
        amplitudes = np.sqrt(handle['YH_squared_test'][ids, :].T.astype(float))
    return float(np.linalg.norm(abs(targets @ coefficients.T) - amplitudes) / np.linalg.norm(amplitudes))


def phase_montage(evidence):
    cells = []
    for index in range(5):
        target, old = reconstruction(PHASE_OLD, index, 40)
        target_new, new = reconstruction(PHASE_NEW, index, 40)
        target_control, control = reconstruction(PHASE_AUTHOR, index, 40)
        np.testing.assert_array_equal(target_new, target)
        np.testing.assert_array_equal(target_control, target)
        cells.extend((
            panel(target, f'Test {index}', -1, 1),
            panel(old, pct(evidence.phase_old[index]['binary_pattern_accuracy']), -1, 1),
            panel(new, pct(evidence.phase_new[index]['binary_pattern_accuracy']), -1, 1),
            panel(control, pct(evidence.phase_author[index]['binary_pattern_accuracy']), -1, 1),
        ))
    return montage(('Rice input', 'Original WF', 'Real-input GS', 'Author TM control'), cells, 82)


def paper_phase_montage(evidence, page):
    cells = []
    for top, index in zip((107, 305, 503), (0, 2, 1)):
        target, local = reconstruction(PHASE_NEW, index, 40)
        _, control = reconstruction(PHASE_AUTHOR, index, 40)
        cells.extend((
            panel(target, f'Test {index}', -1, 1),
            panel(page[top:top + 150, 416:566], 'Published', 0, 255),
            panel(page[top:top + 150, 571:720], 'Published', 0, 255),
            panel(local, pct(evidence.phase_new[index]['binary_pattern_accuracy']), -1, 1),
            panel(control, pct(evidence.phase_author[index]['binary_pattern_accuracy']), -1, 1),
        ))
    return montage(('Rice input', 'Paper initial', 'Paper + BM3D', 'Real-input GS', 'Author TM control'),
                   cells, 155)


def amplitude_montage():
    cells = []
    for index in range(6):
        target, display = reconstruction(AMP_AUTHOR, index, 64, raw_real=True)
        cells.append(panel(target, f'Input {index}', 0, 1))
        cells.append(panel(display, f'Estimate {index}', display.min(), display.max()))
    return montage(('Rice input', 'GS → prVAMP', 'Rice input', 'GS → prVAMP'), cells, 124)


def figure_gaussian(evidence):
    fig, ax = plt.subplots(figsize=(7.1, 3.15))
    ax.set_xscale('log')
    ax.set_xlim(1e-22, 3)
    for index, method in enumerate(METHODS):
        before, after = evidence.paired('ratio_gaussian_12', method)
        x0, x1 = median(before, PHASE_ONLY), median(after, PHASE_ONLY)
        ax.plot((x0, x1), (index, index), color='#bacbd2', lw=1.6)
        ax.scatter(x0, index, s=44, facecolor='white', edgecolor='#617483', zorder=3,
                   label='Original paired median' if index == 0 else None)
        ax.scatter(x1, index, s=19, color='#17675d', zorder=4,
                   label='Repaired paired median' if index == 0 else None)
    ax.set(yticks=range(len(METHODS)), yticklabels=METHODS.values(),
           xlabel='Median phase NMSE (log scale)')
    ax.invert_yaxis()
    ax.grid(axis='x', color='#dfe7ec')
    ax.legend(loc='lower left', frameon=False, fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=.3)
    stream = BytesIO()
    fig.savefig(stream, format='svg')
    plt.close(fig)
    uri = base64.b64encode(stream.getvalue()).decode('ascii')
    return f'<img class="chart" alt="Paired Gaussian NMSE" src="data:image/svg+xml;base64,{uri}">'


def phase_scores(evidence, *, pair_balanced=False):
    rows = []
    for old, new, control in zip(evidence.phase_old, evidence.phase_new, evidence.phase_author, strict=True):
        assert old['test_pattern_id'] == new['test_pattern_id'] == control['test_pattern_id']
        index = old['test_pattern_id']
        new_balanced = pct(new['balanced_binary_accuracy'])
        if pair_balanced:
            old_balanced = evidence.rescored_images[index][PHASE_OLD]['balanced']
            new_balanced = f'{pct(old_balanced)} → {new_balanced}'
        rows.append((index, pct(old['binary_pattern_accuracy']),
                     pct(new['binary_pattern_accuracy']),
                     f'{100 * (new["binary_pattern_accuracy"] - old["binary_pattern_accuracy"]):+.1f} pp',
                     new_balanced, pct(new['majority_class_accuracy']),
                     pct(control['binary_pattern_accuracy'])))
    return rows


def references():
    return f"""
<h3>References and evidence</h3>
<p class="small">[1] Metzler et al. <i>Coherent Inverse Scattering via Transmission Matrices</i>, ICCP 2017.
<a href="{PAPER}">DOI 10.1109/ICCPHOT.2017.7951483</a>.</p>
<p class="small">[2] Rice University, November 2017 release, including the MATLAB demos and fitted
matrices. <a href="{RICE}">TransmissionMatrices release</a>.</p>
<p class="small">[3] Local archive in <code>docs/results</code>. Original simulation records
<code>i12_trials.jsonl.gz</code>, repaired records <code>repair_validation_final_trials.jsonl.gz</code>,
and measured <code>repair_*_summary.json</code> files. The implementation and validation were
committed as <code>b7a3b57</code>. Additional paired replays and rescoring are recorded
in <code>runs/report_paired_replay</code>.</p>"""


def current_report(evidence, paper_page):
    report = Report('Transmission matrix retrieval after the reproduction repairs', 'Updated ICCP 2017 comparison')
    report.page('Comparison with ICCP 2017', 'Transmission matrix retrieval after the reproduction repairs', """
<p class="lead">Simulation checkpoints and measured image recovery on the Rice release</p>
<h3>Abstract</h3>
<p>The repaired benchmark improves noiseless Gaussian recovery for PhaseLift and PhaseMax and
recovers recognizable structure from several measured phase frames. Independent calibration at
full input resolution still has a larger held-out residual than the authors’ released matrices on
the same detector sample. The evidence supports a partial reproduction.</p>
<div class="cards"><div><strong>200</strong>simulation fits recorded</div>
<div><strong>96</strong>measured Bayesian fits rerun</div>
<div><strong>11</strong>measured image controls on released matrices</div></div>
<h3>1. Correspondence by experiment</h3>"""
    + table(('Paper evidence', 'Current local experiment', 'Observed correspondence'), [
        ('Figure 3 · Gaussian sampling', 'Five trials at 256 modes and 12N probes',
         'PhaseLift and PhaseMax now reach the plot baseline at this endpoint.'),
        ('Figures 6 and 11 · Noise sensitivity', 'Five trials per binary family at field σ = 1',
         'Signed probes support low error for several methods. Amplitude results remain method dependent.'),
        ('Figures 2, 7 and 10 · Simulation images', 'One 64-mode image case per probe family',
         'Small validation cases only. The paper uses 1,024 modes and ten trials.'),
        ('Figure 13 · 40 × 40 phase imaging', 'Five frames on our full prGAMP matrix and on a released prVAMP matrix',
         'Several shapes are recognizable. Accuracy varies across frames.'),
        ('Figure 9 · 64 × 64 amplitude imaging', 'Six images with the released prVAMP TM and independent calibration on 32 detectors',
         'Controls and calibration sample completed. Independent full-size imaging is pending.'),
        ('Tables 1–3 · Timing and solver settings', 'Local convex cap increased from 50 to 1,000 iterations',
         'A new matched-work timing study is pending.'),
    ], '') + """
<p class="note">The validation retains the paper’s phase-only NMSE and also scores conjugation for
real probes. The Rice release is a separate reference. Its fitted phase prVAMP matrix differs
from the prGAMP matrix used in Figure 13.</p>""")

    gaussian = []
    for method, label in METHODS.items():
        _, rows = evidence.paired('ratio_gaussian_12', method)
        gaussian.append((label, evidence.paper_endpoint(method), numeric(median(rows, PHASE_ONLY)),
                         coverage(rows), outcome(rows, PHASE_ONLY)))
    report.page('2. Gaussian measurements', 'Recovery at 12N noiseless Gaussian probes', """
<p class="lead">256 complex unknowns, 3,072 probes and five trials per method</p>
<p>PhaseLift and PhaseMax now give near-zero phase NMSE at this checkpoint. prVAMP, GS and
WF-500 also recover accurately. prSAMP diverged in three of the five runs and returned an
earlier estimate in those cases.</p>"""
    + table(('Method', 'Paper Fig. 3', 'Local median', 'Finite', 'NMSE ≤ 0.01'), gaussian)
    + """<p class="small">Paper values are digitized plot readings from the original comparison.
“Plot baseline” means the displayed curve was at or below the raster’s useful precision. Local
medians use finite returned estimates. The recovery column uses all five planned trials.</p>
<h3>Numerical scope</h3>
<p>The local PhaseLift and PhaseMax backends use convergence diagnostics and up to 1,000
iterations. PhaseMax uses an observation-derived spectral anchor. Their results therefore
describe the repaired local solvers under the declared settings. Earlier 1N–11N sampling
curves and timings remain available in the original comparison.</p>""")

    binary = []
    for method, label in METHODS.items():
        values = [label]
        for study, paper_item in (('noise_phase_1', 'Figure 11'), ('noise_amplitude_1', 'Figure 6')):
            _, rows = evidence.paired(study, method)
            values.extend((evidence.paper_endpoint(method, paper_item), numeric(median(rows, PHASE_ONLY)),
                           numeric(median(rows, CONJUGATE)), coverage(rows)))
        binary.append(values)
    report.page('3. Binary measurements', 'Noise sensitivity at the matched checkpoint', """
<p>All runs use 3,072 probes and circular complex field noise with σ = 1. For real probes,
a vector and its complex conjugate yield the same intensity. The ambiguity-aware score
minimizes NMSE over conjugation as well as global phase.</p>"""
    + table(('Method', 'Paper signed', 'Local phase', 'Local aware', 'Finite',
             'Paper amp.', 'Local phase', 'Local aware', 'Finite'), binary)
    + """<p class="small">The paper columns are approximate phase-only NMSE readings.
An em dash marks a missing curve or local estimate. A point at the axis ceiling is clipped.</p>"""
    + """<h3>Which results carry over</h3>
<p>prGAMP remains accurate with signed probes and diverges with amplitude probes. Both
original WF budgets fail on the amplitude trials. prSAMP and prVAMP reach a median
ambiguity-aware error near 0.0034 with amplitude probes. PhaseMax remains sensitive to
amplitude probes. prSAMP returned the VBEM warm start on two signed trials.</p>
<p class="note">The two scores answer different questions. For amplitude prVAMP, the phase-only
median is 1.67 and the conjugation-aware median is 0.00341. Keep phase-only NMSE when comparing
with the paper’s plotted values.</p>""")

    cal_rows = []
    for key, label in (('repair_phase_calibration_final', '40 × 40 phase'),
                       ('repair_amplitude_calibration_batched', '64 × 64 amplitude')):
        values = evidence.calibration[key]
        run = read(f'{key}_summary.json')
        selected = sum(row['selected'] == 'prvamp' for row in run['rows'])
        cal_rows.append((label, f"{values['independent']:.4f}", f"{values['GS']:.4f}",
                         f"{values['prVAMP']:.4f}", f'{selected}/32'))
    report.page('4. Measured calibration', 'Held-out predictions on identical detector IDs', """
<p class="lead">Independent fits at full input resolution on 32 detectors per dataset</p>
<p>Independent calibration starts with GS using complex random phases, rejects training
patterns with large residuals, then refines each row with source-based prVAMP. The selected
32 GS rows determine the pattern rejection score. The after-fit row is selected using only
the retained training data.</p>"""
    + table(('Dataset', 'Independent GS → prVAMP', 'Author GS', 'Author prVAMP', 'prVAMP selected'),
            cal_rows)
    + """<p class="small">Each residual pools squared amplitude error and observation energy
over the same 32 detector IDs and all test frames. The author matrices are released reference
fits. A 32-detector calibration sample does not define a full-camera image reconstruction.</p>
<h3>Bayesian checks on the phase dataset</h3>
<p>The repaired protocol uses all 19,200 calibration pairs. The shared pilot learns noise
with a fixed prior and supplies the posterior second moment to the receiving solvers.</p>"""
    + table(('Method', 'Pooled residual', 'Detector coverage'), [
        (METHODS[method], f"{evidence.bayes_new[method]['test']['relative_residual']:.4f}",
         f"{evidence.bayes_new[method]['finite']}/32") for method in ('prgamp', 'prvbem', 'prvamp')
    ]) + """<p>Correcting the pilot helps the measured benchmark. Random-start prVAMP still
has a residual near 1 in this protocol. Its simulation accuracy does not carry over to
this measured setup.</p>""" + references())

    report.page('5. Measured phase experiment', 'Local recovery on the paper’s phase frames', """
<p>Figure 13 shows Rice test IDs 0, 2 and 1 in that order. The local real-input GS run uses
our full prGAMP fit with 36,044 rows passing the residual cutoff. A second run uses the
authors’ released prVAMP matrix with the release-style GS → prVAMP image solver.</p>"""
    + figure(paper_phase_montage(evidence, paper_page), 'Figure 1',
             'The two paper columns are crops from Figure 13 in [1]. Local estimates are phase-aligned for display '
             'and use a fixed range of −1 to 1. Labels below the local panels give sign accuracy.')
    + table(('Test', 'Local sign accuracy', 'Balanced accuracy', 'Majority baseline', 'Author TM control'),
            [(row[0], row[2], row[4], row[5], row[6]) for row in phase_scores(evidence)])
    + """<p>The first two local frames exceed their majority-class baselines. The bars and
star remain difficult. The paper provides visual panels for comparison and gives no
matching image NMSE or accuracy values.</p>""")

    amplitude_rows = [(row['test_pattern_id'], f"{row['relative_amplitude_residual']:.4f}",
                       f"{row['phase_nmse']:.3f}", row['status'].replace('_', ' '))
                      for row in evidence.amplitude]
    report.page('6. Measured amplitude experiment', 'Image recovery with the released amplitude matrix', """
<p>The GS → prVAMP control reconstructed all six 64 × 64 test patterns using the released
amplitude TM. The display shows the real part of the raw estimate, with per-image contrast
scaling as in the release demo.</p>"""
    + figure(amplitude_montage(), 'Figure 2', 'All six Rice amplitude targets and corresponding control estimates.')
    + table(('Test', 'Amplitude residual', 'Phase NMSE', 'Solver status'), amplitude_rows)
    + """<p>The independent calibration sample has a held-out residual of 0.5115, compared
with 0.3704 for the released prVAMP matrix on those same detectors. Full independent amplitude
calibration and image reconstruction, matching the published denoising stage, and the
full corrected timing and accuracy sweeps remain open.</p>""")
    return report


def paired_binary(evidence, study):
    rows = []
    for method, label in METHODS.items():
        old, new = evidence.paired(study, method)
        rows.append((label, median_pair(old, new, PHASE_ONLY), median_pair(old, new, CONJUGATE),
                     f'{coverage(old)} → {coverage(new)}',
                     f'{outcome(old, CONJUGATE)} → {outcome(new, CONJUGATE)}'))
    return table(('Method', 'Phase-only NMSE', 'Conjugation-aware NMSE', 'Finite', 'Aware NMSE ≤ 0.01'), rows)


def comparison_report(evidence):
    report = Report('What changed and what improved', 'Before and after the reproduction repairs')
    report.page('Before and after validation', 'What changed and what improved', """
<p class="lead">Original I12 checkpoint results against the repaired implementation</p>
<h3>Abstract</h3>
<p>At the noiseless Gaussian checkpoint, the median phase NMSE fell from 0.829 to
4.84 × 10<sup>−9</sup> for PhaseLift and from 0.909 to 8.07 × 10<sup>−13</sup> for PhaseMax.
prSAMP improved with amplitude probes but deteriorated in the Gaussian trials. With the
same independently fitted phase matrix, switching from WF to real-input GS improved
sign accuracy on all five test frames. The independent amplitude calibration still trails
the released matrix on the matched detector sample.</p>
<h3>1. Comparison design</h3>"""
    + table(('Comparison', 'Shared settings', 'Differences to account for'), [
        ('Simulation checkpoints', 'Trials 0–4, same seeds, 256 modes and 12N probes',
         'Solver settings changed together in some methods. Convex caps rose from 50 to 1,000.'),
        ('Measured phase calibration', 'Same 32 detector IDs and five test frames',
         'New runs use more training pairs, a different pilot policy and a longer budget.'),
        ('Measured phase image recovery', 'Same five frames and 36,044 rows of our prGAMP TM',
         'WF is replaced by real-input GS with three measurement-selected restarts.'),
        ('Measured amplitude calibration', 'Same 32 detector IDs and six frames as release controls',
         'First independent 32-detector fit. The reference columns use the authors’ fitted matrices.'),
    ], '')
    + """<p class="small">The simulation join checks the study, trial, method, variance policy,
seed, dimensions and noise. The benchmark archives supply 170 matched fits, including
the 20 Gaussian training-energy fits. The original code at <code>a364d47</code> was
replayed for the 30 repaired 64-mode image inputs. The older 1,024-mode image runs
belong to a different experiment. No run in these 200 paired fits hit a time limit.</p>
<p class="note">Medians condition on finite returned estimates. The counts retain failures,
and the discussion identifies cases where a warm start or an earlier iterate was returned.
The comparison evaluates accuracy and coverage.</p>""")

    rows = []
    for method, label in METHODS.items():
        old, new = evidence.paired('ratio_gaussian_12', method)
        rows.append((label, numeric(median(old, PHASE_ONLY)), numeric(median(new, PHASE_ONLY)),
                     f'{outcome(old, PHASE_ONLY)} → {outcome(new, PHASE_ONLY)}'))
    report.page('2. Gaussian checkpoints', 'The largest gains are in the convex solvers', figure(
        figure_gaussian(evidence), 'Figure 1',
        'The endpoints show finite medians for the five matched trials. Connecting lines show the direction and size of the change.')
        + table(('Method', 'Original phase NMSE', 'Repaired phase NMSE', 'NMSE ≤ 0.01'), rows)
        + """<p>PhaseLift and PhaseMax go from zero to five recovered trials at the 0.01
threshold. Their changes combine optimization settings and a larger iteration budget.
In the separate Gaussian PhaseMax anchor experiment, switching only the anchor at
50 ADMM iterations changed the 50-trial median from 0.939 to 1.55 × 10<sup>−6</sup>.</p>
<p class="small">All ten methods return finite estimates for all five primary Gaussian
trials. Three corrected prSAMP runs diverge and return an earlier iterate. prVAMP’s
median increases numerically while remaining in the accurate regime.</p>""")

    report.page('3. Binary checkpoints', 'Signed and amplitude probes after the repairs', """
<p>Each cell shows original → repaired. The two NMSE columns retain the paper’s phase-only
metric and the real-probe score that also allows conjugation. Each arm uses five paired
trials at field noise σ = 1.</p>
<h3>Signed binary probes (−1, +1)</h3>"""
    + paired_binary(evidence, 'noise_phase_1')
    + '<h3>Amplitude binary probes (0, 1)</h3>'
    + paired_binary(evidence, 'noise_amplitude_1')
    + """<p class="small">Amplitude prGAMP had five explosive finite estimates before the
repair. All five now receive explicit divergence statuses. WF still returns no finite
amplitude results. Phase-only gains can differ from conjugation-aware gains as the
estimated solution branch changes. Repaired PhaseMax returns finite estimates on all
ten noisy trials. Its feasibility flag is false in every one of those trials.</p>""")

    convex = []
    for study, label in STUDIES.items():
        metric = PHASE_ONLY if study == 'ratio_gaussian_12' else CONJUGATE
        for method in ('phaselift', 'phasemax'):
            before, after = evidence.paired(study, method)
            control = [row for row in evidence.convex50[study] if row['method'] == method]
            assert len(control) == 5 and all(row['iterations'] == 50 for row in control)
            convex.append((label, METHODS[method], numeric(median(before, metric)),
                           numeric(median(control, metric)), numeric(median(after, metric))))
    image_rows = []
    for method, label in METHODS.items():
        values = [label]
        for study in ('image_gaussian', 'image_phase', 'image_amplitude'):
            row, = (row for row in evidence.replay if row['study'] == study and row['method'] == method)
            old = row['before'].get(PHASE_ONLY, {}).get('median')
            new = row['after'].get(PHASE_ONLY, {}).get('median')
            values.append(f'{numeric(old)} → {numeric(new)}')
        image_rows.append(values)
    report.page('4. Controlled replays', 'What changes at the original iteration limit', """
<p>The 50-iteration control applies the repaired PhaseLift and PhaseMax settings to the
same 256-mode inputs. It separates the effect of the revised settings from the effect
of raising the iteration cap.</p>"""
    + table(('Probe family', 'Method', 'Original 50', 'Repaired 50', 'Repaired ≤1,000'), convex, '')
    + """<p class="small">Gaussian scores use phase NMSE. Signed and amplitude scores allow
conjugation. Each row uses five trials. Additional iterations help on the Gaussian
and amplitude checkpoints. They increase median error for both solvers on the
signed noisy checkpoint.</p>
<h3>Matched 64-mode smiley replays</h3>"""
    + table(('Method', 'Gaussian', 'Signed', 'Amplitude'), image_rows)
    + """<p class="small">Phase NMSE, original → repaired, for one input per probe family.
An em dash indicates an unavailable estimate. The amplitude replay finds a prVAMP
regression and a WF-50 failure alongside improvements for PhaseLift and prSAMP.
These are single-case checks at 8 × 8.</p>""")

    energy_rows = []
    for method in ('prgamp', 'prsamp', 'prvbem', 'prvamp'):
        old, new = evidence.paired('ratio_gaussian_12', method, 'training_energy')
        energy_rows.append((METHODS[method], numeric(median(old, PHASE_ONLY)), numeric(median(new, PHASE_ONLY))))
    report.page('5. Algorithm changes', 'What changed in each implementation', table(
        ('Method', 'Change', 'Observed result'),
        [
            ('prGAMP', 'Stable expressions for Rician output messages and an explicit check for numerical runaway.',
             'Gaussian and signed medians are essentially unchanged. Five amplitude runs now report divergence.'),
            ('prSAMP', 'Transfer the VBEM mean with prior variance. Substitute invalid damped variances and keep the best training-residual iterate.',
             'Amplitude median drops from 0.0838 to 0.00343. Gaussian median rises from 0.00741 to 0.0702. Two signed runs return the warm start.'),
            ('prVBEM', 'Measured fits fix the prior while learning noise. Shared pilots transfer a posterior second moment and reject collapsed fits.',
             'Simulations retain the prior policy and their medians. The measured residual falls from 1.000 to 0.544 under the revised protocol.'),
            ('prVAMP', 'Add a source-based path with separate precision damping, sparse Gaussian prior, reference likelihood and nonlinear posterior output.',
             'Amplitude aware median stays near 0.0034. Gaussian error stays near zero. Measured random-start residual remains 0.983.'),
            ('GS-50 / GS-100', 'Simulation baseline already uses complex starts. Independent Rice calibration uses exp(2πiU) in place of the literal release helper’s exp(2πU).',
             'Matched simulation medians are unchanged. The release-helper initialization defect is reproduced and corrected in a controlled test.'),
            ('WF-50 / WF-500', 'Scale steps with operator power. Use adaptive steps for measured fits while retaining the original simulation schedule.',
             'Gaussian and signed checkpoints are essentially unchanged. Amplitude trials still fail. The measured image gain shown here comes from real-input GS.'),
            ('PhaseLift', 'Add backtracking, stationarity diagnostics and a higher cap. Reduce trace regularization from 0.001 to 0.00001. Fix rank-two extraction in the dense backend.',
             'Gaussian NMSE falls to 4.84e−9. Amplitude aware NMSE falls from 1.97 to 0.0110 and reaches the iteration cap.'),
            ('PhaseMax', 'Use a spectral anchor for complex probes and a rank-two spectral anchor for real probes. Increase the iteration cap.',
             'Gaussian median falls to 8.07e−13. Signed aware median falls from 0.904 to 0.0135. The amplitude median remains 0.397.'),
        ], 'changes') + """
<p class="note">The end-to-end comparisons measure each policy as a whole. The separate
PhaseMax anchor experiment and GS initialization test isolate the corresponding individual
changes.</p>
<h3>Gaussian check with training-energy variances</h3>
<p class="small">Five paired trials per method. prSAMP improves under this variance policy
even though it regresses in the Gaussian trials that use oracle variances.</p>"""
    + table(('Method', 'Original phase NMSE', 'Repaired phase NMSE'), energy_rows))

    img_rows = []
    for scores, old, new in zip(phase_scores(evidence, pair_balanced=True),
                                evidence.phase_old, evidence.phase_new, strict=True):
        index, before, after, change, balanced, majority, _ = scores
        img_rows.append((index, f'{before} → {after}', change, balanced, majority,
                         f'{old["phase_nmse"]:.3f} → {new["phase_nmse"]:.3f}',
                         f'{old["relative_amplitude_residual"]:.3f} → {new["relative_amplitude_residual"]:.3f}'))
    report.page('6. Measured phase images', 'The same matrix yields better image structure', """
<p>Original WF and real-input GS both use our full prGAMP matrix after reserving the same
36,044 calibrated detector rows. The repaired run constrains the image to real values
and chooses one of three starts by observed amplitude residual. Original WF uses one
500-iteration run. Real GS uses up to 500 iterations per start.</p>"""
    + figure(phase_montage(evidence), 'Figure 2',
             'The middle columns compare the same matrix. The last column changes to the released prVAMP TM '
             'and GS → prVAMP inverse solver as a control. All displays use the same −1 to 1 scale.')
    + table(('Test', 'Sign accuracy', 'Change', 'Balanced accuracy', 'Majority',
             'Phase NMSE', 'Amp. residual'), img_rows)
    + """<p>Sign and balanced accuracy improve in every frame. NMSE rises on frames 3 and 4,
and three frames remain below the majority baseline.</p>""")

    measured = []
    for method in ('prgamp', 'prvbem', 'prvamp', 'prsamp'):
        old, new = evidence.bayes_old[method], evidence.bayes_new.get(method)
        measured.append((METHODS[method], f"{old['test']['relative_residual']:.5f}",
                         f"{new['test']['relative_residual']:.5f}" if new else 'No corrected arm',
                         f"{old['finite']}/32 → {new['finite']}/32" if new else f"{old['finite']}/32 before"))
    phase_cal = 'repair_phase_calibration_final'
    amp_cal = 'repair_amplitude_calibration_batched'
    phase_summary = read(f'{phase_cal}_summary.json')
    amp_summary = read(f'{amp_cal}_summary.json')
    report.page('7. Measured calibration and metrics', 'Where better fitting still leaves a gap', """
<h3>Measured Bayesian comparison</h3>
<p>The historical pilot estimate collapsed to near zero and gave a training residual of
about 1.000. The fixed-prior, noise-only pilot reaches 0.396. The new comparison uses
all 19,200 phase calibration pairs, up from 17,280 training pairs with 1,920 reserved
for validation. It also allows more time than the historical nominal arm.</p>"""
    + table(('Method', 'Original test residual', 'Repaired test residual', 'Finite detectors'), measured)
    + """<p class="small">The prGAMP result of 0.519 repeats the earlier corrected-pilot
follow-up. Historical prSAMP returned estimates after hitting its nominal time cap.
The repaired measured arm covers the three listed Bayesian methods with new fits.</p>
<h3>Independent calibration against the released control</h3>"""
    + table(('Dataset', 'Literal GS', 'Complex-phase GS', 'With prVAMP refinement', 'Author prVAMP'), [
        ('Phase 40 × 40', f"{gs_residual('repair_phase_calibration', phase_summary):.4f}",
         f'{gs_residual(phase_cal, phase_summary):.4f}', f"{evidence.calibration[phase_cal]['independent']:.4f}",
         f"{evidence.calibration[phase_cal]['prVAMP']:.4f}"),
        ('Amplitude 64 × 64', '—', f'{gs_residual(amp_cal, amp_summary):.4f}',
         f"{evidence.calibration[amp_cal]['independent']:.4f}", f"{evidence.calibration[amp_cal]['prVAMP']:.4f}"),
    ]) + """
<p class="small">Pooled test residuals use the same 32 IDs and test frames within each row.
The phase gain comes from replacing the literal GS initializer with complex phases.
Accepting prVAMP refinements by training residual yields a small increase in phase
test residual and a clear decrease in amplitude test residual.</p>
<h3>What the repairs establish</h3>
<p>The repaired benchmark shows strong local Gaussian recovery, measurable gains on
some binary cases and visible improvement with the same phase matrix. The largest
remaining experimental gaps are prSAMP’s Gaussian stability, noisy-probe PhaseMax and
the held-out quality of the independently fitted matrices. The complete corrected
sweeps, independent amplitude imaging and matched-work timings remain outstanding.</p>""" + references())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True)
    parser.add_argument('--ghostscript', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Directory for print-ready HTML')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raster = args.output / 'paper_figure_13.pgm'
    subprocess.run([str(args.ghostscript), '-q', '-dBATCH', '-dNOPAUSE', '-dFirstPage=14',
                    '-dLastPage=14', '-r100', '-sDEVICE=pgmraw', f'-sOutputFile={raster}',
                    str(args.paper)], check=True)
    with Image.open(raster) as image:
        paper_page = np.asarray(image)
    if paper_page.shape != (1100, 850):
        raise ValueError('Unexpected page dimensions for the supplied ICCP paper')
    evidence = Evidence()
    current_report(evidence, paper_page).write(args.output / 'tm_retrieval_updated_paper_comparison.html')
    comparison_report(evidence).write(args.output / 'tm_retrieval_before_after_repairs.html')


if __name__ == '__main__':
    main()
