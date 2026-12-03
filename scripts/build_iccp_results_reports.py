"""Build two print-ready reports from the archived ICCP benchmark evidence.

Render the resulting HTML files to A4 PDF with Chromium's print-to-PDF mode.
Ghostscript supplies the published Figure 13 panels from the user-supplied PDF.
"""

import argparse
import base64
import csv
from html import escape
import json
from pathlib import Path
import struct
import subprocess
import zlib

import h5py
import numpy as np

from run_i12 import image_target
from tmbench.solvers.prvamp.utils import align_phase


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'docs/results'
PAPER = 'https://doi.org/10.1109/ICCPHOT.2017.7951483'
RICE = 'https://rice.app.box.com/v/TransmissionMatrices/'
METHODS = dict(prgamp='prGAMP', prsamp='prSAMP', prvbem='prVBEM', prvamp='prVAMP',
               gs50='GS-50', gs100='GS-100', wf50='WF-50', wf500='WF-500',
               phaselift='PhaseLift', phasemax='PhaseMax')
COLORS = dict(zip(METHODS, ('#00796b', '#af5524', '#79508c', '#2159ab', '#62676a',
                            '#4b6c27', '#926000', '#4f517f', '#954241', '#263846')))
PATTERNS = ('Smiley', 'Letter M', 'Digit 4', 'Test 3', 'Test 4')

STYLE = """
@page { size: A4; margin: 15mm 17mm 14mm; }
* { box-sizing:border-box; }
body { margin:0; font: 10.5pt/1.42 'Cambria', Georgia, serif; color:#17242d; }
.page { position:relative; min-height:265mm; padding-bottom:10mm; break-after:page; }
.page:last-child { break-after:auto; }
header, footer, table, .eyebrow, .legend, .panel, .cards { font-family:'Segoe UI', sans-serif; }
header, footer { display:flex; justify-content:space-between; color:#4f626d; font-size:8pt; }
header { border-bottom:1px solid #a7b6be; padding:0 0 2.2mm; margin-bottom:8mm; }
footer { position:absolute; bottom:0; width:100%; border-top:1px solid #a7b6be; padding-top:2mm; }
h1, h2, h3 { line-height:1.13; margin:0 0 3mm; color:#132f42; }
h1 { font-size:27pt; max-width:155mm; }
h2 { font-size:21pt; }
h3 { font-size:12.5pt; margin-top:4mm; }
p { margin:0 0 3mm; }
.eyebrow { color:#17675d; font-size:8pt; font-weight:700; text-transform:uppercase; letter-spacing:0.10em; margin-bottom:2mm; }
.lead { font-size:12pt; color:#374e5d; margin:0 0 5mm; }
.cols { columns:2; column-gap:8mm; }
.cols h3 { break-after:avoid; }
.note { background:#eef4f4; border-left:2px solid #397b71; padding:3mm 4mm; margin:4mm 0; }
table { border-collapse:collapse; width:100%; font-size:8pt; line-height:1.3; margin:3mm 0 4mm; }
th,td { text-align:left; padding:1.5mm 2mm; border-bottom:.5px solid #ccd6dc; vertical-align:top; }
th { background:#e8eff3; color:#163447; font-weight:650; }
.tight th,.tight td { padding:1.13mm 1.6mm; }
.matrix th:not(:first-child), .matrix td:not(:first-child) { text-align:right; white-space:nowrap; }
figure { margin:3mm 0 4mm; break-inside:avoid; }
figcaption,.small { color:#465b68; font-size:9pt; line-height:1.35; }
figcaption { margin-top:2mm; }
.chart { width:100%; display:block; }
.charts { display:grid; grid-template-columns:1fr 1fr; gap:4mm; }
.legend { display:flex; flex-wrap:wrap; gap:1mm 4mm; margin:2mm 0; font-size:8pt; }
.legend b { font-size:12pt; line-height:8pt; }
.montage { display:grid; gap:1.5mm 2mm; align-items:start; }
.panel { text-align:center; font-size:7.25pt; line-height:1.2; color:#213e4f; }
.panel img { width:100%; display:block; aspect-ratio:1; object-fit:contain; image-rendering:pixelated; }
.panel.image-missing { min-height:15mm; padding-top:3mm; background:#eff2f4; }
.caption-cell { align-self:center; font-weight:600; }
.cards { display:grid; grid-template-columns:repeat(3,1fr); gap:3mm; margin:5mm 0; }
.cards div { padding:3mm; background:#eaf2f3; font-size:8.5pt; }
.cards strong { display:block; color:#13434b; font-size:19pt; line-height:1.2; }
.tag { font-weight:650; color:#17675d; }
a { color:#155e83; text-underline-offset:2px; }
"""


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value):
    if value is None:
        return '—'
    return f'{float(value):.3g}'


def table(headers, rows, cls='tight'):
    head = ''.join(f'<th scope="col">{escape(str(x))}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in row) + '</tr>'
                   for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def figure(content, label, caption):
    return f'<figure>{content}<figcaption><b>{label}.</b> {caption}</figcaption></figure>'


class Report:
    def __init__(self, title, short_title):
        self.title = title
        self.short_title = short_title
        self.pages = []

    def page(self, section, title, content, opening=False):
        heading = 'h1' if opening else 'h2'
        index = len(self.pages) + 1
        self.pages.append(f"""
<section class="page">
<header><span>TM RETRIEVAL</span><span>BENCHMARK STUDY · DECEMBER 2026</span></header>
<div class="eyebrow">{section}</div><{heading}>{title}</{heading}>
{content}
<footer><span>{self.short_title}</span><span>{index}</span></footer>
</section>""")

    def write(self, path):
        path.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                        f'<title>{self.title}</title><style>{STYLE}</style></head>'
                        f'<body>{"".join(self.pages)}</body></html>', encoding='utf-8')


def gray_png(array, lo, hi):
    pixels = np.rint(255*np.clip((array-lo)/(hi-lo), 0, 1)).astype(np.uint8)
    height, width = pixels.shape

    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data +
                struct.pack('>I', zlib.crc32(kind+data)))

    raw = b''.join(b'\0'+row.tobytes() for row in pixels)
    header = struct.pack('>2I5B', width, height, 8, 0, 0, 0, 0)
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
           chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def panel(array, label, lo, hi):
    if array is None:
        return f'<div class="panel image-missing">{escape(label)}</div>'
    uri = gray_png(array, lo, hi)
    return f'<div class="panel"><img src="{uri}" alt="{escape(label)}">{escape(label)}</div>'


def montage(cells, columns):
    return f'<div class="montage" style="grid-template-columns:repeat({columns},1fr)">{"".join(cells)}</div>'


def legend(methods):
    fields = [f'<span><b style="color:{COLORS[m]}">━</b> {METHODS[m]}</span>' for m in methods]
    return '<div class="legend">' + ''.join(fields) + '</div>'


def chart(series, ticks, axis_label, *, log=False, bounds=(0, 1), title='', size=(690, 220)):
    """Draw a vector line plot. Missing values break the line."""
    width, height = size
    left, right, top, bottom = 65, width-23, 24, height-42
    low, high = bounds
    y_ticks = ([10.**i for i in range(int(np.log10(low)), int(np.log10(high))+1)]
               if log else np.linspace(low, high, 7))
    x_view = lambda i: left + i*(right-left)/(len(ticks)-1)

    def y_view(y):
        value = np.clip(y, low, high)
        fraction = (np.log10(value/low)/np.log10(high/low) if log
                    else (value-low)/(high-low))
        return bottom - fraction*(bottom-top)

    def label(x, y, value, anchor='middle'):
        return f'<text x="{x}" y="{y}" text-anchor="{anchor}">{escape(str(value))}</text>'

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" '
             'xmlns="http://www.w3.org/2000/svg" font-size="11" font-family="Segoe UI,sans-serif" fill="#354e5c">',
             label(left, 12, 'Median phase NMSE', 'start')]
    for value in y_ticks:
        y = y_view(value)
        parts.append(f'<path d="M{left} {y}H{right}" stroke="#dbe4e9"/>')
        parts.append(label(left-7, y+4, f'{value:g}', 'end'))
    for i, value in enumerate(ticks):
        parts.append(label(x_view(i), bottom+16, value))
    parts.extend((f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#777"/>',
                  label((left+right)/2, height-5, axis_label)))
    for method, values, dashed in series:
        color = COLORS[method]
        previous = None
        for i, value in enumerate(values):
            if value is None:
                previous = None
                continue
            x, y = x_view(i), y_view(value)
            if previous is not None:
                dash = ' stroke-dasharray="4 4"' if dashed else ''
                parts.append(f'<path d="M{previous[0]} {previous[1]}L{x} {y}" stroke="{color}" '
                             f'stroke-width="1.7" fill="none"{dash}/>')
            fill = 'white' if dashed else color
            if value > high or value < low:
                direction = 1 if value > high else -1
                points = f'{x},{y} {x-3},{y+6*direction} {x+3},{y+6*direction}'
                parts.append(f'<polygon points="{points}" fill="{fill}" stroke="{color}"/>')
            else:
                parts.append(f'<circle cx="{x}" cy="{y}" r="2.05" fill="{fill}" stroke="{color}"/>')
            previous = x, y
    return ''.join(parts) + '</svg>'


class Evidence:
    def __init__(self, amplitude, paper, gs, output):
        self.i12 = read_json(RESULTS/'i12_summary.json')
        self.sim = {(r['study'], r['method'], r['variance_policy']): r
                    for r in self.i12['simulation']}
        with (RESULTS/'iccp2017_reproduction_data.csv').open(encoding='utf-8-sig', newline='') as f:
            self.paper_rows = list(csv.DictReader(f))
        self.full = read_json(RESULTS/'iccp2017_phase_full_summary.json')
        self.subset = read_json(RESULTS/'iccp2017_phase_calibration_summary.json')
        self.filtered = read_json(RESULTS/'iccp2017_phase_images_filtered_summary.json')
        self.unfiltered = read_json(RESULTS/'iccp2017_phase_images_all_summary.json')
        self.amplitude = read_json(RESULTS/'iccp2017_amplitude_release_audit.json')['matrices']
        self.phase_camera = self.camera(ROOT/'data/raw/phase_slm_40x40')
        self.amplitude_camera = self.camera(amplitude)
        with h5py.File(amplitude/'XH_test.mat') as f:
            self.amplitude_targets = f['XH_test'][:].T
        self.phase_targets = []
        self.phase_images = {'filtered': [], 'all': []}
        for variant, images in self.phase_images.items():
            for index in range(5):
                path = ROOT/'runs'/f'iccp2017_phase_images_{variant}'/f'test_{index}.npz'
                with np.load(path, allow_pickle=False) as saved:
                    target = saved['target']
                    if variant == 'filtered':
                        self.phase_targets.append(target)
                    else:
                        np.testing.assert_array_equal(target, self.phase_targets[index])
                    images.append(align_phase(saved['estimate'], target).real)
        self.paper_images = self.render_paper(gs, paper, output)

    @staticmethod
    def camera(path):
        with h5py.File(path/'YH_squared_test.mat') as f:
            return f['YH_squared_test'][:].T

    @staticmethod
    def render_paper(gs, paper, output):
        raster = output/'paper_figure_13.pgm'
        subprocess.run([str(gs), '-q', '-dBATCH', '-dNOPAUSE', '-dFirstPage=14', '-dLastPage=14',
                        '-r100', '-sDEVICE=pgmraw', f'-sOutputFile={raster}', str(paper)], check=True)
        with raster.open('rb') as f:
            if f.readline().strip() != b'P5':
                raise ValueError('Expected a grayscale PGM page')
            dimensions = f.readline()
            while dimensions.startswith(b'#'):
                dimensions = f.readline()
            width, height = map(int, dimensions.split())
            if (width, height) != (850, 1100) or int(f.readline()) != 255:
                raise ValueError('Unexpected paper page size or precision')
            page = np.frombuffer(f.read(), dtype=np.uint8).reshape(height, width)
        return [(page[y:y+150, 416:566], page[y:y+150, 571:720]) for y in (107, 305, 503)]

    def row(self, study, method, policy=None):
        if policy is None:
            policy = 'none' if (study, method, 'none') in self.sim else 'oracle'
        return self.sim[(study, method, policy)]

    def medians(self, studies, method):
        return [self.row(s, method).get('phase_nmse', {}).get('median') for s in studies]

    def paper_values(self, item, method):
        return [float(r['paper_value']) for r in self.paper_rows
                if r['paper_item'] == item and r['method'] == METHODS[method]]

    def paper_at(self, item, method, **filters):
        return next(r for r in self.paper_rows if r['paper_item'] == item and
                    r['method'] == METHODS[method] and all(r[k] == str(v) for k, v in filters.items()))


def phase_metrics(data):
    rows = []
    for i, (filtered, all_rows) in enumerate(zip(data.filtered, data.unfiltered)):
        positive = np.mean(data.phase_targets[i] > 0)
        rows.append((f'{i} · {PATTERNS[i]}', f'{max(positive, 1-positive):.1%}',
                     f"{filtered['phase_nmse']:.3f}", f"{filtered['binary_pattern_accuracy']:.1%}",
                     f"{all_rows['phase_nmse']:.3f}", f"{all_rows['binary_pattern_accuracy']:.1%}"))
    return table(('Test pattern', 'Majority share', 'Filtered NMSE', 'Filtered sign', 'All NMSE', 'All sign'),
                 rows, 'tight matrix')


def amplitude_metrics(data):
    gs, vamp = [data.amplitude[key] for key in ('A_GS', 'A_prVAMP')]
    rows = [(str(i), f'{a:.4f}', f'{b:.4f}') for i, (a, b) in enumerate(zip(
        gs['test_relative_amplitude_residual'], vamp['test_relative_amplitude_residual']))]
    rows += [('Pooled test residual', f"{gs['pooled_test_relative_amplitude_residual']:.5f}",
              f"{vamp['pooled_test_relative_amplitude_residual']:.5f}"),
             ('Median released training residual', f"{gs['released_training_residual_median']:.5f}",
              f"{vamp['released_training_residual_median']:.5f}")]
    return table(('Test pattern / aggregate', 'Released GS', 'Released prVAMP'), rows, 'tight matrix')


def references():
    return f"""<h3>References and evidence</h3>
<p class="small">[1] C. A. Metzler, M. K. Sharma, S. Nagesh, R. G. Baraniuk, O. Cossairt and
A. Veeraraghavan. <i>Coherent Inverse Scattering via Transmission Matrices</i>, ICCP 2017.
<a href="{PAPER}">DOI 10.1109/ICCPHOT.2017.7951483</a>.</p>
<p class="small">[2] Rice University, <i>TransmissionMatrices</i>, release dated November 21, 2017.
<a href="{RICE}">Public data and MATLAB demos</a>.</p>
<p class="small">[3] TM Retrieval repository, <code>docs/results/</code>. The I12 summaries,
raw trial archive, paper comparison CSV, full phase and imaging summaries, and amplitude audit
contain the numerical results cited here. Run configuration and data layout are in
<code>configs/benchmarks/</code> and <code>docs/dataset_inventory.md</code>.</p>"""


RATIOS = tuple(range(1, 13))
RATIO_STUDIES = tuple(f'ratio_gaussian_{ratio:02}' for ratio in RATIOS)
NOISE = (0.1, 1, 5, 15)
PROBABILISTIC = ('prgamp', 'prsamp', 'prvbem', 'prvamp')
OTHER = tuple(m for m in METHODS if m not in PROBABILISTIC)
NOISE_METHODS = PROBABILISTIC + ('gs100', 'wf500', 'phaselift', 'phasemax')


def plot_series(data, methods, studies, paper_item=None):
    series = []
    for method in methods:
        if paper_item:
            values = data.paper_values(paper_item, method)
            if len(values) != len(studies):
                raise ValueError(f'Unexpected curve length for {paper_item}, {method}')
            series.append((method, values, True))
        series.append((method, data.medians(studies, method), False))
    return series


def ratio_panel(data, methods, paper=False):
    return chart(plot_series(data, methods, RATIO_STUDIES, 'Figure 3' if paper else None),
                 RATIOS, 'Patterns per unknown, P/N', bounds=(0, 1.2),
                 size=(690, 183), title='Gaussian sampling sweep')


def image_trials(data):
    methods = ('prvamp', 'prgamp', 'prsamp', 'gs100', 'wf500', 'phaselift', 'phasemax')
    target = image_target(1024)
    limit = float(target.max())
    cells = ['<div class="panel"></div><div class="panel">Target</div>']
    cells.extend(f'<div class="panel">{METHODS[m]}</div>' for m in methods)
    for regime in ('gaussian', 'amplitude', 'phase'):
        cells.append(f'<div class="panel caption-cell">{regime.capitalize()}</div>')
        cells.append(panel(target.reshape(32, 32), '', -limit, limit))
        for method in methods:
            row = data.row(f'image_{regime}', method)
            trial = row.get('median_error_image_trial')
            if trial is None:
                cells.append(panel(None, 'Unavailable', -limit, limit))
                continue
            path = ROOT/'runs'/'i12'/'simulation'/f'image_{regime}'/f'{trial:02}'
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as f:
                estimate = align_phase(f[f'{method}_oracle'], target).real
            record = next(r for r in read_json(path.with_suffix('.json'))['records']
                          if r['method'] == method and r['variance_policy'] in ('oracle', 'none'))
            cells.append(panel(estimate.reshape(32, 32), number(record['phase_nmse']), -limit, limit))
    return montage(cells, 9)


def phase_montage(data):
    headings = ('SLM source', 'Recorded camera', 'WF · filtered', 'WF · all rows')
    cells = [f'<div class="panel">{label}</div>' for label in headings]
    for i, name in enumerate(PATTERNS):
        cells.extend((
            panel(data.phase_targets[i].reshape(40, 40, order='F'), name, -1, 1),
            panel(data.phase_camera[i].reshape(256, 256, order='F'), f'ID {i}', 0,
                  np.percentile(data.phase_camera[i], 99.5)),
            panel(data.phase_images['filtered'][i].reshape(40, 40, order='F'),
                  f"{data.filtered[i]['binary_pattern_accuracy']:.1%}", -1, 1),
            panel(data.phase_images['all'][i].reshape(40, 40, order='F'),
                  f"{data.unfiltered[i]['binary_pattern_accuracy']:.1%}", -1, 1),
        ))
    content = montage(cells, 4)
    return f'<div style="width:94mm;margin:auto">{content}</div>'


def amplitude_montage(data):
    cells = [panel(x.reshape(64, 64, order='F'), f'Test {i}', 0, 255)
             for i, x in enumerate(data.amplitude_targets)]
    cells += [panel(y.reshape(256, 256, order='F'), f'Camera {i}', 0, np.percentile(y, 99.5))
              for i, y in enumerate(data.amplitude_camera)]
    return montage(cells, 6)


def rice_methods(data):
    by_arm = {(r['method'], r['arm']): r for r in data.i12['rice']}
    rows = []
    for method, label in METHODS.items():
        nominal = by_arm[(method, 'nominal')]
        matched = by_arm.get((method, 'matched'), {})
        results = (nominal, matched)
        scores = [number(r.get('test', {}).get('relative_residual')) for r in results]
        coverage = [f"{r['finite']}/32" if r else '—' for r in results]
        rows.append((label, scores[0], coverage[0], scores[1], coverage[1]))
    return table(('Method', 'Nominal test', 'Finite', '8 s test', 'Finite'), rows, 'tight matrix')


def results_report(data):
    report = Report('Transmission matrix retrieval — experimental results', 'Experimental results')
    sim = data.i12['completion']['simulation']
    rice = data.i12['completion']['rice']
    report.page('Experimental results', 'Transmission matrix retrieval from intensity measurements', f"""
<p class="lead">Simulation and measured calibration with Gaussian, amplitude-only and phase-only probes</p>
<h3>Abstract</h3>
<p>We benchmark phase retrieval algorithms on controlled simulations and recorded speckle from the Rice
TransmissionMatrices release. Simulations reproduce the change in behavior when signed probes replace
binary amplitude probes. An independent prGAMP calibration used all 19,200 phase probes and produced
65,536 finite detector estimates. Its pooled test amplitude residual was 0.477. Image recovery from
the calibrated matrix remained unsuccessful. Wirtinger Flow achieved 53.6–55.1% binary pattern accuracy
using detector rows selected by their training residual. On the 64 × 64 amplitude data, the released
prVAMP and GS matrices yielded pooled test residuals of 0.358 and 0.382, respectively.</p>
<div class="cards"><div><strong>{sim['recorded']:,}</strong>recorded simulation fits</div>
<div><strong>{data.full['completed_detector_rows']:,}</strong>independently fitted camera rows</div>
<div><strong>11</strong>released test patterns across both datasets</div></div>
<h3>1. Experimental design</h3>
<div class="cols">
<p>We model each detector as a complex transmission row. Given known illumination patterns, calibration
estimates each row from the observed amplitudes, obtained by taking the square root of camera intensity.
Imaging reverses the task. With the matrix fixed, the algorithm estimates a source pattern from its speckle.</p>
<p>The I12 archive contains {sim['finite']:,} finite simulation estimates and {rice['finite']}/{rice['recorded']}
finite measured estimates across two budget arms on 32 phase camera pixels. The full phase calibration uses
a subsequent protocol and a different detector population.</p>
<p>Simulation and image error use phase-aligned NMSE, the squared coefficient error divided by target
energy after a unit phase rotation. Scale stays fixed. For real probes, conjugation can also be ambiguous.
I12 retains a separate conjugation-aware metric in its archive.</p>
<p>Measured prediction uses ‖|A x| − √I‖₂ / ‖√I‖₂. The pooled statistic sums squared errors and observed
energies across detector rows and patterns before taking the square root of their ratio. Image sign accuracy
scores the real part after alignment for evaluation.</p>
</div>"""+table(('Experiment', 'Input modes', 'Calibration patterns', 'Trial or detector coverage'), [
        ('Gaussian sampling sweep', '256', '256 to 3,072', '50 trials per ratio'),
        ('Binary noise sweep', '256', '3,072', '50 trials per noise level and probe family'),
        ('Simulated image', '1,024', '12,288', '10 trials per probe family'),
        ('Full measured phase calibration', '1,600', '19,200', '65,536 camera rows, 5 test frames'),
        ('Released amplitude matrix audit', '4,096', '49,152 in release', '65,536 camera rows, 6 test frames'),
    ]), opening=True)
    ratio_rows = [(METHODS[m], *(number(data.medians((RATIO_STUDIES[k-1],), m)[0])
                                  for k in (3, 4, 8, 12)),
                   f"{data.row(RATIO_STUDIES[-1], m)['finite']}/50") for m in METHODS]
    report.page('2. Simulations', 'Gaussian sampling sweep',
                '<p class="lead">How many amplitude measurements are needed per unknown?</p>'
                + figure(ratio_panel(data, PROBABILISTIC)+legend(PROBABILISTIC), 'Figure 1a',
                         'Probabilistic algorithms on circular complex Gaussian probes.')
                + figure(ratio_panel(data, OTHER)+legend(OTHER), 'Figure 1b',
                         'Alternating projections, Wirtinger Flow and convex formulations. Triangles mark values above the display range.')
                + table(('Method', '3N', '4N', '8N', '12N', 'Finite at 12N'), ratio_rows,'tight matrix')
                + '<p class="small">Each value is the median phase NMSE across finite estimates. The 50 paired '
                  'trials per ratio share probe prefixes. Bayesian curves use oracle simulation variances. '
                  'Training-energy variance variants and quartiles are preserved in the I12 archive.</p>')
    plots = []
    for regime in ('amplitude', 'phase'):
        studies = [f'noise_{regime}_{sigma:g}' for sigma in NOISE]
        plots.append(f'<div><h3>Binary {regime}</h3>'
                     +chart(plot_series(data, NOISE_METHODS, studies), NOISE, 'Field-noise σ',
                            log=True, bounds=(1e-5, 1e3), size=(345, 220), title=f'{regime} noise sweep')
                     +'</div>')
    noise_rows = [(METHODS[m], *(number(data.medians((f'noise_{r}_1',), m)[0])
                                 for r in ('amplitude','phase'))) for m in METHODS]
    report.page('2. Simulations', 'Noise sensitivity and probe design', """
<p class="lead">The signed probe family changes solver behavior at the same dimensions and noise levels.</p>
<p>Each trial uses 3,072 probes for 256 complex unknowns. Noise is added to the complex field before
the magnitude is taken. The amplitude patterns use {0, 1} and have nonzero mean. The phase patterns
use {−1, +1} and have zero mean in expectation.</p>"""
    +figure('<div class="charts">'+''.join(plots)+'</div>'+legend(NOISE_METHODS), 'Figure 2',
            'Median phase NMSE across 50 trials per setting. Noise settings are categorical. Triangles '
            'indicate values outside the log axis. Both WF budgets returned zero finite estimates on binary amplitude probes.')
    +table(('Method', 'Amplitude NMSE at σ = 1', 'Phase NMSE at σ = 1'), noise_rows, 'tight matrix')
    +"""<p>The signed design reduced the prGAMP median from 4.40 × 10<sup>69</sup> to 0.00136 at σ = 1.
prVAMP improved from 0.553 to 0.000827. The very large prGAMP amplitude error comes from finite but
divergent estimates. The absence of a WF amplitude score reflects solver failures.</p>
<p class="small">For σ = 1 both noise groups use the same trial count and field-noise parameter. Their
probe energies and field distributions differ, so σ does not impose equal measured SNR.</p>""")
    image_rows = [(METHODS[m], *(number(data.medians((f'image_{regime}',), m)[0])
                                 for regime in ('gaussian','amplitude','phase'))) for m in METHODS]
    anchor = read_json(RESULTS/'phasemax_anchor_study.json')['summary']
    report.page('2. Simulations', 'Reconstruction of a 32 × 32 target', """
<p class="lead">The same synthetic target was observed with 12,288 patterns from each probe family.</p>"""
    +figure(image_trials(data), 'Figure 3',
            'Representative local estimates from the trial nearest the finite median error for each method. '
            'Panel numbers are trial NMSE. Real parts are phase aligned against the target and displayed on '
            'a common fixed scale. Missing panels indicate no finite result.')
    +table(('Method', 'Gaussian median', 'Amplitude median', 'Phase median'), image_rows,'tight matrix')
    +f"""<p>prVAMP recovered the noiseless amplitude target with median NMSE {number(data.medians(('image_amplitude',), 'prvamp')[0])}.
prGAMP and prSAMP improved substantially when the probes became signed. PhaseLift and PhaseMax retained
large median errors under these solver settings.</p>
<h3>Initialization sensitivity</h3>
<p>In a separate 50-trial Gaussian study at 256 modes and 12N, the PhaseMax median changed from
{number(anchor['random']['median_phase_nmse'])} with a random anchor to
{number(anchor['spectral']['median_phase_nmse'])} with a spectral anchor. Both arms used
50 ADMM updates and all runs reached that budget. The study controls the anchor choice within the local backend.</p>""")
    pilot = data.subset['rice_pilot']
    report.page('3. Measured phase calibration', 'From selected detector rows to the full camera', f"""
<p class="lead">The phase calibration fits a 65,536 × 1,600 transmission matrix.</p>
<p>The original I12 experiment used 17,280 training and 1,920 validation patterns on 32 fixed detector
rows. Its shared prVBEM pilot learned both noise and signal variances and collapsed toward zero.
The follow-up trained on all 19,200 released calibration patterns. Its noise-only pilot kept the
initial coefficient prior fixed and transferred a posterior coefficient second moment to prGAMP.
The updated pilot at detector {pilot['detector']} used 50 iterations and produced a relative training residual
of {pilot['training_relative_residual']:.3f}.</p>"""
    +table(('Calibration protocol', 'Rows fitted', 'Train', 'Validation', 'Pooled test residual'), [
        ('I12 nominal prGAMP', '32', '17,280', '1,920', '1.000'),
        ('All-pattern prGAMP subset', '32', '19,200', '—', '0.519'),
        ('All-pattern prGAMP full camera', '65,536', '19,200', '—',
         f"{data.full['test_relative_amplitude_residual']:.5f}"),
    ],'tight matrix')
    +f"""<p>All {data.full['finite_detector_rows']:,} full-frame estimates were finite and reached the
50-iteration limit. The checker verified the estimates and replayed the error for
{data.full['test_observations']:,} test observations. There were 36,044 rows with training residual below
0.4. The larger camera population changes the pooled denominator relative to the 32-row study.</p>
<h3>I12 detector comparison</h3>"""
    +rice_methods(data)
    +"""<p class="small">Table entries are pooled test residuals on the same 32 detector coordinates.
I12 nominal limits were method iteration budgets and a 35 CPU-second safeguard. The matched
arm capped per-fit work at 8 CPU seconds with a shared preparation cost recorded separately.
All matched fits stopped at the time limit, including the prSAMP warm-start stops.
WF-500’s best nominal score came from time-limited fits.</p>""")
    report.page('4. Measured phase imaging', 'Image recovery from the fitted phase matrix',
                '<p>The known matrix was fixed during reconstruction. Wirtinger Flow ran for 500 updates after '
                'spectral initialization. A second run included all camera rows.</p>'
                +figure(phase_montage(data), 'Figure 4',
                         'All five released patterns. Image estimates are shown before denoising, with '
                         'phase alignment used only for scoring and display. Camera contrast is set per frame.')
                +phase_metrics(data)
                +'<p class="small">Majority share is the accuracy of always predicting the dominant sign '
                 'in that target. It is a descriptive reference. Both image variants fall below the reference '
                 'for every pattern, and all estimates reached the update limit.</p>')
    report.page('5. Measured amplitude audit', 'Held-out predictions with released amplitude matrices',
                '<p class="lead">64 × 64 amplitude patterns and a 256 × 256 camera</p>'
                +figure(amplitude_montage(data), 'Figure 5',
                        'Released grayscale SLM inputs and associated detector frames. The audit uses raw '
                        'camera counts before taking their square root. Column-major reshaping preserves the release orientation.')
                +amplitude_metrics(data)
                +"""<p>All six test patterns and all 65,536 detector rows entered the pooled score.
No test intensity was saturated. The released prVAMP coefficients improved the pooled residual by about
6.3% relative to released GS and improved five of the six individual frames. Both matrices have all
rows below the release script’s 0.4 training-residual threshold.</p>
<h3>6. Conclusions</h3>
<p>The strongest measured result is full phase calibration with independently checked predictions.
The phase image stage needs a separate validation against the released matrix and a solver suited
to these measured fields. The amplitude arm establishes a prediction baseline from the authors’
coefficients. Independent amplitude calibration and image reconstruction remain open.</p>""")
    report.page('Appendix', 'Local timing and reproducibility', """
<p class="lead">Single-thread measurements with P = 12N Gaussian probes</p>
<p>Local solve wall time includes per-fit initialization. The economy SVD used by prVAMP and the
pseudoinverse shared by GS are timed separately. Each size uses one seeded timing trial.
An asterisk marks a timed-out solve.</p>"""
    + local_timing(data, 'Table 1', METHODS)
    + '<h3>Shared preparation</h3>'
    + local_timing(data, 'Table 2', ('prvamp', 'gs50'))
    + f"""<p class="small">The full measured phase fit is a separate parallel job. Its cumulative tile
wall time was {data.full['total_tile_wall_seconds']/3600:.2f} hours across 2,048 tiles.
Concurrent tiles make that sum greater than elapsed time. Neither measurement is a speed
comparison against the authors’ cluster.</p>"""
    + references())
    return report


def paper_cell(row):
    if row['paper_reading'] == 'baseline or visually obscured':
        return 'baseline'
    if row['paper_reading'] == 'axis ceiling':
        return 'ceiling'
    return '≈'+number(row['paper_value'])


def local_timing(data, item, methods):
    rows = []
    for method in methods:
        values = [data.paper_at(item, method, modes=size) for size in (64, 256, 1024)]
        times = [f"{float(row['i12_value']):.3f}" +
                 ('*' if 'timed_out' in json.loads(row['i12_statuses']) else '') for row in values]
        rows.append((METHODS[method], *times))
    return table(('Method', '64 modes · s', '256 modes · s', '1,024 modes · s'),
                 rows, 'tight matrix')


def timing_table(data, item, methods):
    rows = []
    for method in methods:
        values = []
        for size in (64, 256, 1024):
            row = data.paper_at(item, method, modes=size)
            timeout = '*' if 'timed_out' in json.loads(row['i12_statuses']) else ''
            values.extend((f"{float(row['paper_value']):,.2f}", f"{float(row['i12_value']):.3f}"+timeout))
        rows.append((METHODS[method], *values))
    return table(('Method', 'Paper 64', 'I12 64', 'Paper 256', 'I12 256',
                  'Paper 1,024', 'I12 1,024'), rows, 'tight matrix')


def paper_phase_montage(data):
    headings = ('Rice input', 'Paper initial', 'Paper + BM3D', 'Local WF · filtered')
    cells = [f'<div class="panel">{value}</div>' for value in headings]
    for (raw, bm3d), i in zip(data.paper_images, (0, 2, 1)):
        cells.extend((
            panel(data.phase_targets[i].reshape(40,40,order='F'), PATTERNS[i], -1, 1),
            panel(raw, 'Published', 0, 255),
            panel(bm3d, 'Published', 0, 255),
            panel(data.phase_images['filtered'][i].reshape(40,40,order='F'),
                  f"{data.filtered[i]['binary_pattern_accuracy']:.1%} sign accuracy", -1, 1),
        ))
    return '<div style="width:125mm;margin:auto">'+montage(cells,4)+'</div>'


def comparison_report(data):
    report = Report('Transmission matrix retrieval — comparison with ICCP 2017',
                    'Comparison with Metzler et al.')
    report.page('Comparison with ICCP 2017', 'How the benchmark compares with Metzler et al.', """
<p class="lead">Evidence from the paper, the Rice release and independent local runs</p>
<h3>Abstract</h3>
<p>The local benchmark reproduces the paper’s simulation dimensions, probe families and trial counts.
Several qualitative findings carry over, especially the benefit of signed probes for prGAMP. Gaussian
PhaseLift and PhaseMax, and several binary amplitude cases, show large numerical differences.
The measured phase experiment uses the same optical test data and a full prGAMP fit, but its image
stage does not recover the paper’s recognizable shapes. The amplitude evidence currently consists of a
held-out audit of the released matrices. Overall, the evidence supports a partial reproduction.</p>
<h3>1. Correspondence by experiment</h3>"""
    +table(('Paper evidence', 'Local evidence', 'Assessment'), [
        ('Tables 1–2 · Gaussian solve and preparation time', 'Same sizes and separate solve and preparation records.', 'Different hardware, software and budgets. Equal-work speed unresolved.'),
        ('Table 3 · Solver settings', 'Same nominal iteration families and method roster.', 'Update definitions, initialization, damping and variance estimation differ.'),
        ('Figure 3 · Gaussian sampling ratio', '256 unknowns, 1N–12N, 50 trials per ratio.', 'Several methods approach the plot baseline. PhaseLift and random-anchor PhaseMax differ.'),
        ('Figures 6 and 11 · Noise sensitivity', '50 trials, 256 unknowns and 3,072 probes at each of four noise settings.', 'Signed probe advantage repeats. Amplitude subset and individual NMSE values differ.'),
        ('Figures 2, 7 and 10 · Simulated images', 'Local smiley with the same dimensions, probe counts and trial counts.', 'Main probe-family trend repeats. Target pixels and some recoveries differ.'),
        ('Figures 5 and 9 · 64 × 64 amplitude imaging', 'All six held-out measurements scored with the released GS and prVAMP matrices.', 'Prediction baseline established. Independent calibration and image recovery pending.'),
        ('Figure 13 · 40 × 40 phase imaging', 'Full prGAMP fit and local WF reconstruction of all five test patterns.', 'Optical inputs verified. Local image reconstructions fail.'),
        ('Figures 1, 4, 8, 12 and 14 · Setup and data illustrations', 'Rice source patterns and camera frames were inspected.', 'Optical capture and matrix visualizations are descriptive evidence.'),
    ])+"""
<p class="note">Published table values are transcriptions. Published plot readings are approximate
digitizations. A point on the baseline may represent zero, a small value below raster precision or
an obscured curve. A ceiling value denotes a clipped reading. The paper gives image panels for
the measured experiments without corresponding image NMSE or sign accuracy.</p>""", opening=True)
    rows = []
    for method in METHODS:
        source = data.paper_at('Figure 3', method, patterns=3072)
        record = data.row(RATIO_STUDIES[-1], method)
        stats = record['phase_nmse']
        rows.append((METHODS[method], paper_cell(source), number(stats['median']),
                     f"{number(stats['q25'])}–{number(stats['q75'])}",
                     f"{record['finite']}/50"))
    report.page('2. Gaussian measurements', 'Sampling curves and 12N endpoints',
                '<p class="lead">Dashed traces show digitized paper values. Solid traces show I12 medians.</p>'
                +figure(ratio_panel(data, PROBABILISTIC, True)+legend(PROBABILISTIC), 'Figure 1a',
                        'Probabilistic algorithms. Baseline points may overlap.')
                +figure(ratio_panel(data, OTHER, True)+legend(OTHER), 'Figure 1b',
                        'Alternating projections, Wirtinger Flow and convex formulations. I12 values beyond the view are marked with triangles.')
                +table(('Method', 'Paper · 12N', 'I12 median', 'I12 middle 50%', 'I12 finite'), rows, 'tight matrix')
                +'<p class="small">At 12N, the published WF-50 curve remains visibly above baseline. Local '
                 'PhaseMax and PhaseLift retain large errors where the published traces reach baseline. '
                 'The I12 interval is the interquartile range of finite estimates.</p>')
    rows = []
    for key in ('prvbem','prsamp','prgamp','prvamp','gs50','gs100','phasemax','wf500','phaselift'):
        a, p = [data.paper_at(f'Figure {n}', key, noise_sigma=1) for n in (6, 11)]
        rows.append((METHODS[key],paper_cell(a), number(a['i12_value'] or None),
                     paper_cell(p),number(p['i12_value'] or None)))
    selected = ('prgamp','prvamp','prsamp','gs100')
    plots = []
    for regime, n in [('amplitude',6), ('phase',11)]:
        studies = tuple(f'noise_{regime}_{sigma:g}' for sigma in NOISE)
        plots.append(f'<div><h3>Binary {regime}</h3>'
                     +chart(plot_series(data, selected, studies, f'Figure {n}'), NOISE, 'Field-noise σ',
                            bounds=(0, 1.2), size=(345, 190), title=f'Binary {regime} comparison')
                     +'</div>')
    report.page('3. Binary measurements', 'Noise sensitivity and simulated images', """
<p>The published and local runs both use 256 unknowns, 12N probes and 50 trials per noise setting.
The paper shows a strong benefit from signed probes for prGAMP, which the local simulations also show.
At σ = 1 the local amplitude medians of prVAMP and prSAMP remain well above the visible paper baseline.</p>"""
                +figure('<div class="charts">'+''.join(plots)+'</div>'+legend(selected), 'Figure 2',
                        'Dashed paper and solid I12 curves for selected methods. Triangles mark I12 values '
                        'above the displayed axis. The table preserves their magnitude.')
                +table(('Method', 'Paper amplitude', 'I12 amplitude', 'Paper phase', 'I12 phase'),
                       rows, 'tight matrix')
                +"""<p class="small">Table values are median phase NMSE at σ = 1. The four noise-level
comparisons and trial counts for the complete figure rosters are archived in the companion CSV.</p>
<h3>Image panels in Figures 2, 7 and 10</h3>
<p>Both studies show a recoverable noiseless amplitude smiley with prVAMP. The paper’s amplitude prSAMP
panel is visually clear, while the local estimate has median NMSE 20.7 under its solver limits. Both
studies show cleaner prGAMP images with signed probes. Local results for PhaseLift and PhaseMax
still show large errors. The local target is a regenerated smiley.</p>""")
    report.page('4. Computational comparison', 'Runtime and solver settings', """
<p class="lead">Seconds per fit or shared preparation step</p>
<h3>Paper Table 1 · isolated solver time</h3>"""
                +timing_table(data, 'Table 1', METHODS)
                +'<h3>Paper Table 2 · reusable preparation</h3>'
                +timing_table(data, 'Table 2', ('prvamp','gs50'))
                +"""<p class="small">In the preparation table, prVAMP is the economy SVD and GS-50 is the
pseudoinverse. All timings use Gaussian probes at P = 12N. Asterisk marks a local timeout.</p>
<p>The 1,024-mode PhaseLift fit took 12,321 seconds in the paper. I12 hit its 20 CPU-second
safeguard and recorded 24.97 seconds of elapsed solve time. The latter is the cost of an interrupted run.
I12 recorded one timing trial per size using one numerical thread. The hardware, code backends
and stopping conditions prevent an equal-work speed claim.</p>
<h3>Paper Table 3 · implementation differences</h3>
<p>I12 uses the named algorithm families and nominal budgets. Local PhaseLift uses proximal
updates, and PhaseMax uses ADMM with a random simulation anchor. Changing just that anchor
to a spectral estimate moved the local Gaussian 12N median from 0.939 to 1.55 × 10<sup>−6</sup>
in a separate experiment. The spectral result uses a different initialization than Table 3.
For the measured phase follow-up, the prior transfer uses a noise-only prVBEM pilot and a posterior
coefficient second moment. Exact equivalence to the authors’ pilot and damping implementation is unverified.</p>""")
    report.page('5. Measured phase experiment', 'Matched test frames, different image outcomes', """
<p>The three published Figure 13 inputs match the Rice test array at IDs 0, 2 and 1, in that order.
All 1,600 SLM cells match for each; the corresponding camera-frame correlations with the published
panels range from 0.98784 to 0.98861 [3]. Our full fit used all 19,200 calibration patterns and
retained all 65,536 detector estimates for evaluation.</p>"""
    +figure(paper_phase_montage(data), 'Figure 3',
            'Paper panels are cropped from Figure 13 in [1]. The local panel shows the phase-aligned '
            'real part of the filtered WF estimate before denoising. The paper shows recognizable '
            'patterns before BM3D. The local results do not show corresponding forms.')
    +table(('Phase matrix', 'Pooled test residual', 'Provenance'), [
        ('Local prGAMP','0.47724','Independent 19,200-pattern full fit'),
        ('Rice prVAMP','0.48474','Released fitted matrix'),
        ('Rice GS','0.48896','Released fitted matrix'),
    ])
    +"""<p>These scores replay the five known test inputs through each matrix. The released GS and
prVAMP matrices are reference baselines. Figure 13 uses a prGAMP matrix and the paper gives no
comparable numerical prediction score. Our filtered image NMSE is 1.090–1.129 and sign
accuracy is 53.6–55.1%. Similar forward residuals leave open whether the performance gap comes
from the inverse solver, the structure of the fitted matrix, or both.</p>""")
    report.page('6. Measured amplitude experiment', 'What remains before claiming reproduction', """
<p class="lead">The complete 64 × 64 Rice release supports a new calibration run.</p>
<p>The paper’s amplitude results use prVAMP calibration and show three
decoded patterns before and after BM3D, with 256 × 256 detector speckle. In the
current audit, six released 64 × 64 test patterns were propagated through each
published fitted matrix to evaluate held-out forward prediction. All pixels were retained.</p>"""
    +amplitude_metrics(data)
    +"""<p>The paper reports that about 98% of rows passed its 0.4 screening threshold in its amplitude
experiment. The released prVAMP residual vector has 65,536 of 65,536 rows below that threshold.
These describe different artifacts and may reflect differences in calibration or release processing.
The held-out scores above cannot quantify the agreement of reconstructed images in Figure 9.</p>
<h3>Remaining empirical checks</h3>
<ol>
<li>Run image recovery on the same phase frames using the released matrix as a control. Compare image
accuracy on the released matrix and the independently fitted one using one fixed inverse solver.</li>
<li>Fit an independent amplitude TM from the 49,152 released probe pairs. Run measured image recovery
with the fitted and released matrices and record raw and denoised scores.</li>
<li>Resolve solver-backend differences and rerun a controlled timing comparison at matched work or
matched accuracy. Keep shared SVD and pseudoinverse costs separate.</li>
</ol>"""
    +references())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True)
    parser.add_argument('--amplitude-data', type=Path, required=True)
    parser.add_argument('--ghostscript', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = Evidence(args.amplitude_data, args.paper, args.ghostscript, args.output)
    results_report(data).write(args.output/'tm_retrieval_results.html')
    comparison_report(data).write(args.output/'tm_retrieval_paper_comparison.html')


if __name__ == '__main__':
    main()
