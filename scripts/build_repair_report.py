"""Build a compact scientific report from completed repair validation artifacts."""
import json
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from tmbench.solvers.prvamp.utils import align_phase

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/results'
METHODS=['prgamp','prsamp','prvbem','prvamp','gs50','gs100','wf50','wf500','phaselift','phasemax']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def page(title,lines):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(.08,.94,title,fontsize=18,weight='bold')
    wrapped='\n\n'.join('\n'.join(textwrap.wrap(line,96)) for line in lines)
    fig.text(.08,.89,wrapped,fontsize=10,va='top',linespacing=1.5)
    return fig


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    simulation=read(OUT/'repair_validation_final_summary.json')
    if simulation['completion']['simulation']['recorded'] != simulation['completion']['simulation']['attempted']:
        raise ValueError('Simulation validation is incomplete')
    paths={name:ROOT/'runs'/name for name in ['repair_phase_author_final','repair_phase_real',
        'repair_amplitude_author','repair_phase_calibration_final','repair_amplitude_calibration_batched']}
    summaries={name:read(path/'summary.json') for name,path in paths.items()}
    for name,data in summaries.items():
        if data['completed']!=data['planned']:
            raise ValueError(f'Incomplete experiment: {name}')
        (OUT/f'{name}_summary.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    report=OUT/'reproduction_repair_validation.pdf'
    with PdfPages(report) as pdf:
        fig=page('Reproduction repair validation',[
            '3 December 2026. This report separates verified software repairs from scientific reproduction. '
            'The paper is Metzler et al., ICCP 2017, DOI 10.1109/ICCPHOT.2017.7951483. The reference workflow '
            'is the November 2017 Rice release; prVAMP equations were checked against GAMPmatlab SVN r633.',
            'Validation: five paired trials per 256-mode Gaussian, signed-binary and amplitude-binary checkpoint '
            'at 12N measurements, plus three 64-mode image smoke cases and alternate variance-policy checks: '
            '200 fits total. This is a diagnostic subset, not the full 50-trial sweep or 1024-mode image experiment.',
            'Corrections include WF scale compensation; a separate reference-based prVAMP path; guarded Bayesian '
            'pilots; real-probe PhaseMax initialization; PhaseLift backtracking, rank-two extraction and adequate '
            'iteration budgets; prSAMP variance safeguards and best-iterate retention; and explicit failure/coverage metrics.',
            'Paper-style phase-only NMSE remains available. Conjugation-aware NMSE is additionally reported for '
            'real probes. Error medians condition on finite estimates; coverage, divergence and warm-start fallback '
            'counts must be read with them. PhaseLift/PhaseMax use up to 1000 local iterations, so their times '
            'are not a matched-budget reproduction of the paper.',
            'Measured imaging uses every released test frame. The author-matrix controls establish the inverse '
            'workflow separately from independent calibration. The real-input GS variant is an explicit extension '
            'selected by measured amplitude residual only. No target enters initialization, fitting or restart selection.',
            'Independent calibration uses a fixed 32-detector sample at full input resolution. Its pattern-rejection '
            'score uses those 32 independently fitted GS rows, rather than all 65,536 rows in the released full '
            'calibration procedure. Full independent amplitude calibration and paper-level image reproduction '
            'are not established by this validation.'
        ])
        pdf.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(8.27,11.69))
        for ax,study,label in zip(axes,['ratio_gaussian_12','noise_phase_1','noise_amplitude_1'],
                                 ['Complex Gaussian, noiseless','Signed binary, field sigma = 1','Amplitude binary, field sigma = 1']):
            rows={r['method']:r for r in simulation['simulation'] if r['study']==study and r['variance_policy']!='training_energy'}
            cells=[]
            for method in METHODS:
                row=rows[method]
                fmt=lambda key: f"{row[key]['median']:.3g}" if key in row else '—'
                cells.append([method,fmt('phase_nmse'),fmt('phase_conjugation_nmse'),
                              f"{row['finite']}/{row['attempted']}",str(row['numerically_diverged']),str(row['warm_start_returned'])])
            ax.axis('off'); ax.set_title(label,loc='left',fontsize=12)
            table=ax.table(cellText=cells,colLabels=['Method','Phase NMSE','+ conjugation','Finite','Diverged','Warm only'],
                           cellLoc='center',loc='center')
            table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1,1.25)
        fig.suptitle('All algorithm checkpoints: finite medians and coverage',fontsize=14)
        fig.tight_layout(rect=(.03,.03,.97,.96)); pdf.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(4,5,figsize=(10,8))
        for index in range(5):
            with np.load(paths['repair_phase_real']/f'test_{index}.npz') as data:
                truth=data['target']
            images=[truth]
            for folder in ['iccp2017_phase_images_filtered','repair_phase_author_final','repair_phase_real']:
                with np.load(ROOT/'runs'/folder/f'test_{index}.npz') as data:
                    images.append(align_phase(data['estimate'],truth).real)
            for row,values in enumerate(images):
                axes[row,index].imshow(values.reshape((40,40),order='F'),cmap='gray',vmin=-1,vmax=1)
                axes[row,index].set_xticks([]); axes[row,index].set_yticks([])
                if index==0:
                    axes[row,index].set_ylabel(['Target','Old WF / our TM','Release path / author TM','Real GS / our TM'][row],fontsize=9)
                if row==0: axes[row,index].set_title(f'Test {index}')
        fig.suptitle('Phase imaging: common [-1, 1] display scale; evaluation phase alignment only',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(OUT/'reproduction_repair_phase_images.png',dpi=180)
        pdf.savefig(fig); plt.close(fig)
        phase=summaries['repair_phase_calibration_final']; amp=summaries['repair_amplitude_calibration_batched']
        lines=[]
        for name,data in [('Phase 40x40',phase),('Amplitude 64x64',amp)]:
            improvements=sum(r['selected']=='prvamp' for r in data['rows'])
            lines.append(f"{name}: {data['completed']}/{data['planned']} independently fitted detector rows. "
                f"prVAMP replaced GS on {improvements} rows using retained-training residual only. "
                f"Pooled held-out amplitude residual: {data['test_relative_amplitude_residual']:.5f}. "
                f"Retained calibration patterns: {data['retained_patterns']}.")
        lines.extend([
            'The released GS helper omits the imaginary unit in exp(2*pi*rand). With real calibration probes '
            'this traps the iteration in a real subspace. Independent calibration uses actual random complex '
            'phases, and a regression test verifies the failure and correction. This release-code issue is '
            'not attributed to the original published experiment; our historical GS baseline already used complex starts.',
            'prSAMP can still become numerically unstable. Returned warm starts or earlier iterates are explicitly '
            'labelled. A usable fallback is not proof that swept updates recovered the signal. prGAMP and original '
            'WF failures on nonzero-mean amplitude probes are also consistent with limitations discussed in the paper.',
            'Remaining reproduction requirements: full-sized independent amplitude TM, a full matched corrected '
            'sweep, uncertainty over 50 trials, the full-size image examples, historical executable parity, and '
            'measured reconstructions matching published image quality. Numerical convergence and low data '
            'residual alone do not establish successful image recovery.'
        ])
        fig=page('Measured calibration and remaining limits',lines); pdf.savefig(fig); plt.close(fig)
    print(report)


if __name__=='__main__':
    main()
