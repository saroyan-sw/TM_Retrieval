"""Diagnostic of WF scale sensitivity on the first released phase test frame."""
import json
from pathlib import Path
import time

import h5py
import numpy as np

from reconstruct_iccp_phase import load_matrix
from run_iccp_phase_full import RAW, load_probes
from tmbench.solvers.wf import WirtingerFlow, WFConfig
from tmbench.solvers.prvamp.utils import phase_nmse, align_phase


def main():
    output = Path('runs/iccp2017_imaging_scale_diagnostic')
    output.mkdir(parents=True, exist_ok=True)
    matrix, ids = load_matrix(Path('runs/iccp2017_phase_full/tiles'), .4)
    with h5py.File(RAW/'YH_squared_test.mat') as handle:
        intensity = handle['YH_squared_test'][ids, 0].astype(float)
    target = load_probes('XH_test')[0]
    solver = WirtingerFlow(matrix)
    initial = solver.spectral_initialize(intensity, iterations=50, seed=[20261127, 0, 41])
    energy = float(np.mean(np.abs(matrix)**2))
    report = dict(test_pattern_id=0, detector_rows=len(ids), mean_matrix_entry_power=energy,
                  normalization_gradient_multiplier=1/energy**2, diagnostic=True, variants=[])
    for label, design, observations, policy in (
        ('raw_original', matrix, intensity, 'original'),
        ('unit_entry_power_original', matrix/np.sqrt(energy), intensity/energy, 'original'),
        ('unit_entry_power_adaptive', matrix/np.sqrt(energy), intensity/energy, 'adaptive'),
    ):
        model = WirtingerFlow(design)
        start = time.perf_counter()
        try:
            result = model.fit(observations, initial.copy(), WFConfig(policy=policy, max_iter=500))
            aligned = align_phase(result.x, target)
            record = dict(label=label, status=result.status, iterations=len(result.history),
                          nmse=phase_nmse(result.x, target),
                          sign_accuracy=float(np.mean(np.where(aligned.real >= 0, 1, -1) == target)),
                          measurement_residual=float(np.linalg.norm(abs(matrix@result.x)-np.sqrt(intensity))/np.linalg.norm(np.sqrt(intensity))),
                          relative_update_from_initializer=float(np.linalg.norm(result.x-initial)/np.linalg.norm(initial)),
                          loss_ratio=result.final_loss/result.initial_loss)
        except FloatingPointError as error:
            record = dict(label=label, status='failed', reason=str(error))
        record['seconds'] = time.perf_counter()-start
        report['variants'].append(record)
        print(record, flush=True)
        (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
