"""Paired ICCP Gaussian 12N check of PhaseMax anchor interpretation."""

import json
from pathlib import Path

import numpy as np

from run_i12 import read_json, simulate
from tmbench.solvers.phasemax import OperatorPhaseMax, PhaseMaxConfig
from tmbench.solvers.prvamp.utils import complex_normal, phase_nmse
from tmbench.solvers.wf import WirtingerFlow


def main():
    cfg = read_json(Path('configs/benchmarks/iccp2017_i12.json'))
    outcomes = []
    for trial in range(cfg['sweep_trials']):
        case = ('ratio_gaussian_12', 'gaussian', 256, 12, 0., trial, 1, False)
        X, y, truth, _, seed = simulate(case, cfg)
        solver = OperatorPhaseMax(X, PhaseMaxConfig(max_iter=50, solver_time_limit_seconds=3600))
        wf = WirtingerFlow(X)
        anchors = dict(
            random=complex_normal(np.random.default_rng([*seed, 12]), 256),
            spectral=wf.spectral_initialize(y*y, iterations=50, seed=[*seed, 12]),
        )
        for policy, anchor in anchors.items():
            result = solver.fit(y, anchor)
            outcomes.append(dict(trial=trial, anchor_policy=policy, status=result.status,
                                 phase_nmse=float(phase_nmse(result.x, truth)),
                                 relative_amplitude_violation=
                                 result.diagnostics['relative_amplitude_violation']))
    summary = {}
    for policy in ('random', 'spectral'):
        group = [record for record in outcomes if record['anchor_policy'] == policy]
        summary[policy] = dict(median_phase_nmse=float(np.median([r['phase_nmse'] for r in group])),
                               q25_phase_nmse=float(np.quantile([r['phase_nmse'] for r in group], .25)),
                               q75_phase_nmse=float(np.quantile([r['phase_nmse'] for r in group], .75)),
                               statuses={status: sum(r['status'] == status for r in group)
                                         for status in sorted({r['status'] for r in group})})
    output = Path('docs/results/phasemax_anchor_study.json')
    output.write_text(json.dumps(dict(protocol='Gaussian 256 modes, 3072 probes, 50 paired trials, 50 ADMM updates',
                                      summary=summary, trials=outcomes), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
