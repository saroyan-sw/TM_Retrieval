"""Verify saved full-camera phase calibration tiles against Rice test frames."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from run_iccp_phase_full import RAW, load_probes, sha256


def check(output, require_complete=False):
    protocol = json.loads((output/'protocol.json').read_text(encoding='utf-8'))
    for name, expected in protocol['raw_sha256'].items():
        if sha256(RAW/name) != expected:
            raise ValueError(f'Raw file changed: {name}')
    X = load_probes('XH_test')
    seen = set()
    sse = energy = 0.
    observations = finite = 0
    with h5py.File(RAW/'YH_squared_test.mat', 'r') as handle:
        camera = handle['YH_squared_test']
        for path in sorted((output/'tiles').glob('*.json')):
            record = json.loads(path.read_text(encoding='utf-8'))
            ids = np.asarray(record['detector_ids'], dtype=int)
            if len(ids) == 0 or any(int(i) in seen for i in ids):
                raise ValueError(f'Duplicate or empty detector tile: {path}')
            seen.update(map(int, ids))
            if record['status'] != 'max_iter_reached':
                continue
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['detector_ids'], ids)
                A = saved['A']
            if A.shape != (len(ids), protocol['input_modes']) or not np.isfinite(A).all():
                raise ValueError(f'Invalid estimates: {path}')
            observed = np.sqrt(camera[ids, :].T.astype(float))
            predicted = np.abs(X @ A.T)
            delta = predicted - observed
            tile_sse = float(np.sum(delta*delta))
            tile_energy = float(np.sum(observed*observed))
            np.testing.assert_allclose(record['test_squared_error'], tile_sse, rtol=1e-10)
            np.testing.assert_allclose(record['test_energy'], tile_energy, rtol=1e-12)
            assert record['test_count'] == observed.size
            sse += tile_sse
            energy += tile_energy
            observations += observed.size
            finite += len(ids)
    summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    assert summary['completed_detector_rows'] == len(seen)
    assert summary['finite_detector_rows'] == finite
    assert summary['test_observations'] == observations
    np.testing.assert_allclose(summary['test_relative_amplitude_residual'], np.sqrt(sse/energy), rtol=1e-10)
    if require_complete and seen != set(range(protocol['detector_rows'])):
        raise ValueError(f'Full camera incomplete: {len(seen)}/{protocol["detector_rows"]} detector rows')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/iccp2017_phase_full'))
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    report = check(args.output, args.require_complete)
    print(f"Verified {report['finite_detector_rows']}/{report['planned_detector_rows']} detector estimates")


if __name__ == '__main__':
    main()
