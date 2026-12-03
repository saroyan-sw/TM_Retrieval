"""Reconstruct Rice test patterns from a complete calibrated phase-SLM TM."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from tmbench.imaging import ImageReconstructor, image_metrics
from run_iccp_phase_full import RAW, load_probes


def load_matrix(tiles, max_training_residual=None):
    records = sorted(tiles.glob('*.json'))
    if not records:
        raise ValueError('No calibration tiles found')
    seen = np.zeros(65536, bool)
    accepted = []
    for path in records:
        record = json.loads(path.read_text(encoding='utf-8'))
        ids = np.asarray(record['detector_ids'], dtype=int)
        if (np.any(ids < 0) or np.any(ids >= 65536) or
                len(np.unique(ids)) != len(ids) or seen[ids].any()):
            raise ValueError(f'Duplicate detectors in {path}')
        seen[ids] = True
        if record['status'] == 'max_iter_reached':
            residuals = np.asarray(record['training_relative_residuals'], dtype=float)
            if residuals.shape != ids.shape or not np.isfinite(residuals).all():
                raise ValueError(f'Invalid training residuals in {path}')
            keep = (np.ones(len(ids), bool) if max_training_residual is None else
                    residuals < max_training_residual)
            accepted.append((path.with_suffix('.npz'), ids, keep))
    if not seen.all():
        raise ValueError(f'Incomplete calibration: {seen.sum()}/65536 detector rows recorded')
    count = sum(int(keep.sum()) for _, _, keep in accepted)
    if count < 6400:
        raise ValueError(f'Need at least 6,400 finite detector rows; found {count}')
    rows = np.empty((count, 1600), complex)
    detector_ids = np.empty(count, int)
    offset = 0
    for path, ids, keep in accepted:
        with np.load(path, allow_pickle=False) as tile:
            np.testing.assert_array_equal(tile['detector_ids'], ids)
            block = tile['A']
        if block.shape != (len(ids), 1600) or not np.isfinite(block).all():
            raise ValueError(f'Invalid detector estimates in {path}')
        size = int(keep.sum())
        rows[offset:offset+size] = block[keep]
        detector_ids[offset:offset+size] = ids[keep]
        offset += size
    return rows, detector_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=Path('runs/iccp2017_phase_full'))
    parser.add_argument('--output', type=Path, default=Path('runs/iccp2017_phase_images'))
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--method', choices=('gs_prvamp', 'gs', 'real_gs', 'wf', 'wf_original'), default='gs_prvamp')
    parser.add_argument('--max-training-residual', type=float, default=.4,
                        help='Optional row filter for the paper-style 0.4 training-residual rule')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('Iterations must be positive')
    if args.max_training_residual is not None and args.max_training_residual <= 0:
        parser.error('Training residual threshold must be positive')
    try:
        matrix, detector_ids = load_matrix(args.calibration/'tiles', args.max_training_residual)
    except ValueError as error:
        parser.error(str(error))
    targets = load_probes('XH_test')
    with h5py.File(RAW/'YH_squared_test.mat', 'r') as handle:
        intensities = handle['YH_squared_test'][detector_ids, :].T.astype(float)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('Use an empty output directory; previous reconstructions are preserved')
    model = ImageReconstructor(matrix, args.method)
    results = []
    for index, (target, intensity) in enumerate(zip(targets, intensities)):
        estimate, info = model.reconstruct(intensity, seed=[20261127, index, 41], iterations=args.iterations)
        metrics = dict(info, **image_metrics(matrix, intensity, estimate, target))
        with (args.output/f'test_{index}.npz').open('wb') as stream:
            np.savez(stream, estimate=estimate, target=target)
        results.append(dict(test_pattern_id=index, detector_rows=int(len(detector_ids)),
                            max_training_residual=args.max_training_residual, **metrics))
        print(f'test {index}: NMSE {metrics["phase_nmse"]:.4g}', flush=True)
    (args.output/'summary.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
