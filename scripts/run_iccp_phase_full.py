"""Resumable full-camera Rice phase-SLM prGAMP calibration.

Uses all 19,200 released calibration pairs and the five released test pairs.
The shared variance pilot must be produced by run_i12.py with the paper phase
configuration. Detector tiles are independent and keep all 1,600 input modes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np

from tmbench.solvers.bayes import Design, prgamp_batch


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'data/manifests/rice_phase_slm_40x40.json'
RAW = ROOT/'data/raw/phase_slm_40x40'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_probes(name):
    with h5py.File(RAW/f'{name}.mat', 'r') as handle:
        stored = handle[name][...].T
    if stored.shape[1] != 1600 or not np.isin(stored, (-255, 255)).all():
        raise ValueError(f'Unexpected Rice phase-probe encoding in {name}')
    return stored.astype(np.float64) / 255


def summarize(output, planned=65536):
    files = sorted((output/'tiles').glob('*.json'))
    records = [json.loads(path.read_text(encoding='utf-8')) for path in files]
    finite = sum(len(record['detector_ids']) for record in records if record['status'] == 'max_iter_reached')
    count = sum(record.get('test_count', 0) for record in records)
    sse = sum(record.get('test_squared_error', 0.) for record in records)
    energy = sum(record.get('test_energy', 0.) for record in records)
    report = dict(planned_detector_rows=planned, completed_detector_rows=sum(len(r['detector_ids']) for r in records),
                  finite_detector_rows=finite, test_observations=count,
                  test_relative_amplitude_residual=float(np.sqrt(sse/energy)) if energy else None,
                  test_amplitude_mse=sse/count if count else None,
                  tile_statuses={status: sum(len(r['detector_ids']) for r in records if r['status'] == status)
                                 for status in sorted({r['status'] for r in records})},
                  total_tile_wall_seconds=sum(r['wall_seconds'] for r in records))
    write_json(output/'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('runs/iccp2017_phase_calibration/rice_pilot.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/iccp2017_phase_full'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=65536)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.summarize_only:
        print(json.dumps(summarize(args.output), indent=2))
        return
    if not (0 <= args.start < args.stop <= 65536) or args.batch_size < 1:
        parser.error('Require 0 <= start < stop <= 65536 and a positive batch size')
    if args.start % args.batch_size or (args.stop != 65536 and args.stop % args.batch_size):
        parser.error('Start and nonfinal stop must align with batch size for resumable tiles')

    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for filename, spec in manifest['file_layout'].items():
        if sha256(RAW/filename) != spec['sha256']:
            raise ValueError(f'Rice release hash mismatch: {filename}')
    pilot = json.loads(args.pilot.read_text(encoding='utf-8'))
    if (pilot.get('training_policy') != 'all_calibration' or
            pilot.get('pilot_policy') != 'learn_noise_posterior_prior' or
            pilot.get('detector') != 8208):
        raise ValueError('Expected the verified all-calibration, noise-only 8208 pilot')
    output = args.output
    (output/'tiles').mkdir(parents=True, exist_ok=True)
    signature = dict(dataset_id=manifest['dataset_id'],
                     raw_sha256={name: spec['sha256'] for name, spec in manifest['file_layout'].items()},
                     pilot_sha256=sha256(args.pilot), batch_size=args.batch_size,
                     iterations=50, damping_new_fraction=.2, input_modes=1600,
                     calibration_patterns=19200, detector_rows=65536,
                     solver_source_sha256=sha256(ROOT/'src/tmbench/solvers/bayes.py'),
                     runner_source_sha256=sha256(Path(__file__)))
    signature_path = output/'protocol.json'
    if signature_path.exists():
        if json.loads(signature_path.read_text(encoding='utf-8')) != signature:
            raise ValueError('Protocol changed. Use a different output directory.')
    else:
        write_json(signature_path, signature)

    X = load_probes('XH_train')
    X_test = load_probes('XH_test')
    if X.shape != (19200, 1600) or X_test.shape != (5, 1600):
        raise ValueError('Unexpected Rice calibration or test dimensions')
    design = Design(X)
    with h5py.File(RAW/'YH_squared_train.mat', 'r') as train_handle, \
            h5py.File(RAW/'YH_squared_test.mat', 'r') as test_handle:
        train = train_handle['YH_squared_train']
        test = test_handle['YH_squared_test']
        for first in range(args.start, args.stop, args.batch_size):
            last = min(first + args.batch_size, args.stop)
            destination = output/'tiles'/f'{first:05d}_{last:05d}'
            record_path = destination.with_suffix('.json')
            if record_path.exists():
                if json.loads(record_path.read_text(encoding='utf-8'))['detector_ids'] != list(range(first, last)):
                    raise ValueError(f'Unexpected detector IDs in {record_path}')
                continue
            started = time.perf_counter()
            ids = np.arange(first, last)
            train_counts = train[first:last, :]
            test_counts = test[first:last, :]
            if np.any(train_counts == 255) or np.any(test_counts == 255):
                write_json(record_path, dict(detector_ids=ids.tolist(), status='saturated',
                                             wall_seconds=time.perf_counter()-started))
                continue
            y = np.sqrt(train_counts.T.astype(float))
            try:
                estimates = prgamp_batch(
                    design, y, pilot['noise_variance'], pilot['prior_variance'],
                    dict(max_iter=50, damping=.2),
                    [[20261127, int(detector), 12] for detector in ids],
                )
                predicted = np.abs(X_test @ estimates.T)
                observed = np.sqrt(test_counts.T.astype(float))
                difference = predicted - observed
                training_prediction = np.abs(X @ estimates.T)
                training_energy = np.sum(y*y, axis=0)
                training_error = np.sum((training_prediction-y)**2, axis=0)
                with destination.with_suffix('.tmp').open('wb') as stream:
                    np.savez(stream, A=estimates, detector_ids=ids)
                destination.with_suffix('.tmp').replace(destination.with_suffix('.npz'))
                write_json(record_path, dict(
                    detector_ids=ids.tolist(), status='max_iter_reached', iterations=50,
                    training_relative_residuals=np.sqrt(training_error/training_energy).tolist(),
                    test_squared_error=float(np.sum(difference*difference)),
                    test_energy=float(np.sum(observed*observed)), test_count=int(observed.size),
                    wall_seconds=time.perf_counter()-started,
                ))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                write_json(record_path, dict(detector_ids=ids.tolist(), status='failed',
                                             reason=str(error), wall_seconds=time.perf_counter()-started))
            print(f'{last}/{args.stop} detector rows processed', flush=True)
    print(json.dumps(summarize(output), indent=2))


if __name__ == '__main__':
    main()
