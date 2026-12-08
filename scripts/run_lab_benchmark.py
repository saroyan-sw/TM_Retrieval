"""Benchmark the I12 solver configurations on a captured lab train/test split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
import scipy

from run_i12 import (BLAS_ENV, MATCHED, METHODS, peak_working_set, read_json, run_jobs,
                     summarize_group, timed_prepare, write_arrays)
from tmbench.acquisition import ReadoutSpec, load_capture
from tmbench.acquisition.patterns import LEVELS_PER_2PI
from tmbench.benchmark import (AMP_METHODS, PAPER_ITERATIONS, fit, method_family,
                               prediction_metrics, training_variances)
from tmbench.data import CalibrationSplit
from tmbench.fit import write_json
from tmbench.solvers.bayes import Design, prvbem


DEFAULT_CAPTURE = Path('data/lab_random_phase_64_002.zip')
DEFAULT_OUTPUT = Path('runs/lab_model_benchmark')
RAW_COUNTS = ReadoutSpec(channel='all', block=1, full_scale=1.)
BASELINE = ('reference', 'train_mean_intensity')
SEED = 20261127
FRACTION = .01
MATCHED_ITERATIONS = 2000
ITERATIONS = dict(PAPER_ITERATIONS, phaselift=1000, phasemax=1000)
CPU_LIMITS = {'nominal': 35., 'matched': 8.}


def file_hash(paths):
    digest = hashlib.sha256()
    for path in paths:
        with path.open('rb') as file:
            for chunk in iter(lambda: file.read(1024**2), b''):
                digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def capture_directory(path):
    if path.is_dir():
        yield path
        return
    with ZipFile(path) as archive, TemporaryDirectory(prefix='tmbench_lab_') as directory:
        candidates = [item for item in archive.namelist()
                      if PurePosixPath(item).name == 'metadata.json']
        if len(candidates) != 1:
            raise ValueError('The archive must contain exactly one capture metadata.json')
        root = PurePosixPath(candidates[0]).parent
        target = Path(directory)
        # Read only the expected capture files. Paths inside the ZIP are never extracted.
        names = ['metadata.json'] + [f'{stage}/{name}.npy'
                                     for stage in ('train', 'test') for name in ('frames', 'levels')]
        for name in names:
            member = (root / name).as_posix()
            if archive.namelist().count(member) != 1:
                raise ValueError(f'The archive must contain exactly one {member}')
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open('wb') as out:
                shutil.copyfileobj(source, out)
        yield target


def source_files(capture):
    if capture.is_file():
        return [capture]
    return [capture / 'metadata.json'] + [capture / split / f'{name}.npy'
                                          for split in ('train', 'test') for name in ('frames', 'levels')]


def valid_counts(intensity, adc_max):
    return np.isfinite(intensity) & (intensity >= 0) & (intensity < adc_max)


def prepare_capture(capture, detector_count, output):
    data = output / 'lab_data.npz'
    provenance = output / 'data_info.json'
    source_hash = file_hash(source_files(capture))
    if data.exists() and provenance.exists():
        info = read_json(provenance)
        if (info['source_sha256'] != source_hash or info['requested_detectors'] != detector_count
                or info['data_sha256'] != file_hash([data])):
            raise ValueError('Capture, detector count or lab data cache changed. Choose a new output path.')
        return info

    with capture_directory(capture) as directory:
        train, test = (load_capture(directory, stage, RAW_COUNTS) for stage in ('train', 'test'))
    metadata = train['metadata']
    for name, stage in [('train', train), ('test', test)]:
        if (not len(stage['frames']) or len(stage['frames']) != len(stage['fields'])
                or metadata['splits'][name]['n_completed'] != metadata['splits'][name]['n_requested']):
            raise ValueError(f'Incomplete or unpaired {name} stage')
    if (train['frames'].shape[1:] != test['frames'].shape[1:]
            or train['fields'].shape[1] != test['fields'].shape[1]):
        raise ValueError('Train and test frames and probes must have matching dimensions')

    # Check probe disjointness up to global phase in the integer command domain.
    # uint8 command wrap is reported in the capture's field encoding.
    commands = [np.asarray(stage['levels'], dtype=np.int64) for stage in (train, test)]
    unique = [set(map(tuple, (levels - levels[:, :1]) % LEVELS_PER_2PI)) for levels in commands]
    if any(len(items) != len(levels) for items, levels in zip(unique, commands)) or unique[0] & unique[1]:
        raise ValueError('Repeated or overlapping train/test probes up to global phase')
    rank = int(np.linalg.matrix_rank(train['fields']))
    if rank != train['fields'].shape[1]:
        raise ValueError(f'Training probe matrix has rank {rank} and cannot calibrate every input mode')

    frame_shape = train['frames'].shape[1:]
    adc_max = 2**int(metadata['devices']['camera']['settings']['ADCResolution']) - 1
    clean = np.flatnonzero(valid_counts(train['frames'], adc_max).all(axis=0).ravel())
    if not len(clean):
        raise ValueError('No detectors have complete, unclipped training observations')
    count = len(clean) if detector_count == 'all' else min(detector_count, len(clean))
    ids = clean[np.linspace(0, len(clean) - 1, count, dtype=int)]
    arrays = dict(detector_ids=ids, train_clean_ids=clean, frame_shape=frame_shape, adc_max=adc_max)
    for name, stage in [('train', train), ('test', test)]:
        frames = stage['frames']
        intensity = frames.reshape(len(frames), -1)[:, ids]
        split = CalibrationSplit(stage['fields'], intensity, valid_counts(intensity, adc_max),
                                 np.arange(len(frames)), ids)
        arrays.update({f'{name}_{key}': value for key, value in dict(
            X=split.X, levels=stage['levels'], intensity=intensity, Y=split.amplitudes,
            valid=split.valid, indices=split.source_indices, frames=frames,
        ).items()})
    write_arrays(data, **arrays)

    info = dict(
        capture=str(capture), source_sha256=source_hash, data_sha256=file_hash([data]),
        requested_detectors=detector_count, detector_ids=ids.tolist(), frame_shape=list(frame_shape),
        raw_detector_count=int(np.prod(frame_shape)), train_clean_detector_count=len(clean),
        selection='Evenly spaced indices in the row-major train-clean detector IDs',
        detector_index='row * frame width + column', adc_max=adc_max, intensity_unit='raw counts',
        input_modes=rank, levels_per_2pi=LEVELS_PER_2PI, train_probes=len(train['fields']),
        test_probes=len(test['fields']), train_observations=int(arrays['train_valid'].sum()),
        test_observations=int(arrays['test_valid'].sum()), started=metadata['started'],
        finished=metadata.get('finished'), capture_protocol=metadata['protocol'],
    )
    write_json(provenance, info)
    return info


def make_pilot(output):
    path = output / 'pilot.json'
    if path.exists():
        return read_json(path)
    with np.load(output / 'lab_data.npz', allow_pickle=False) as data:
        X, Y, ids = data['train_X'], data['train_Y'], data['detector_ids']
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    design = Design(X, gram=True)
    attempts = []
    for index, detector in enumerate(ids):
        if index == 4:
            break
        y = Y[:, index]
        noise, prior = training_variances(X, y, FRACTION)
        record = dict(detector=int(detector), initial_noise=noise, initial_prior=prior, healthy=False)
        try:
            result = prvbem(design, y, noise, prior,
                            dict(max_iter=50, min_iter=50, learn_noise=True, learn_prior=False),
                            [SEED, int(detector), 501])
            posterior_prior = float(np.mean(abs(result.x)**2 + result.variance))
            energy_ratio = float(np.mean(abs(result.z)**2) / np.mean(y**2))
            healthy = bool(np.isfinite(posterior_prior) and posterior_prior > 0
                           and np.isfinite(result.noise_variance) and result.noise_variance > 0
                           and energy_ratio >= 1e-8)
            record.update(
                healthy=healthy, status=result.status, iterations=len(result.history),
                noise_variance=result.noise_variance, prior_variance=posterior_prior,
                predicted_to_observed_energy=energy_ratio,
                training_relative_residual=result.history[-1]['relative_amplitude_residual'],
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            record.update(status='failed', reason=str(error))
        attempts.append(record)
        if record['healthy']:
            break
    chosen = attempts[-1]
    pilot = dict(policy='learn_noise_posterior_prior' if chosen['healthy'] else 'local_training_moments',
                 **chosen, attempts=attempts, cpu_seconds=time.process_time() - start_cpu,
                 wall_seconds=time.perf_counter() - start_wall)
    write_json(path, pilot)
    return pilot


def slim_history(history):
    if len(history) > 120:
        # Keep the first iterations and sample the rest, including the final update.
        chosen = list(range(20)) + np.linspace(20, len(history) - 1, 100, dtype=int).tolist()
        history = [history[index] for index in chosen]
    return [{key: value for key, value in row.items()
             if key in ('iteration', 'relative_amplitude_residual', 'relative_change', 'message_change',
                        'intensity_loss', 'step_size', 'backtracks', 'stabilized', 'variance_relative_change')
             and np.isfinite(value)} for row in history]


def run_family(family, tasks, indices, output, pilot):
    with np.load(output / 'lab_data.npz', allow_pickle=False) as data:
        ids = data['detector_ids']
        pending = [(arm, method, index, output / 'lab' / arm / method / f'{ids[index]}.json')
                   for arm, method in tasks for index in indices
                   if method_family(method) == family
                   and not (output / 'lab' / arm / method / f'{ids[index]}.json').exists()]
        if not pending:
            return 0
        splits = {name: (data[f'{name}_X'], data[f'{name}_Y'], data[f'{name}_valid'])
                  for name in ('train', 'test')}
    X, Y, valid = splits['train']
    model, costs, setup_error = timed_prepare(family, X)
    for arm, method, index, path in pending:
        detector = int(ids[index])
        seed = [SEED, detector, 12]
        max_iter = ITERATIONS[method] if arm == 'nominal' else MATCHED_ITERATIONS
        cpu_seconds = CPU_LIMITS[arm]
        record = dict(method=method, arm=arm, detector=detector, seed=seed,
                      work_group=f'{family}_{indices[0]:02}', **costs)
        status = dict(requested_iterations=max_iter, cpu_limit_seconds=cpu_seconds,
                      converged=False, iterations=0)
        x = None
        if setup_error or not valid[:, index].all():
            status.update(status='unsupported_design', reason=setup_error or 'Incomplete training mask')
        else:
            y = Y[:, index]
            variances = training_variances(X, y, FRACTION)
            if method in AMP_METHODS:
                shared = method != 'prvbem' and pilot['healthy']
                if shared:
                    variances = (pilot['noise_variance'], pilot['prior_variance'])
                record.update(initial_noise_variance=variances[0], initial_prior_variance=variances[1],
                              variance_policy=pilot['policy'] if shared else 'local_training_moments')
            start, cpu = time.perf_counter(), time.process_time()
            try:
                result = fit(method, model, y, seed, variances, simulated=False, max_iter=max_iter,
                             cpu_seconds=cpu_seconds, protocol='corrected')
                x, status = result.x, result.metrics
                record['history'] = slim_history(result.history)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                status.update(status='failed', reason=str(error), solve_cpu_seconds=time.process_time() - cpu,
                              solve_wall_seconds=time.perf_counter() - start)
        path.parent.mkdir(parents=True, exist_ok=True)
        record.update(finite=x is not None, worker_peak_rss_bytes=peak_working_set(), **status)
        if x is not None:
            for name, (design, observed, mask) in splits.items():
                record[name] = prediction_metrics(design, x, observed[:, index], mask[:, index])
            write_arrays(path.with_suffix('.npz'), A_row=x)
        write_json(path, record)
    return len(pending)


def baseline_rows(data):
    mean_counts = data['train_intensity'].mean(axis=0)
    splits = {name: (data[f'{name}_Y'], data[f'{name}_valid']) for name in ('train', 'test')}
    rows = []
    for index, detector in enumerate(data['detector_ids']):
        row = dict(method=BASELINE[1], arm=BASELINE[0], detector=int(detector), seed=None,
                   status='baseline', finite=True, converged=False, iterations=0)
        for name, (observed, valid) in splits.items():
            # A constant amplitude can use the same prediction metric as a fitted row.
            row[name] = prediction_metrics(np.ones((len(observed), 1)),
                                           np.sqrt(mean_counts[index:index + 1]),
                                           observed[:, index], valid[:, index])
        rows.append(row)
    return rows


def summarize(output, info, tasks, pilot):
    with np.load(output / 'lab_data.npz', allow_pickle=False) as data:
        ids, n_modes = data['detector_ids'], data['train_X'].shape[1]
        baselines = baseline_rows(data)
    estimates = dict(detector_ids=ids)
    grouped = defaultdict(list, {BASELINE: baselines})
    for arm, method in tasks:
        matrix = np.full((len(ids), n_modes), complex(np.nan, np.nan))
        for index, detector in enumerate(ids):
            path = output / 'lab' / arm / method / f'{detector}.json'
            if not path.exists():
                continue
            record = read_json(path)
            if record['finite']:
                with np.load(path.with_suffix('.npz'), allow_pickle=False) as row:
                    matrix[index] = row['A_row']
            grouped[arm, method].append(record)
        estimates[f'{arm}__{method}'] = matrix
    write_arrays(output / 'estimates.npz', **estimates)

    groups = []
    for arm, method in [*tasks, BASELINE]:
        group = summarize_group(grouped[arm, method], len(ids))
        group.pop('recovery_nmse_threshold')
        group['metric_population'] = 'finite predictions, pooled over valid observations where applicable'
        groups.append(dict(arm=arm, method=method, **group))
    completion = {key: sum(group[key] for group in groups if group['arm'] != BASELINE[0])
                  for key in ('attempted', 'recorded', 'finite', 'converged')}
    with (output / 'trials.jsonl.tmp').open('wb') as stream:
        with gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as archive:
            for key in [*tasks, BASELINE]:
                for record in grouped[key]:
                    archive.write((json.dumps(record, allow_nan=False) + '\n').encode('utf-8'))
    (output / 'trials.jsonl.tmp').replace(output / 'trials.jsonl.gz')
    write_json(output / 'summary.json', dict(metadata=info, pilot=pilot, lab=groups, completion=completion))
    print(json.dumps(completion, indent=2), flush=True)


def family_jobs(output, count, tasks, pilot):
    families = tuple(dict.fromkeys(method_family(method) for _, method in tasks))
    return [(run_family, (family, tasks, range(first, min(first + 4, count)), output, pilot))
            for first in range(0, count, 4) for family in families]


def run_worker(output, index):
    info = read_json(output / 'data_info.json')
    identity = read_json(output / 'run_config.json')
    pilot = read_json(output / 'pilot.json')
    function, arguments = family_jobs(output, len(info['detector_ids']), identity['tasks'], pilot)[index]
    function(*arguments)


def run_lab_jobs(jobs, workers, output):
    if workers == 1:
        run_jobs(jobs, workers, 'lab')
        return
    # Separate solver subprocesses keep I12's per-process CPU budget meaningful.
    # Scheduling them here requires no multiprocessing IPC.
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(output)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(subprocess.run, [*command, '--worker-job', str(index)], check=True)
                   for index in range(len(jobs))]
        for finished, future in enumerate(as_completed(pending), 1):
            future.result()
            if finished % 8 == 0 or finished == len(jobs):
                written = sum(1 for _ in (output / 'lab').glob('*/*/*.json'))
                print(f'lab: {finished}/{len(jobs)} jobs, {written} checkpointed fits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--detectors', default='32', help='Train-clean detector sample size, or all')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--arms', nargs='+', choices=CPU_LIMITS, default=tuple(CPU_LIMITS))
    parser.add_argument('--worker-job', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job is not None:
        run_worker(args.output, args.worker_job)
        return
    try:
        count = 'all' if args.detectors == 'all' else int(args.detectors)
        if args.workers < 1 or (count != 'all' and count < 1):
            raise ValueError
    except ValueError:
        parser.error('Workers and detector count must be positive. Detector count also accepts all.')
    if any(os.environ.get(key) != '1' for key in BLAS_ENV):
        parser.error('Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1.')
    tasks = [(arm, method) for arm in CPU_LIMITS for method in METHODS
             if arm in args.arms and method in args.methods and (arm == 'nominal' or method in MATCHED)]
    if not tasks:
        parser.error('The matched arm includes gs50 and wf50 as its GS and WF representatives.')

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    info = prepare_capture(args.capture, count, output)
    source = Path(__file__).resolve()
    code = [source, source.with_name('run_i12.py')] + sorted(
        (source.parents[1] / 'src' / 'tmbench').rglob('*.py')
    )
    identity = dict(
        code_sha256=file_hash(code), seed=SEED, tasks=[list(task) for task in tasks],
        solver_protocol='corrected', nominal_iterations=ITERATIONS, matched_iterations=MATCHED_ITERATIONS,
        cpu_limits_seconds=CPU_LIMITS, assumed_training_noise_fraction=FRACTION,
        numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
        budget_note='Nominal iteration caps use corrected I12 settings with the original measured 35 s CPU cap. '
                    'Matched fits use the original 8 s CPU cap and 2,000 iteration ceiling. '
                    'Limits apply to the per-detector solve; preparation is timed separately.',
        timing_note='Per-fit CPU and wall times were collected with single-threaded BLAS. Wall time is affected '
                    'by concurrent fits. Shared family preparation is recorded for each row in its work group.',
        unavailable_metrics={'validation': 'No validation split or test-driven tuning',
                             'coefficient_nmse': 'No independent complex transmission matrix',
                             'image_recovery': 'No known image target in the capture'},
    )
    identity_path = output / 'run_config.json'
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError('Code, solver settings or methods changed. Choose a new output path.')
    if not identity_path.exists():
        write_json(identity_path, identity)
    pilot = make_pilot(output)
    count = len(info['detector_ids'])
    jobs = family_jobs(output, count, tasks, pilot)
    print(f'Lab capture: {info["train_probes"]} train, {info["test_probes"]} held out, '
          f'{count} detectors, {count*len(tasks)} solver fits, {args.workers} workers.', flush=True)
    run_lab_jobs(jobs, args.workers, output)
    summarize(output, dict(**info, **identity, workers=args.workers), tasks, pilot)


if __name__ == '__main__':
    main()
