"""Benchmark the I12 solver configurations on a captured lab train/test split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile
import zlib

import numpy as np
import scipy

from run_i12 import (BLAS_ENV, MATCHED, METHODS, peak_working_set, read_json,
                     summarize_group, timed_prepare, write_arrays)
from tmbench.acquisition import ReadoutSpec, load_capture
from tmbench.acquisition.patterns import LEVELS_PER_2PI, levels_to_field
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
VARIANTS = ('phaselift_zero', 'phasemax_random')
ITERATIONS = dict(PAPER_ITERATIONS, phaselift=1000, phasemax=1000,
                  phaselift_zero=1000, phasemax_random=1000)
CPU_LIMITS = {'nominal': 35., 'matched': 8.}
PIXELS_PER_BLOCK = 2
CHECKPOINT_DB = 'checkpoints.sqlite'


@contextmanager
def fit_database(output, initialize=False):
    database = sqlite3.connect(output / CHECKPOINT_DB, timeout=60)
    try:
        if initialize:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("CREATE TABLE IF NOT EXISTS fits ("
                             "arm TEXT, method TEXT, detector INTEGER, record BLOB, estimate BLOB, "
                             "PRIMARY KEY (arm, method, detector)) WITHOUT ROWID")
            database.commit()
        database.execute("PRAGMA synchronous=NORMAL")
        yield database
    finally:
        database.close()


def checkpoint_count(output, use_sqlite):
    if use_sqlite:
        with fit_database(output) as database:
            return database.execute("SELECT COUNT(*) FROM fits").fetchone()[0]
    return sum(1 for _ in (output / 'lab').glob('*/*/*.json'))


def pause_requested(pause_file):
    return pause_file is not None and pause_file.exists()


def file_hash(paths):
    digest = hashlib.sha256()
    for path in paths:
        with path.open('rb') as file:
            for chunk in iter(lambda: file.read(1024**2), b''):
                digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def capture_directory(path, optional_files=()):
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
        names.extend(name for name in optional_files if (root / name).as_posix() in archive.namelist())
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


def load_benchmark_capture(capture, adc_bits):
    if capture.suffix.lower() == '.npz':
        with np.load(capture, allow_pickle=False) as archive:
            splits = []
            for name in ('train', 'test'):
                levels = archive[f'{name}_levels']
                frames = archive[f'{name}_camera']
                if levels.ndim != 2 or frames.ndim != 3 or len(levels) != len(frames):
                    raise ValueError(f'Expected paired phase levels and camera frames in {name}')
                if levels.dtype != np.uint8 or frames.dtype not in (np.uint8, np.uint16):
                    raise ValueError(f'Expected uint8 phase levels and unsigned camera counts in {name}')
                splits.append(dict(levels=levels, frames=frames, fields=levels_to_field(levels)))
        train, test = splits
        bits = adc_bits or (8 if train['frames'].dtype == np.uint8 else None)
        if bits is None:
            raise ValueError('The ADC bit depth of a uint16 simulation archive requires --adc-bits')
        for split in splits:
            if bits > np.iinfo(split['frames'].dtype).bits or split['frames'].max(initial=0) >= 2**bits:
                raise ValueError('The recorded camera counts do not match the ADC bit depth')
        return train, test, 2**bits - 1, dict(
            capture_kind='simulation', started=None, finished=None,
            capture_protocol=dict(protocol_id=capture.stem),
        )

    if adc_bits is not None:
        raise ValueError('Measured captures use their recorded ADC bit depth')
    with capture_directory(capture) as directory:
        train, test = (load_capture(directory, stage, RAW_COUNTS) for stage in ('train', 'test'))
    metadata = train['metadata']
    for name, stage in [('train', train), ('test', test)]:
        if metadata['splits'][name]['n_completed'] != metadata['splits'][name]['n_requested']:
            raise ValueError(f'Incomplete {name} stage')
    adc_max = 2**int(metadata['devices']['camera']['settings']['ADCResolution']) - 1
    return train, test, adc_max, dict(
        capture_kind='lab', started=metadata['started'], finished=metadata.get('finished'),
        capture_protocol=metadata['protocol'],
    )


def prepare_capture(capture, detector_count, output, *, detector_ids=None, adc_bits=None):
    data = output / 'lab_data.npz'
    provenance = output / 'data_info.json'
    source_hash = file_hash(source_files(capture))
    if data.exists() and provenance.exists():
        info = read_json(provenance)
        if (info['source_sha256'] != source_hash or info['requested_detectors'] != detector_count
                or info.get('requested_detector_ids') != detector_ids or info.get('requested_adc_bits') != adc_bits
                or info['data_sha256'] != file_hash([data])):
            raise ValueError('Capture, detector count or lab data cache changed. Choose a new output path.')
        return info

    train, test, adc_max, origin = load_benchmark_capture(capture, adc_bits)
    for name, stage in [('train', train), ('test', test)]:
        if not len(stage['frames']) or len(stage['frames']) != len(stage['fields']):
            raise ValueError(f'Incomplete or unpaired {name} stage')
    if (train['frames'].shape[1:] != test['frames'].shape[1:]
            or train['fields'].shape[1] != test['fields'].shape[1]):
        raise ValueError('Train and test frames and probes must have matching dimensions')

    # Check probe disjointness up to global phase in the integer command domain.
    # uint8 command wrap is reported in the capture's field encoding.
    commands = [np.asarray(stage['levels'], dtype=np.int64) for stage in (train, test)]
    unique = [set(map(tuple, (levels - levels[:, :1]) % LEVELS_PER_2PI)) for levels in commands]
    repeats = any(len(items) != len(levels) for items, levels in zip(unique, commands))
    if unique[0] & unique[1] or (origin['capture_kind'] == 'lab' and repeats):
        raise ValueError('Repeated or overlapping train/test probes up to global phase')
    rank = int(np.linalg.matrix_rank(train['fields']))
    if rank != train['fields'].shape[1]:
        raise ValueError(f'Training probe matrix has rank {rank} and cannot calibrate every input mode')

    frame_shape = train['frames'].shape[1:]
    clean = np.flatnonzero(valid_counts(train['frames'], adc_max).all(axis=0).ravel())
    if detector_ids is not None:
        if (not detector_ids or len(set(detector_ids)) != len(detector_ids)
                or any(type(i) is not int or not 0 <= i < np.prod(frame_shape) for i in detector_ids)):
            raise ValueError('The fixed detector list must contain unique camera pixel IDs')
        ids = np.asarray(detector_ids)
        selection = 'Fixed camera pixel IDs with a per-pixel mask for clipped readings'
    elif detector_count == 'full':
        ids = np.arange(np.prod(frame_shape))
        selection = 'All camera pixels in row-major order with a per-pixel mask for clipped readings'
    else:
        if not len(clean):
            raise ValueError('No detectors have complete, unclipped training observations')
        count = len(clean) if detector_count == 'all' else min(detector_count, len(clean))
        ids = clean[np.linspace(0, len(clean) - 1, count, dtype=int)]
        selection = 'Evenly spaced indices in the row-major train-clean detector IDs'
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
        requested_detector_ids=detector_ids, requested_adc_bits=adc_bits,
        raw_detector_count=int(np.prod(frame_shape)), train_clean_detector_count=len(clean),
        selection=selection,
        detector_index='row * frame width + column', adc_max=adc_max, intensity_unit='raw counts',
        input_modes=rank, levels_per_2pi=LEVELS_PER_2PI, train_probes=len(train['fields']),
        test_probes=len(test['fields']), train_observations=int(arrays['train_valid'].sum()),
        test_observations=int(arrays['test_valid'].sum()), **origin,
    )
    write_json(provenance, info)
    return info


def make_pilot(output):
    path = output / 'pilot.json'
    if path.exists():
        return read_json(path)
    with np.load(output / 'lab_data.npz', allow_pickle=False) as data:
        X, Y, ids = data['train_X'], data['train_Y'], data['detector_ids']
        if read_json(output / 'data_info.json')['requested_detectors'] == 'full':
            clean = data['train_clean_ids']
            sampled = clean[np.linspace(0, len(clean) - 1, min(32, len(clean)), dtype=int)]
            indices = np.searchsorted(ids, sampled[:4])
        else:
            indices = range(min(4, len(ids)))
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    design = Design(X, gram=True)
    attempts = []
    for index in indices:
        detector = ids[index]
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


def worker_data(output):
    with np.load(output / 'lab_data.npz', allow_pickle=False) as data:
        ids = data['detector_ids']
        splits = {name: (data[f'{name}_X'], data[f'{name}_Y'], data[f'{name}_valid'])
                  for name in ('train', 'test')}
    return ids, splits


def run_family(family, tasks, indices, output, pilot, inputs, prepared, worker, compact,
               database=None, pause_file=None):
    ids, splits = inputs
    X, Y, valid = splits['train']
    pending = [(arm, method, index, output / 'lab' / arm / method / f'{ids[index]}.json')
               for index in indices for arm, method in tasks if method_family(method) == family]
    prepared_index = None
    masked_models = {}
    written = 0
    for arm, method, index, path in pending:
        if pause_requested(pause_file):
            break
        detector = int(ids[index])
        if database is not None:
            exists = database.execute("SELECT 1 FROM fits WHERE arm=? AND method=? AND detector=?",
                                      (arm, method, detector)).fetchone()
        else:
            exists = path.exists()
        if exists:
            continue
        seed = [SEED, detector, 12]
        max_iter = ITERATIONS[method] if arm == 'nominal' else MATCHED_ITERATIONS
        cpu_seconds = CPU_LIMITS[arm]
        mask = valid[:, index]
        if index != prepared_index:
            prepared_index = index
            y = Y[:, index]
            if mask.all():
                training_X = X
                if family not in prepared:
                    prepared[family] = timed_prepare(family, X)
                model, costs, setup_error = prepared[family]
                work_group = f'{family}_worker_{worker}'
            else:
                training_X, y = X[mask], y[mask]
                key = np.packbits(mask).tobytes()
                if key not in masked_models:
                    masked_models[key] = (*timed_prepare(family, training_X), detector)
                model, costs, setup_error, first = masked_models[key]
                work_group = f'{family}_mask_{first}'
        record = dict(method=method, arm=arm, detector=detector, seed=seed,
                      work_group=work_group, training_patterns=int(mask.sum()), **costs)
        status = dict(requested_iterations=max_iter, cpu_limit_seconds=cpu_seconds,
                      converged=False, iterations=0)
        x = None
        if setup_error:
            status.update(status='unsupported_design', reason=setup_error)
        else:
            variances = training_variances(training_X, y, FRACTION)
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
                if not compact:
                    record['history'] = slim_history(result.history)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                status.update(status='failed', reason=str(error), solve_cpu_seconds=time.process_time() - cpu,
                              solve_wall_seconds=time.perf_counter() - start)
        record.update(finite=x is not None, worker_peak_rss_bytes=peak_working_set(), **status)
        if x is not None:
            for name, (design, observed, mask) in splits.items():
                record[name] = prediction_metrics(design, x, observed[:, index], mask[:, index])
        if database is not None:
            encoded = zlib.compress(json.dumps(record, allow_nan=False, separators=(',', ':')).encode(), level=1)
            estimate = zlib.compress(np.asarray(x, dtype='<c16').tobytes(), level=1) if x is not None else None
            with database:
                database.execute("INSERT INTO fits VALUES (?, ?, ?, ?, ?)", (arm, method, detector, encoded, estimate))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if x is not None:
                write_arrays(path.with_suffix('.npz'), A_row=x)
            write_json(path, record)
        written += 1
    return written


def baseline_rows(data):
    intensity = data['train_intensity']
    train_valid = data['train_valid']
    mean_counts = np.sum(intensity, where=train_valid, axis=0) / train_valid.sum(axis=0)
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
    with fit_database(output) if info.get('sqlite_checkpoints') else nullcontext() as database:
        positions = {int(detector): index for index, detector in enumerate(ids)}
        for arm, method in tasks:
            matrix = np.full((len(ids), n_modes), complex(np.nan, np.nan))
            if database is not None:
                rows = database.execute("SELECT detector, record, estimate FROM fits "
                                        "WHERE arm=? AND method=? ORDER BY detector", (arm, method))
                for detector, encoded, estimate in rows:
                    grouped[arm, method].append(json.loads(zlib.decompress(encoded)))
                    if estimate is not None:
                        matrix[positions[detector]] = np.frombuffer(zlib.decompress(estimate), dtype='<c16')
            else:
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
        group['total_solve_cpu_seconds'] = sum(row.get('solve_cpu_seconds', 0.)
                                               for row in grouped[arm, method])
        unique_preparations = {row['work_group']: row['prepare_cpu_seconds']
                               for row in grouped[arm, method] if 'work_group' in row}
        group['total_preparation_cpu_seconds'] = sum(unique_preparations.values())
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


def run_worker(output, shard, workers, pause_file=None):
    config = read_json(output / 'run_config.json')
    pilot = read_json(output / 'pilot.json')
    inputs = worker_data(output)
    count = len(inputs[0])
    tasks = config['tasks']
    families = tuple(dict.fromkeys(method_family(method) for _, method in tasks))
    blocks = range(PIXELS_PER_BLOCK*shard, count, PIXELS_PER_BLOCK*workers)
    prepared = {}
    written = 0
    with fit_database(output) if config.get('sqlite_checkpoints') else nullcontext() as database:
        for completed, first in enumerate(blocks, 1):
            if pause_requested(pause_file):
                break
            indices = range(first, min(first + PIXELS_PER_BLOCK, count))
            for family in families:
                written += run_family(family, tasks, indices, output, pilot, inputs, prepared, shard,
                                      config['compact_checkpoints'], database, pause_file)
            if completed == len(blocks) or completed % 10 == 0:
                print(f'Worker {shard + 1}/{workers}: {completed}/{len(blocks)} blocks, '
                      f'{written} new fits.', flush=True)


def run_lab_jobs(workers, output, pause_file=None):
    if workers == 1:
        run_worker(output, 0, 1, pause_file)
        return
    # Each subprocess keeps its own CPU budget and reads the data only once.
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(output),
               '--workers', str(workers)]
    if pause_file is not None:
        command.extend(['--pause-file', str(pause_file)])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(subprocess.run, [*command, '--worker-shard', str(index)], check=True)
                   for index in range(workers)]
        for future in as_completed(pending):
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--detectors', default='32', help='Train-clean sample size, all train-clean pixels, or full camera')
    parser.add_argument('--detector-ids', type=Path, help='Reuse camera pixel IDs from a benchmark data_info.json')
    parser.add_argument('--adc-bits', type=int, choices=(8, 10, 12, 16),
                        help='ADC bit depth for simulated captures (defaults to 8 for uint8)')
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, *VARIANTS), default=METHODS)
    parser.add_argument('--arms', nargs='+', choices=CPU_LIMITS, default=tuple(CPU_LIMITS))
    parser.add_argument('--compact', action='store_true', help='Keep scores and status, omitting per-iteration histories')
    parser.add_argument('--sqlite-checkpoints', action='store_true', help='Store atomic per-fit results in SQLite')
    parser.add_argument('--pause-file', type=Path, help='Pause at the next fit boundary when this file exists')
    parser.add_argument('--worker-shard', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_shard is not None:
        run_worker(args.output, args.worker_shard, args.workers, args.pause_file)
        return
    try:
        count = args.detectors if args.detectors in ('all', 'full') else int(args.detectors)
        if args.workers < 1 or (isinstance(count, int) and count < 1):
            raise ValueError
    except ValueError:
        parser.error('Workers and detector count must be positive. Detector count also accepts all or full.')
    if any(os.environ.get(key) != '1' for key in BLAS_ENV):
        parser.error('Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1.')
    tasks = [(arm, method) for arm in CPU_LIMITS for method in (*METHODS, *VARIANTS)
             if arm in args.arms and method in args.methods and (arm == 'nominal' or method in (*MATCHED, *VARIANTS))]
    if not tasks:
        parser.error('The matched arm includes gs50 and wf50 as its GS and WF representatives.')

    start = time.perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    detector_ids = read_json(args.detector_ids)['detector_ids'] if args.detector_ids else None
    info = prepare_capture(args.capture, count, output, detector_ids=detector_ids, adc_bits=args.adc_bits)
    source = Path(__file__).resolve()
    code = [source, source.with_name('run_i12.py')] + sorted(
        (source.parents[1] / 'src' / 'tmbench').rglob('*.py')
    )
    workers = min(args.workers, (len(info['detector_ids']) + PIXELS_PER_BLOCK - 1)//PIXELS_PER_BLOCK)
    identity = dict(
        code_sha256=file_hash(code), seed=SEED, tasks=[list(task) for task in tasks],
        solver_protocol='corrected', nominal_iterations=ITERATIONS, matched_iterations=MATCHED_ITERATIONS,
        compact_checkpoints=args.compact, workers=workers,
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
    if args.sqlite_checkpoints:
        identity['sqlite_checkpoints'] = True
    identity_path = output / 'run_config.json'
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError('Code, solver settings or methods changed. Choose a new output path.')
    if not identity_path.exists():
        write_json(identity_path, identity)
    if args.sqlite_checkpoints:
        with fit_database(output, initialize=True):
            pass
    pilot = make_pilot(output)
    count = len(info['detector_ids'])
    expected = count*len(tasks)
    existing = checkpoint_count(output, args.sqlite_checkpoints)
    print(f'Lab capture: {info["train_probes"]} train, {info["test_probes"]} held out, '
          f'{count} detectors, {expected} solver fits, {workers} workers. '
          f'{existing} fits checkpointed before this invocation.', flush=True)
    prepared = time.perf_counter()
    run_lab_jobs(workers, output, args.pause_file)
    solved = time.perf_counter()
    recorded = checkpoint_count(output, args.sqlite_checkpoints)
    if recorded != expected:
        if pause_requested(args.pause_file) and recorded < expected:
            print(f'Paused {output} with {recorded}/{expected} completed fits.', flush=True)
            return
        raise RuntimeError(f'Expected {expected} checkpoints, found {recorded}')
    summarize(output, dict(**info, **identity), tasks, pilot)
    timing = dict(setup_wall_seconds=prepared-start, workers_wall_seconds=solved-prepared,
                  summary_wall_seconds=time.perf_counter()-solved, total_wall_seconds=time.perf_counter()-start,
                  existing_fits=existing, planned_fits=expected, workers=workers)
    timings_path = output / 'timing.json'
    timings = read_json(timings_path) if timings_path.exists() else []
    write_json(timings_path, [*timings, timing])


if __name__ == '__main__':
    main()
