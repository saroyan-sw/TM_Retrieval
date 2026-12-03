"""Independent GS -> prVAMP calibration using the Rice release workflow.

The selected detector population defines the training-pattern rejection score.
Use all 65,536 detectors to reproduce the release's full-population filter;
the default frozen 32-detector sample is a calibration validation experiment.
No released matrix or test pattern is used for initialization or selection.
"""
import argparse
import json
from pathlib import Path
import time
import h5py
import numpy as np

from tmbench.fit import write_json
from tmbench.solvers.prvamp import SVDLinear
from tmbench.solvers.prvamp.release import ReleasePrVAMP, ReleaseVAMPConfig
if __package__:
    from .run_iccp_phase_full import sha256
else:
    from run_iccp_phase_full import sha256


def gs_rows(linear, amplitudes, iterations, seed, initializer='random_phase'):
    rng = np.random.default_rng(seed)
    if initializer not in ('random_phase', 'literal_release'):
        raise ValueError('Unknown GS initialization policy')
    # GS.m omits 1i in its initializer. With real calibration probes this
    # traps every iterate in R^N, although TM rows are complex. Preserve the
    # literal option for audits; use genuine random phases for calibration.
    phase = (1j if initializer == 'random_phase' else 1.)*2*np.pi*rng.random(amplitudes.shape)
    estimate = linear.pseudoinverse(amplitudes*np.exp(phase))
    for iteration in range(iterations):
        field = linear.forward(estimate)
        phase = np.divide(field, abs(field), out=np.ones_like(field), where=abs(field) > 0)
        estimate = linear.pseudoinverse(amplitudes*phase)
        if (iteration+1) % 50 == 0:
            print(f'GS: {iteration+1}/{iterations}', flush=True)
    return estimate


def retained_patterns(X, amplitudes, estimates):
    """Release's strict threshold at sorted(end-N); ties remain retained."""
    error = np.mean((amplitudes-abs(X@estimates))**2, axis=1)
    if len(X) <= X.shape[1]:
        raise ValueError('Outlier rejection requires more patterns than modes')
    cutoff = np.sort(error)[-X.shape[1]-1]
    return error <= cutoff, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--detectors', type=int, nargs='+')
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--gs-iterations', type=int, default=200)
    parser.add_argument('--gs-initializer', choices=('random_phase', 'literal_release'), default='random_phase')
    parser.add_argument('--gs-cache', type=Path, help='Reuse verified GS initialization from a previous run')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    ids = np.asarray(args.detectors if args.detectors is not None else json.loads(
        Path('configs/public/rice_phase_slm_40x40.json').read_text())['detector_ids'])
    if (ids.ndim != 1 or not len(ids) or np.any(np.diff(ids) <= 0)
            or ids[0] < 0 or ids[-1] >= 65536):
        parser.error('Detectors must be sorted, unique IDs in [0,65536)')
    if args.iterations < 1 or args.gs_iterations < 1 or args.batch_size < 1:
        parser.error('Iteration counts must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a fresh output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), *Path('src/tmbench/solvers/prvamp').glob('*.py')]
    protocol = dict(data_path=str(args.data.resolve()), detectors=ids.tolist(),
        iterations=args.iterations, gs_iterations=args.gs_iterations, gs_initializer=args.gs_initializer,
        output_channel='amos_bounds',
        batch_size=args.batch_size,
        filter_population='selected independently fitted GS rows', independent_calibration=True,
        seed=20261203, source_sha256={str(p): sha256(p) for p in source_paths},
        training_sha256={name: sha256(args.data/name) for name in ('XH_train.mat','YH_squared_train.mat')})
    write_json(args.output/'protocol.json', protocol)
    with h5py.File(args.data/'XH_train.mat') as f:
        X = f['XH_train'][...].T.astype(float)/255
    with h5py.File(args.data/'YH_squared_train.mat') as f:
        Y = np.sqrt(f['YH_squared_train'][ids, :].T.astype(float))
    if X.shape[0] != Y.shape[0] or not np.isin(X, (-1,0,1)).all():
        raise ValueError('Unexpected calibration pairing or probe encoding')
    print(f'Independent calibration: {X.shape}, {len(ids)} detectors', flush=True)
    start = time.perf_counter()
    if args.gs_cache:
        previous = json.loads((args.gs_cache/'protocol.json').read_text())
        for key in ('training_sha256','detectors','seed','gs_iterations','gs_initializer'):
            if previous.get(key) != protocol[key]:
                raise ValueError(f'GS cache mismatch: {key}')
        with np.load(args.gs_cache/'gs.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['detector_ids'],ids)
            initial = saved['A'].T
        if initial.shape != (X.shape[1],len(ids)) or not np.isfinite(initial).all():
            raise ValueError('Invalid GS cache estimates')
        protocol['gs_cache'] = dict(path=str(args.gs_cache.resolve()),sha256=sha256(args.gs_cache/'gs.npz'))
        write_json(args.output/'protocol.json',protocol)
    else:
        linear = SVDLinear(X)
        initial = gs_rows(linear, Y, args.gs_iterations, [20261203, 0], args.gs_initializer)
        del linear
    keep, errors = retained_patterns(X, Y, initial)
    np.savez(args.output/'gs.npz', A=initial.T, detector_ids=ids,
             retained_pattern_indices=np.flatnonzero(keep), pattern_squared_errors=errors)
    gs_seconds = time.perf_counter()-start
    print(f'GS completed in {gs_seconds:.1f}s; retaining {keep.sum()}/{len(keep)} patterns', flush=True)
    model = ReleasePrVAMP(SVDLinear(X[keep]), ReleaseVAMPConfig(max_iter=args.iterations))
    # Held-out files enter only after all design/filter decisions are fixed.
    with h5py.File(args.data/'XH_test.mat') as f:
        test_X = f['XH_test'][...].T.astype(float)/255
    with h5py.File(args.data/'YH_squared_test.mat') as f:
        test_Y = np.sqrt(f['YH_squared_test'][ids, :].T.astype(float))
    estimates, records = [], []
    batches = {}
    for column, detector in enumerate(ids):
        start = time.perf_counter()
        y, x0 = Y[keep, column], initial[:, column]
        gs_residual = float(np.linalg.norm(abs(model.linear.forward(x0))-y)/np.linalg.norm(y))
        noise = max(float(np.mean((abs(model.linear.forward(x0))-y)**2)), 1e-12*np.mean(y**2))
        errors = []
        candidate, status, nit = x0, 'prvamp_failed_gs_fallback', 0
        for multiplier in (1,2,4):
            try:
                if args.batch_size == 1:
                    fit = model.fit(y, x0=x0, noise_variance=noise*multiplier)
                    candidate=fit.x
                else:
                    first=(column//args.batch_size)*args.batch_size
                    last=min(first+args.batch_size,len(ids))
                    key=(first,multiplier)
                    if key not in batches:
                        block_y=Y[keep,first:last]
                        block_x=initial[:,first:last]
                        block_noise=np.maximum(np.mean((abs(model.linear.forward(block_x))-block_y)**2,axis=0),
                                               1e-12*np.mean(block_y**2,axis=0))
                        print(f'prVAMP batch {first}:{last}, noise multiplier {multiplier}',flush=True)
                        batches[key]=model.fit_many(block_y,x0=block_x,noise_variance=block_noise*multiplier)
                    fit=batches[key]
                    candidate=fit.x[:,column-first]
                status, nit = fit.status, len(fit.history)
                break
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                errors.append(str(error))
        candidate_residual = float(np.linalg.norm(abs(model.linear.forward(candidate))-y)/np.linalg.norm(y))
        improved = bool(np.isfinite(candidate_residual) and candidate_residual < gs_residual)
        estimate = candidate if improved else x0
        test_error = float(np.sum((abs(test_X@estimate)-test_Y[:, column])**2))
        record = dict(detector_id=int(detector), status=status, iterations=nit,
            selected='prvamp' if improved else 'gs', gs_training_residual=gs_residual,
            prvamp_training_residual=candidate_residual if np.isfinite(candidate_residual) else None,
            training_residual=min(candidate_residual,gs_residual) if improved else gs_residual,
            all_calibration_residual=float(np.linalg.norm(abs(X@estimate)-Y[:,column])/np.linalg.norm(Y[:,column])),
            test_squared_error=test_error, test_energy=float(np.sum(test_Y[:,column]**2)),
            test_relative_amplitude_residual=float(np.sqrt(test_error/np.sum(test_Y[:,column]**2))),
            noise_retry_errors=errors, solve_seconds=time.perf_counter()-start)
        estimates.append(estimate)
        records.append(record)
        np.savez(args.output/f'row_{detector}.npz', A_row=estimate, detector_id=detector)
        write_json(args.output/'summary.json', dict(protocol=protocol, gs_seconds=gs_seconds,
            planned=len(ids), completed=len(records), retained_patterns=int(keep.sum()), rows=records,
            test_relative_amplitude_residual=float(np.sqrt(sum(r['test_squared_error'] for r in records)
                                                           /sum(r['test_energy'] for r in records)))))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
