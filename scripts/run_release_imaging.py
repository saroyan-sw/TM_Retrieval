"""Reconstruct every test frame with the released GS -> prVAMP workflow.

Supports released phase/amplitude TMs as controls and independently fitted
phase tiles. All rows are selected using calibration residuals only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import h5py
import numpy as np

from tmbench.fit import write_json
from tmbench.imaging import ImageReconstructor, image_metrics
from reconstruct_iccp_phase import load_matrix
from run_iccp_phase_full import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--matrix', type=Path, help='Released A_prVAMP.mat or A_GS.mat')
    parser.add_argument('--tiles', type=Path, help='Independent phase calibration tiles')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--method', choices=('gs_prvamp', 'gs', 'real_gs', 'wf', 'wf_original'), default='gs_prvamp')
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--gs-iterations', type=int, default=200)
    parser.add_argument('--synthetic-control', action='store_true', help='Use generated, independent signed patterns')
    args = parser.parse_args()
    if bool(args.matrix) == bool(args.tiles):
        parser.error('Supply exactly one of --matrix and --tiles')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'protocol.json').exists():
        parser.error('Use a fresh output directory; results are never overwritten')
    print('Loading matrix and calibration-only row mask', flush=True)
    if args.tiles:
        A, ids = load_matrix(args.tiles, .4)
        matrix_origin = dict(kind='independent_phase_tiles', path=str(args.tiles.resolve()),
                             metadata_sha256=hashlib.sha256(b''.join(
                                 p.read_bytes() for p in sorted(args.tiles.glob('*.json')))).hexdigest())
    else:
        with h5py.File(args.matrix) as f:
            residuals = f['residual_vector'][...].ravel()
            ids = np.flatnonzero(np.isfinite(residuals) & (residuals < .4))
            packed = f['A'][:, ids].T
            A = packed['real'].astype(float) + 1j*packed['imag'].astype(float)
        matrix_origin = dict(kind='author_released_control', path=str(args.matrix.resolve()),
                             sha256=sha256(args.matrix))
    if args.synthetic_control:
        targets = np.random.default_rng(217).choice([-1., 1.], size=(2, A.shape[1]))
        intensities = abs(A @ targets.T).T**2
        data_hashes = {}
    else:
        with h5py.File(args.data/'XH_test.mat') as f:
            targets = f['XH_test'][...].T.astype(float)/255
        with h5py.File(args.data/'YH_squared_test.mat') as f:
            intensities = f['YH_squared_test'][ids, :].T.astype(float)
        data_hashes = {name: sha256(args.data/name) for name in ('XH_test.mat', 'YH_squared_test.mat')}
    sources = [Path('src/tmbench/imaging.py'), *Path('src/tmbench/solvers/prvamp').glob('*.py'), Path(__file__)]
    protocol = dict(matrix=matrix_origin, method=args.method, iterations=args.iterations,
                    gs_iterations=args.gs_iterations, rows=len(ids), modes=A.shape[1],
                    source_sha256={str(p): sha256(p) for p in sources}, data_sha256=data_hashes,
                    synthetic_control=args.synthetic_control, row_cutoff=.4,
                    reference='Rice November 2017 demo; GAMPmatlab equations r633; NumPy implementation')
    write_json(args.output/'protocol.json', protocol)
    np.save(args.output/'detector_ids.npy', ids)
    print(f'Preparing {A.shape} operator', flush=True)
    start = time.perf_counter()
    model = ImageReconstructor(A, args.method)
    preparation = time.perf_counter()-start
    print(f'Preparation finished in {preparation:.1f}s', flush=True)
    records = []
    for index, (truth, intensity) in enumerate(zip(targets, intensities)):
        start = time.perf_counter()
        x, info = model.reconstruct(intensity, seed=[20261201, index],
                                    iterations=args.iterations, gs_iterations=args.gs_iterations)
        score = image_metrics(A, intensity, x, truth)
        # Raw complex phase-aligned NMSE is primary; real-only display metrics
        # are separate, as the released demo plots real(x_hat).
        real_score = image_metrics(A, intensity, x.real, truth)
        record = dict(test_pattern_id=index, **info, **score, real_display_metrics=real_score,
                      solve_wall_seconds=time.perf_counter()-start)
        np.savez(args.output/f'test_{index}.npz', estimate=x, target=truth)
        records.append(record)
        write_json(args.output/'summary.json', dict(protocol=protocol, preparation_seconds=preparation,
                   completed=len(records), planned=len(targets), results=records))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
