"""Score the released 64x64 amplitude-SLM transmission matrices on test frames.

This evaluates matrices supplied with the Rice dataset. It does not refit a TM.
MATLAB v7.3 arrays are stored transposed by HDF5, so A is read as
(input modes, detector pixels) and XH_test as (input modes, test patterns).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


FILES = ('XH_train.mat', 'YH_squared_train.mat', 'XH_test.mat',
         'YH_squared_test.mat', 'A_GS.mat', 'A_prVAMP.mat')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True,
                        help='Directory containing AmpSLM_64x64 MAT files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--block', type=int, default=256)
    args = parser.parse_args()
    if args.block < 1:
        parser.error('--block must be positive')
    missing = [name for name in FILES if not (args.dataset/name).is_file()]
    if missing:
        parser.error(f'Missing source files: {missing}')

    with h5py.File(args.dataset/'XH_train.mat') as f:
        train_shape = list(f['XH_train'].shape)
    with h5py.File(args.dataset/'YH_squared_train.mat') as f:
        train_camera_shape = list(f['YH_squared_train'].shape)
    with h5py.File(args.dataset/'XH_test.mat') as f:
        x = f['XH_test'][:].astype(np.float32)/255
    with h5py.File(args.dataset/'YH_squared_test.mat') as f:
        y = f['YH_squared_test'][:]
    if (train_shape != [4096, 49152] or train_camera_shape != [65536, 49152] or
            x.shape != (4096, 6) or y.shape != (65536, 6)):
        raise ValueError('Unexpected 64x64 amplitude release dimensions')
    observed = np.sqrt(y.astype(np.float64))
    valid = y < 255
    result = {
        'source': 'Rice TransmissionMatrices 2017-11-21 AmpSLM_64x64',
        'task': 'held-out prediction using released TMs; no refitting',
        'training_patterns': train_shape[1],
        'test_patterns': x.shape[1],
        'input_modes': x.shape[0],
        'detector_pixels': y.shape[0],
        'saturated_test_observations_per_pattern': np.count_nonzero(~valid, axis=0).tolist(),
        'matrices': {},
    }
    for name in ('A_GS', 'A_prVAMP'):
        squared_error = np.zeros(x.shape[1])
        squared_observed = np.zeros(x.shape[1])
        with h5py.File(args.dataset/(name+'.mat')) as f:
            residual = f['residual_vector'][:].ravel()
            if residual.shape != (65536,):
                raise ValueError(f'Unexpected {name} residual vector')
            a = f['A']
            if a.shape != (4096, 65536):
                raise ValueError(f'Unexpected {name} TM dimensions')
            for start in range(0, 65536, args.block):
                stop = min(start+args.block, 65536)
                part = a[:, start:stop]
                field = (part['real'].astype(np.float64) +
                         1j*part['imag'].astype(np.float64)).T @ x
                difference = np.abs(field)-observed[start:stop]
                mask = valid[start:stop]
                squared_error += np.sum(np.where(mask, difference, 0)**2, axis=0)
                squared_observed += np.sum(np.where(mask, observed[start:stop], 0)**2, axis=0)
            result['matrices'][name] = {
                'released_training_residual_median': float(np.median(residual)),
                'released_training_residual_below_0_4': int(np.count_nonzero(residual < 0.4)),
                'released_reconstruction_seconds': float(f['recon_time'][0, 0]),
                'test_relative_amplitude_residual':
                    np.sqrt(squared_error/squared_observed).tolist(),
                'pooled_test_relative_amplitude_residual':
                    float(np.sqrt(np.sum(squared_error)/np.sum(squared_observed))),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
