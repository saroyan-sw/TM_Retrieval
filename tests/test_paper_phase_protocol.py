"""The paper replication must use every released calibration pair once."""

import numpy as np

from scripts import run_i12
from tmbench.data import CalibrationDataset, CalibrationSplit


def test_paper_phase_training_uses_full_pool_without_validation(monkeypatch, tmp_path):
    probes = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.int8)
    counts = np.array([[4], [7], [9], [11]], dtype=np.uint8)
    detector = np.array([8208])

    def split(indices):
        indices = np.asarray(indices)
        return CalibrationSplit(probes[indices], counts[indices],
                                np.ones((len(indices), 1), bool), indices, detector)

    dataset = CalibrationDataset(split([0, 2]), split([1, 3]), split([0]), {})
    monkeypatch.setattr(run_i12, 'load', lambda *args: dataset)
    config = dict(seed=14, assumed_training_noise_fraction=.01,
                  rice_training_policy='all_calibration',
                  rice_pilot_policy='learn_noise_posterior_prior')
    pilot = run_i12.make_rice_cache(config, tmp_path)

    with np.load(tmp_path/'rice_data.npz') as arrays:
        np.testing.assert_array_equal(arrays['train_indices'], [0, 1, 2, 3])
        np.testing.assert_array_equal(arrays['train_X'], probes)
        assert arrays['validation_X'].shape == (0, 2)
        np.testing.assert_array_equal(arrays['test_indices'], [0])
    assert pilot['training_policy'] == 'all_calibration'
    assert pilot['pilot_policy'] == 'learn_noise_posterior_prior'
    assert pilot['vbem_prior_variance'] > 0
    assert pilot['prior_variance'] > 0
