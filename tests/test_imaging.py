"""The imaging stage must recover an unknown input from a known TM."""

import numpy as np
import pytest

from tmbench.imaging import reconstruct_image


def test_second_phase_retrieval_recovers_binary_pattern():
    rng = np.random.default_rng(916)
    A = (rng.normal(size=(100, 4)) + 1j*rng.normal(size=(100, 4))) / np.sqrt(2)
    target = np.array([1., -1., 1., -1.])
    # Each calibrated TM row has an arbitrary phase, which must not alter
    # speckle-based image retrieval.
    row_phases = np.exp(1j*rng.uniform(-np.pi, np.pi, len(A)))
    calibrated = row_phases[:, None] * A
    estimate, report = reconstruct_image(calibrated, np.abs(A @ target)**2, target,
                                         seed=10, iterations=500)
    assert estimate.shape == target.shape
    assert report['phase_nmse'] < 1e-5
    assert report['binary_pattern_accuracy'] == 1


def test_second_stage_rejects_undersampled_detector_subset():
    with pytest.raises(ValueError, match='At least four'):
        reconstruct_image(np.ones((3, 2)), np.ones(3), np.ones(2))
