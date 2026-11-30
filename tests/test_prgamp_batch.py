"""Matrix-based detector fitting must reproduce independent row fitting."""

import numpy as np
import pytest

from tmbench.solvers.bayes import Design, prgamp, prgamp_batch


@pytest.mark.parametrize('complex_probes', [False, True])
def test_batch_matches_independent_prgamp(complex_probes):
    rng = np.random.default_rng(171)
    X = rng.choice([-1., 1.], size=(30, 4))
    if complex_probes:
        X = X + 1j*rng.normal(size=X.shape)
    truth = rng.normal(size=(4, 3)) + 1j*rng.normal(size=(4, 3))
    y = np.abs(X @ truth)
    noise = np.array([.03, .05, .07])
    prior = np.array([.2, .3, .4])
    seeds = [[42, j] for j in range(3)]
    config = dict(max_iter=6, min_iter=6, damping=.2)
    design = Design(X)
    batch = prgamp_batch(design, y, noise, prior, config, seeds)
    independent = np.stack([
        prgamp(design, y[:, j], noise[j], prior[j], config, seeds[j]).x
        for j in range(3)
    ])
    np.testing.assert_allclose(batch, independent, rtol=1e-10, atol=1e-11)


def test_batch_rejects_unusable_detector():
    design = Design(np.eye(2))
    with pytest.raises(ValueError, match='Every detector'):
        prgamp_batch(design, np.array([[1., 0.], [1., 0.]]), .1, .1,
                     dict(max_iter=2), [1, 2])
