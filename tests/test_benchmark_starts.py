import numpy as np

from tmbench.benchmark import fit, method_family, prepare


def test_measured_phase_initializations_share_solver_settings():
    rng = np.random.default_rng(27)
    design = np.exp(1j*rng.uniform(0, 2*np.pi, size=(40, 4)))
    amplitude = np.abs(design @ (rng.normal(size=4) + 1j*rng.normal(size=4)))
    variants = (
        ('phaselift', 'phaselift_zero', 'lift_initialization', 'random_rank_one', 'zero'),
        ('phasemax', 'phasemax_random', 'anchor_policy', 'training_spectral', 'random'),
    )
    for standard, alternate, key, expected_first, expected_second in variants:
        assert method_family(alternate) == standard
        model = prepare(standard, design)
        configured = model[0] if standard == 'phasemax' else model
        first = fit(standard, model, amplitude, [56], (1., 1.), simulated=False,
                    max_iter=10, protocol='corrected')
        settings = configured.config
        second = fit(alternate, model, amplitude, [56], (1., 1.), simulated=False,
                     max_iter=10, protocol='corrected')
        assert configured.config == settings
        assert first.metrics[key] == expected_first
        assert second.metrics[key] == expected_second
        assert np.isfinite(first.x).all()
        assert np.isfinite(second.x).all()
