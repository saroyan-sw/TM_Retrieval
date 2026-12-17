from pathlib import Path

import numpy as np

from tmbench.acquisition.patterns import MacropixelLayout
from tmbench.acquisition.spatial import draw_material, expose, mode_projection


def test_partial_cell_coverage_preserves_the_forward_model():
    layout = MacropixelLayout(8, 8, 2, gap_pixels=0, active_shape=(2, 2),
                              mode_origins=((0, 0), (3, 4)))
    projection = mode_projection(layout, 2)
    np.testing.assert_array_equal(projection.toarray(), [[.25, 0, 0, 0], [0, .125, 0, .125]])
    material = draw_material(projection, camera_pixels=6, input_grid=2, blur_cells=0,
                             mean_counts=20, background_fraction=.05, seed=5)
    probe = np.array([[1, 1j]], dtype=np.complex64)
    effective = material.effective_tm(projection)
    np.testing.assert_allclose(probe @ effective, (probe @ projection) @ material.transmission)
    np.testing.assert_allclose((np.abs(effective)**2).sum(axis=0).mean(), 20)


def test_mask_coverage_counts_only_illuminated_slm_pixels():
    layout = MacropixelLayout(24, 24, 1, gap_pixels=0, active_shape=(20, 20), footprint="disk", active_area=160)
    projection = mode_projection(layout, 3)
    np.testing.assert_array_equal(projection.sum(axis=1).A1 * 8**2, [160])


def test_camera_records_squared_magnitude_and_digitizes_counts():
    probes = np.array([[1, 1], [1, -1]], dtype=complex)
    tm = np.array([[2, 1j], [1, 2j]])
    expected, counts = expose(probes, tm, np.array([0, 1j]), np.random.default_rng(3),
                              read_noise=0, adc_bits=8, shot_noise=False)
    np.testing.assert_array_equal(expected, [[9, 16], [1, 0]])
    np.testing.assert_array_equal(counts, expected)
    assert counts.dtype == np.uint8


def test_data_only_simulation_saves_camera_frames_without_fitting(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from simulate_slm_experiment import main, read_json

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("Capture-only mode must not fit a transmission matrix")

    monkeypatch.setattr("simulate_slm_experiment.score_budget", unexpected_fit)
    layout = MacropixelLayout(8, 8, 2, gap_pixels=0, active_shape=(2, 2),
                              mode_origins=((0, 0), (3, 4)))
    output = tmp_path / "camera_data"
    monkeypatch.setattr("simulate_slm_experiment.layouts_for", lambda hardware: {"lab_grid": layout})
    monkeypatch.setattr("sys.argv", ["simulate_slm_experiment.py", "--data-only", "--suite", "all",
                                    "--camera-side", "4", "--input-grid", "2", "--models", "iid",
                                    "--adc-bits", "8", "--repeats", "1", "--output", str(output)])
    main()
    report = read_json(output / "summary.json")
    trial = report["trials"][0]
    assert report["detectors_used_for_fit"] == []
    assert trial["curve"] == []
    with np.load(output / trial["camera_archive"]) as capture:
        assert capture["train_camera"].shape == (3000, 4, 4)
        assert capture["test_camera"].shape == (500, 4, 4)
        assert capture["test_camera"].dtype == np.uint8
        train = capture["train_levels"].astype(int)
        holdout = capture["test_levels"].astype(int)
        assert set((train[:, 1] - train[:, 0]) % 255).isdisjoint((holdout[:, 1] - holdout[:, 0]) % 255)
