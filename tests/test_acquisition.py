"""Check the lab acquisition port against the legacy tm_engineering code, without hardware."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tmbench.acquisition import (
    PRESETS, MacropixelLayout, ReadoutSpec, detector_signal, levels_to_field,
    load_capture, random_levels, run_capture,
)
from tmbench.acquisition.camera import frame_from_bytes, validate_camera_settings
from tmbench.acquisition.capture import layout_for, open_devices, resume_capture
from tmbench.acquisition.readout import polarization_channel

REPO = Path(__file__).resolve().parents[1]
HARDWARE = json.loads((REPO / "configs/hardware/meadowlark870_alkeria.json").read_text(encoding="utf-8"))


def legacy_prepare_slm_data(inp, slm_height, slm_width, segment_factor, num_x, num_y, inter_pixel_distance):
    """Verbatim legacy model/utils.py prepare_slm_data (np.empty kept)."""
    pixel_y_size = math.floor((slm_height * segment_factor) / num_y)
    pixel_x_size = math.floor((slm_width * segment_factor) / num_x)
    inp = inp.astype(np.uint8)
    inp_slm = np.repeat(inp, pixel_x_size, axis=1)
    inp_slm = np.repeat(inp_slm, pixel_y_size, axis=2)
    inp = np.empty((inp.shape[0], slm_width, slm_height), dtype=np.uint8)
    a, b = int((slm_height - slm_height * segment_factor) // 2), int((slm_width - slm_width * segment_factor) // 2)
    slm_bias_grating = np.zeros([pixel_x_size * num_x, pixel_y_size * num_y], dtype=np.uint8)
    slm_bias_grating[:, ::2] = 128
    mask = np.ones((1, pixel_x_size * num_x, pixel_y_size * num_y), dtype=np.uint8)
    for i in range(num_x):
        mask[:, pixel_x_size * i:pixel_x_size * i + inter_pixel_distance] = 0
    for j in range(num_y):
        mask[:, :, pixel_y_size * j:pixel_y_size * j + inter_pixel_distance] = 0
    inp[:, b:b + pixel_x_size * num_x, a:a + pixel_y_size * num_y] = (inp_slm + slm_bias_grating) * mask
    return inp


def legacy_transform(in_kd):
    d, k = in_kd.shape[1], in_kd.shape[0]
    n_x = math.ceil(math.sqrt(d))
    n_y = math.ceil(d / n_x)
    out = np.zeros((k, n_x * n_y))
    out[:, :d] = in_kd
    return out.reshape(k, n_x, n_y), n_x, n_y


def legacy_notebook_readout(frames, n_output, avg_size):
    """tm_retrieval_edvard.ipynb get_setup_output, after the frame grab."""
    n = frames.shape[0]
    out_0 = frames[:, 1::2, 1::2].astype(float)
    k, h, w = out_0.shape
    e = out_0.reshape(k, h // avg_size, avg_size, w // avg_size, avg_size).mean(axis=(2, 4)).reshape(n, -1)
    return e[:, ::2][:, :n_output] / 256


def legacy_library_readout(frames, avg_size):
    """tm_engineering/utils/utils.py get_setup_output, after the frame grab."""
    f = frames.astype(np.float32)
    out = (f[:, ::2, ::2] + f[:, ::2, 1::2] + f[:, 1::2, ::2] + f[:, 1::2, 1::2]) / 4.0
    k, h, w = out.shape
    e = out.reshape(k, h // avg_size, avg_size, w // avg_size, avg_size).mean(axis=(2, 4)).reshape(k, -1)
    return np.sqrt(np.clip(e / 256.0, 0, None))


class PatternTests(unittest.TestCase):
    def test_matches_legacy_frames(self):
        for n_modes, gap in ((64, 5), (64, 8), (4, 5), (16, 14)):
            levels = random_levels(3, n_modes, 255, seed=n_modes)
            grid, rows, cols = legacy_transform(levels)
            expected = legacy_prepare_slm_data(grid, 1024, 1024, 1, rows, cols, gap)
            layout = MacropixelLayout(1024, 1024, n_modes, gap_pixels=gap)
            for k in range(3):
                np.testing.assert_array_equal(layout.render(levels[k]), expected[k])

    def test_outside_grid_is_zero(self):
        layout = MacropixelLayout(1024, 1024, 9, gap_pixels=5)  # 3x3 of 341 px, 1 px spare
        frame = layout.render(np.full(9, 200, dtype=np.uint8))
        self.assertTrue((frame[-1, :] == 0).all() and (frame[:, -1] == 0).all())

    def test_bias_grating_wraps_one_period(self):
        layout = MacropixelLayout(64, 64, 1, gap_pixels=0)
        frame = layout.render(np.array([200], dtype=np.uint8))
        self.assertEqual(frame[0, 0], (200 + 128) % 256)
        self.assertEqual(frame[0, 1], 200)

    def test_grating_frame_matches_layout_convention(self):
        from tmbench.acquisition.patterns import grating_frame
        frame = grating_frame((4, 6), 0)
        np.testing.assert_array_equal(frame[0], [128, 0, 128, 0, 128, 0])
        np.testing.assert_array_equal(grating_frame((2, 4), 200)[0], [72, 200, 72, 200])
        # A single full-SLM macropixel with no gap renders the same frame.
        layout = MacropixelLayout(64, 64, 1, gap_pixels=0)
        np.testing.assert_array_equal(layout.render(np.array([37], dtype=np.uint8)),
                                      grating_frame((64, 64), 37))

    def test_rejects_gap_larger_than_macropixel(self):
        with self.assertRaises(ValueError):
            MacropixelLayout(64, 64, 64, gap_pixels=8)

    def test_levels_are_reproducible_and_bounded(self):
        a = random_levels(50, 16, 255, seed=3)
        np.testing.assert_array_equal(a, random_levels(50, 16, 255, seed=3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertLess(a.max(), 255)
        np.testing.assert_allclose(np.abs(levels_to_field(a)), 1.0)

    def test_shaped_macropixels_preserve_phase_and_area_when_moved(self):
        levels = np.array([27, 51, 174, 230], dtype=np.uint8)
        for footprint in ("disk", "diamond", "hexagon"):
            grid = MacropixelLayout(256, 256, 4, active_shape=(90, 90),
                                    footprint=footprint, active_area=3600)
            zigzag = MacropixelLayout(256, 256, 4, active_shape=(90, 90),
                                      footprint=footprint, active_area=3600,
                                      placement="zigzag", offset_pixels=16)
            frame = zigzag.render(levels)
            mask = zigzag.footprint_mask
            self.assertEqual(np.count_nonzero(frame), 4 * 3600)
            np.testing.assert_array_equal(mask, mask[::-1, ::-1])
            for i, ((rows, cols), (grid_rows, grid_cols)) in enumerate(zip(zigzag.active_regions,
                                                                          grid.active_regions)):
                self.assertEqual(rows.start - grid_rows.start, 16 if i % 2 else -16)
                self.assertEqual(cols, grid_cols)
                region = frame[rows, cols]
                self.assertTrue((region[~mask] == 0).all())
                actual = region.copy()
                first_biased = cols.start % 2
                actual[:, first_biased::2] -= np.uint8(zigzag.bias_level)
                self.assertTrue((actual[mask] == levels[i]).all())

    def test_displaced_shapes_must_fit_within_cell(self):
        with self.assertRaisesRegex(ValueError, "fit in each cell"):
            MacropixelLayout(256, 256, 4, active_shape=(90, 90),
                             placement="jittered", offset_pixels=17)

    def test_explicit_positions_use_panel_carrier_and_reject_overlap(self):
        layout = MacropixelLayout(64, 64, 2, active_shape=(8, 8),
                                  mode_origins=((1, 3), (52, 55)))
        frame = layout.render(np.array([33, 44], dtype=np.uint8), np.array([True, False]))
        np.testing.assert_array_equal(frame[1, 3:11], [33, 161, 33, 161, 33, 161, 33, 161])
        self.assertEqual(np.count_nonzero(frame), 64)
        with self.assertRaisesRegex(ValueError, "overlap"):
            MacropixelLayout(64, 64, 2, active_shape=(8, 8), mode_origins=((1, 3), (2, 5)))


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.random.default_rng(0).integers(0, 256, size=(7, 96, 96), dtype=np.uint8)

    def test_notebook_preset_matches_legacy(self):
        np.testing.assert_allclose(detector_signal(self.frames, PRESETS["legacy_notebook"]),
                                   legacy_notebook_readout(self.frames, 4, 1))
        spec = ReadoutSpec(channel="0", block=2, stride=2, count=33)
        np.testing.assert_allclose(detector_signal(self.frames, spec),
                                   legacy_notebook_readout(self.frames, 33, 2))

    def test_library_preset_matches_legacy(self):
        np.testing.assert_allclose(detector_signal(self.frames, PRESETS["legacy_library"]),
                                   legacy_library_readout(self.frames, 2), rtol=1e-6)

    def test_channel_offsets(self):
        frame = np.arange(16).reshape(1, 4, 4)
        self.assertEqual(polarization_channel(frame, "90")[0, 0, 0], 0)
        self.assertEqual(polarization_channel(frame, "45")[0, 0, 0], 1)
        self.assertEqual(polarization_channel(frame, "135")[0, 0, 0], 4)
        self.assertEqual(polarization_channel(frame, "0")[0, 0, 0], 5)


class CameraDecodeTests(unittest.TestCase):
    def test_decode_8_and_16_bit(self):
        f8 = frame_from_bytes(bytes(range(6)), 2, 3, "raw8bit")
        np.testing.assert_array_equal(f8, [[0, 1, 2], [3, 4, 5]])
        f16 = frame_from_bytes(np.array([1, 1023], dtype="<u2").tobytes(), 1, 2, "raw16bit")
        np.testing.assert_array_equal(f16, [[1, 1023]])
        with self.assertRaises(ValueError):
            frame_from_bytes(bytes(5), 2, 3, "raw8bit")

    def test_settings_validation(self):
        validate_camera_settings(HARDWARE["camera"])
        bad = dict(HARDWARE["camera"], color_coding="mono8")  # legacy config.json value
        with self.assertRaises(ValueError):
            validate_camera_settings(bad)


class SlmOpenTests(unittest.TestCase):
    def test_missing_sdk_is_reported(self):
        from tmbench.acquisition.slm import MeadowlarkSLM
        hardware = json.loads(json.dumps(HARDWARE))
        hardware["paths"]["blink_c_wrapper_path"] = "does/not/exist/Blink_C_wrapper"
        with self.assertRaises(FileNotFoundError):
            MeadowlarkSLM(hardware)


PROTOCOL = {
    "pattern": {"n_modes": 16, "max_level": 255, "gap_pixels": 5},
    "capture": {"warmup_frames": 2},
    "splits": {"train": {"n_patterns": 40, "seed": 1}, "test": {"n_patterns": 10, "seed": 2}},
}


class CaptureTests(unittest.TestCase):
    def _hardware(self):
        hw = json.loads(json.dumps(HARDWARE))
        hw["slm"].update(height=256, width=256)
        hw["camera"].update(image_size_x=8, image_size_y=6)
        return hw

    def test_regional_batches_preserve_combined_input_basis(self):
        hardware = self._hardware()
        protocol = {"pattern": dict(n_modes=4, max_level=255, gap_pixels=5, active_shape=(8, 8),
                                   mode_origins=((0, 230), (16, 230), (230, 0), (230, 16))),
                    "splits": {"train": dict(n_patterns=9, seed=14, mode_batches=((0, 2), (2, 4), (0, 4)),
                                             batch_order=[1, 0, 2]),
                               "test": dict(n_patterns=5, seed=15)}}
        layout = layout_for(hardware, protocol)
        slm, camera = open_devices(hardware, layout, simulate=True)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_capture(hardware, protocol, Path(tmp), slm, camera, progress=False), 0)
            train = load_capture(Path(tmp), "train")
            test = load_capture(Path(tmp), "test")
            np.testing.assert_array_equal(train["probe_index"], [3, 4, 5, 0, 1, 2, 6, 7, 8])
            np.testing.assert_array_equal(train["fields"] != 0, train["active_modes"])
            np.testing.assert_array_equal(train["active_modes"][:3], [[False, False, True, True]] * 3)
            self.assertTrue((test["fields"] != 0).all())
            slm.write(layout.render(train["levels"][0], train["active_modes"][0]))
            np.testing.assert_array_equal(camera.macropixel_field() != 0, train["active_modes"][0])

    def test_two_mode_capture_keeps_relative_phase_sets_disjoint(self):
        hardware = self._hardware()
        protocol = {
            "pattern": dict(n_modes=2, max_level=255, gap_pixels=128, relative_phase_seed=9,
                            active_shape=(16, 16), mode_origins=((20, 30), (20, 174))),
            "splits": dict(train=dict(n_patterns=128, seed=42, relative_phase_start=0),
                           test=dict(n_patterns=64, seed=40, relative_phase_start=128)),
        }
        layout = layout_for(hardware, protocol)
        slm, camera = open_devices(hardware, layout, simulate=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertEqual(run_capture(hardware, protocol, path, slm, camera, progress=False), 0)
            train = load_capture(path, "train")["levels"].astype(int)
            test = load_capture(path, "test")["levels"].astype(int)
        levels = np.concatenate((train, test))
        self.assertEqual(len(np.unique((levels[:, 1] - levels[:, 0]) % 255)), 192)
        np.testing.assert_array_equal(train[:, 0], random_levels(128, 2, 255, 42)[:, 0])

    def test_simulated_capture_round_trip(self):
        hw = self._hardware()
        layout = layout_for(hw, PROTOCOL)
        slm, camera = open_devices(hw, layout, simulate=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, PROTOCOL, out, slm, camera, progress=False), 0)
            # 2 warm-up frames per split are displayed but not stored.
            self.assertEqual(slm.frames_written, 40 + 10 + 2 * 2)
            train = load_capture(out, "train", ReadoutSpec(channel="all"))
            self.assertEqual(train["status"], "complete")
            self.assertEqual(train["frames"].shape, (40, 6, 8))
            self.assertEqual(train["signal"].shape, (40, 48))
            np.testing.assert_array_equal(train["levels"], random_levels(40, 16, 255, 1))
            # Measured pixels follow the simulator's TM through the stored probe fields.
            active = 1 - 5 / layout.block_height  # gap shrinks each macropixel's field
            pred = np.abs(train["fields"] * active ** 2 @ camera.T + camera.bias) ** 2 * camera._scale
            measured = train["frames"].reshape(40, -1).astype(float)
            corr = np.corrcoef(pred.ravel(), measured.ravel())[0, 1]
            shifted = np.corrcoef(pred[1:].ravel(), measured[:-1].ravel())[0, 1]
            # Not exact: +128 is not exactly pi in the 255-level convention.
            self.assertGreater(corr, 0.9)
            self.assertLess(shifted, 0.5)  # a probe/frame off-by-one would show here
            with self.assertRaises(FileExistsError):
                run_capture(hw, PROTOCOL, out, slm, camera, progress=False)

    def test_interrupt_keeps_partial_split(self):
        hw = self._hardware()
        layout = layout_for(hw, PROTOCOL)
        slm, camera = open_devices(hw, layout, simulate=True)
        grab, calls = camera.grab, [0]

        def flaky():
            calls[0] += 1
            if calls[0] == 2 + 6:  # after warm-up and 5 stored frames
                raise KeyboardInterrupt
            return grab()

        camera.grab = flaky
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, PROTOCOL, out, slm, camera, progress=False), 130)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["splits"]["train"]["status"], "interrupted")
            self.assertEqual(meta["splits"]["train"]["n_completed"], 5)
            self.assertNotIn("test", meta["splits"])
            part = load_capture(out, "train", ReadoutSpec(channel="all"))
            self.assertEqual(part["frames"].shape[0], 5)
            self.assertEqual(part["levels"].shape[0], 5)


FULL_PROTOCOL = dict(
    PROTOCOL,
    dark={"n_frames": 6, "min_signal_counts": 3.0},
    repeats={"n_probes": 3, "n_cycles": 4, "seed": 7, "at": ["start", "end"]},
)


class DarkAndRepeatTests(unittest.TestCase):
    def _devices(self, read_noise=0.0):
        hw = CaptureTests._hardware(self)
        layout = layout_for(hw, FULL_PROTOCOL)
        slm, camera = open_devices(hw, layout, simulate=True)
        camera._noise = read_noise
        return hw, slm, camera

    def test_stage_order_and_contents(self):
        hw, slm, camera = self._devices(read_noise=1.0)
        switched = []

        def light_switch(on):
            switched.append(on)
            camera.light = on

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                                         light_switch=light_switch), 0)
            self.assertEqual(switched, [False, True])
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["stage_order"],
                             ["dark", "repeat_start", "train", "test", "repeat_end"])
            self.assertTrue(all(s["status"] == "complete" for s in meta["splits"].values()))
            self.assertTrue(meta["splits"]["dark"]["light_check"]["passed"])
            # Stored frames + 2 warm-ups per stage + 2 light-check writes.
            self.assertEqual(slm.frames_written, (6 + 12 + 40 + 10 + 12) + 5 * 2 + 2)

            dark = load_capture(out, "dark", ReadoutSpec(channel="all"))
            self.assertIsNone(dark["fields"])
            self.assertEqual(dark["frames"].shape, (6, 6, 8))
            self.assertLess(dark["frames"].mean(), 2)

            start = load_capture(out, "repeat_start", ReadoutSpec(channel="all"))
            # Every cycle of 3 shows each probe once, in a shuffled order.
            cycles = start["probe_index"].reshape(4, 3)
            self.assertTrue(all(sorted(c) == [0, 1, 2] for c in cycles))
            self.assertFalse((cycles == cycles[0]).all())
            probes = random_levels(3, 16, 255, 7)
            np.testing.assert_array_equal(start["levels"], probes[start["probe_index"]])
            noise = meta["splits"]["repeat_start"]["noise"]
            self.assertGreater(noise["pixel_std_counts_median"], 0.3)
            self.assertLess(noise["pixel_std_counts_median"], 2.0)
            # A stable simulated setup shows no drift between start and end repeats.
            self.assertGreater(meta["drift"]["repeat_end"]["min_correlation"], 0.95)

    def test_light_check_catches_unblocked_laser(self):
        hw, slm, camera = self._devices()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            # Operator never blocks the laser: dark frames are as bright as probes.
            with self.assertRaises(RuntimeError):
                run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                            light_switch=lambda on: None)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["splits"]["dark"]["status"], "failed")
            self.assertIn("Light check failed", meta["splits"]["dark"]["error"])
            self.assertNotIn("train", meta["splits"])

    def test_light_check_catches_laser_left_blocked(self):
        hw, slm, camera = self._devices()

        def forgot_to_unblock(on):
            camera.light = False

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                run_capture(hw, FULL_PROTOCOL, Path(tmp) / "cap", slm, camera,
                            progress=False, light_switch=forgot_to_unblock)

    def test_probe_sets_must_be_distinct(self):
        hw, slm, camera = self._devices()
        layout = layout_for(hw, FULL_PROTOCOL)
        from tmbench.acquisition.capture import _stages
        same_seed = json.loads(json.dumps(FULL_PROTOCOL))
        same_seed["splits"]["test"]["seed"] = same_seed["splits"]["train"]["seed"]
        with self.assertRaisesRegex(ValueError, "share seed"):
            _stages(same_seed, layout)
        # Two levels and two modes allow only 4 probes: train and test must collide.
        tiny = {"pattern": {"n_modes": 2, "max_level": 2, "gap_pixels": 5},
                "splits": {"train": {"n_patterns": 20, "seed": 1},
                           "test": {"n_patterns": 20, "seed": 2}}}
        with self.assertRaisesRegex(ValueError, "identical probe"):
            _stages(tiny, layout_for(hw, tiny))
        _stages(FULL_PROTOCOL, layout)  # the real layout passes

    def test_dark_frames_need_light_switch(self):
        hw, slm, camera = self._devices()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            with self.assertRaises(ValueError):
                run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False)
            self.assertFalse(out.exists())


class LaserTests(unittest.TestCase):
    def _devices(self):
        hw, slm, camera = DarkAndRepeatTests._devices(self)
        from tmbench.acquisition.laser import open_laser
        laser = open_laser({**hw, "laser": {"driver": "arduino_ttl"}}, camera, simulate=True)
        return hw, slm, camera, laser

    def test_open_laser_switches_it_on(self):
        hw, slm, camera = DarkAndRepeatTests._devices(self)
        from tmbench.acquisition.laser import open_laser
        camera.light = False
        laser = open_laser({**hw, "laser": {"driver": "arduino_ttl"}}, camera, simulate=True)
        self.assertTrue(laser.is_on)
        self.assertTrue(camera.light)
        self.assertIsNone(open_laser({k: v for k, v in hw.items() if k != "laser"}, camera,
                                     simulate=True))

    def test_capture_switches_laser_and_records_it(self):
        from tmbench.acquisition.laser import LaserSwitch
        hw, slm, camera, laser = self._devices()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                                         light_switch=LaserSwitch(laser, verbose=False)), 0)
            self.assertEqual(laser.commands, [True, False, True])
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["devices"]["light_control"]["mode"], "automatic")
            self.assertTrue(meta["splits"]["dark"]["light_check"]["passed"])
            self.assertLess(load_capture(out, "dark", "raw_intensity")["frames"].mean(), 1)

    def test_laser_back_on_after_interrupt_in_dark_stage(self):
        from tmbench.acquisition.laser import LaserSwitch
        hw, slm, camera, laser = self._devices()
        grab, calls = camera.grab, [0]

        def interrupted_grab():
            calls[0] += 1
            if calls[0] == 4:
                raise KeyboardInterrupt
            return grab()

        camera.grab = interrupted_grab
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                                         light_switch=LaserSwitch(laser, verbose=False)), 130)
            self.assertTrue(laser.is_on)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["splits"]["dark"]["status"], "interrupted")

    def test_manual_switch_is_not_called_after_interrupt(self):
        hw, slm, camera = DarkAndRepeatTests._devices(self)
        switched = []
        grab, calls = camera.grab, [0]

        def interrupted_grab():
            calls[0] += 1
            if calls[0] == 4:
                raise KeyboardInterrupt
            return grab()

        camera.grab = interrupted_grab
        with tempfile.TemporaryDirectory() as tmp:
            run_capture(hw, FULL_PROTOCOL, Path(tmp) / "cap", slm, camera, progress=False,
                        light_switch=switched.append)
        self.assertEqual(switched, [False])  # no surprise prompt after Ctrl+C

    def test_cli_simulated_acquire_uses_laser(self):
        import contextlib, io, sys
        from tmbench.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"
            protocol = Path(tmp) / "protocol.json"
            protocol.write_text(json.dumps(FULL_PROTOCOL), encoding="utf-8")
            argv, sys.argv = sys.argv, ["tmbench", "acquire", "--simulate", "--protocol",
                                        str(protocol), "--output", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    self.assertEqual(main(), 0)
            finally:
                sys.argv = argv
            self.assertIn("Laser ON via simulated", printed.getvalue())
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["devices"]["light_control"]["device"], "simulated_laser")
            self.assertTrue(meta["splits"]["dark"]["light_check"]["passed"])


class HardCrash(BaseException):
    """Stands in for a process kill or power loss: nothing after it runs."""


class ResumeTests(unittest.TestCase):
    def _setup(self, protocol):
        hw = CaptureTests._hardware(self)
        slm, camera = open_devices(hw, layout_for(hw, protocol), simulate=True)

        def light_switch(on):
            camera.light = on

        return hw, slm, camera, light_switch

    def _crash_at(self, camera, n_grabs, exc=HardCrash):
        grab, calls = camera.grab, [0]

        def crashing():
            calls[0] += 1
            if calls[0] == n_grabs:
                raise exc
            return grab()

        camera.grab = crashing
        return grab

    def test_hard_crash_keeps_last_checkpoint(self):
        protocol = json.loads(json.dumps(PROTOCOL))
        protocol["capture"]["checkpoint_every"] = 10
        hw, slm, camera, _ = self._setup(protocol)
        self._crash_at(camera, 2 + 24)  # warm-up, then 23 stored train frames
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "cap"
            with self.assertRaises(HardCrash):
                run_capture(hw, protocol, out, slm, camera, progress=False)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            report = meta["splits"]["train"]
            self.assertEqual(report["status"], "running")  # the process never got to say
            self.assertEqual(report["n_completed"], 20)
            part = load_capture(out, "train", ReadoutSpec(channel="all"))
            self.assertEqual(part["frames"].shape[0], 20)
            self.assertTrue((part["session"] == 0).all())

    def test_resume_matches_uninterrupted_run(self):
        hw, slm, camera, light = self._setup(FULL_PROTOCOL)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ref = Path(tmp) / "ref"
            run_capture(hw, FULL_PROTOCOL, ref, slm, camera, progress=False, light_switch=light)

            hw, slm, camera, light = self._setup(FULL_PROTOCOL)
            # dark 2+6, light check 2, repeat_start 2+12, train warm-up 2, then 7 frames.
            self._crash_at(camera, 8 + 2 + 14 + 2 + 8, KeyboardInterrupt)
            out = Path(tmp) / "cap"
            self.assertEqual(run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                                         light_switch=light), 130)
            with self.assertRaises(FileExistsError):
                run_capture(hw, FULL_PROTOCOL, out, slm, camera, progress=False,
                            light_switch=light)

            # Next day: new process, new devices, same simulated optics.
            hw, slm, camera, light = self._setup(FULL_PROTOCOL)
            self.assertEqual(resume_capture(out, slm, camera, progress=False,
                                            light_switch=light), 0)
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["stage_order"],
                             ["dark", "repeat_start", "train",
                              "dark_s1", "repeat_s1", "train", "test", "repeat_end"])
            self.assertEqual(len(meta["sessions"]), 2)
            self.assertEqual(meta["splits"]["train"]["resumed"][0]["from_frame"], 7)
            self.assertTrue(all(r["status"] == "complete" for r in meta["splits"].values()))
            self.assertEqual(set(meta["drift"]), {"repeat_s1", "repeat_end"})
            self.assertGreater(meta["drift"]["repeat_s1"]["min_correlation"], 0.95)

            train = load_capture(out, "train", ReadoutSpec(channel="all"))
            expected = load_capture(ref, "train", ReadoutSpec(channel="all"))
            np.testing.assert_array_equal(train["levels"], expected["levels"])
            np.testing.assert_array_equal(train["frames"], expected["frames"])
            np.testing.assert_array_equal(train["session"], [0] * 7 + [1] * 33)
            with self.assertRaises(ValueError):
                resume_capture(out, slm, camera, progress=False, light_switch=light)

    def test_resume_refuses_other_camera_settings(self):
        hw, slm, camera, light = self._setup(PROTOCOL)
        self._crash_at(camera, 2 + 4, KeyboardInterrupt)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "cap"
            run_capture(hw, PROTOCOL, out, slm, camera, progress=False)
            hw["camera"].update(image_size_x=10)
            slm, camera = open_devices(hw, layout_for(hw, PROTOCOL), simulate=True)
            with self.assertRaisesRegex(ValueError, "same camera settings"):
                resume_capture(out, slm, camera, progress=False)


class CheckSetupTests(unittest.TestCase):
    def test_grating_sends_light_through_the_pinhole(self):
        from tmbench.acquisition.capture import check_setup
        hw = CaptureTests._hardware(self)
        protocol = {"pattern": {"n_modes": 1, "max_level": 256, "gap_pixels": 0}}
        slm, camera = open_devices(hw, layout_for(hw, protocol), simulate=True)
        # The simulator keeps only the first diffraction order, like the pinhole.
        with_grating = check_setup(slm, camera, level=0)
        plain = check_setup(slm, camera, level=0, bias_level=None)
        self.assertEqual(with_grating["grating_bias_level"], 128)
        self.assertIsNone(plain["grating_bias_level"])
        self.assertGreater(with_grating["mean"], 10 * max(plain["mean"], 0.1))


    def test_triggered_camera_needs_a_write_per_frame(self):
        from tmbench.acquisition.patterns import grating_frame
        hw = CaptureTests._hardware(self)
        self.assertTrue(hw["camera"]["trigger"])
        protocol = {"pattern": {"n_modes": 1, "max_level": 256, "gap_pixels": 0}}
        slm, camera = open_devices(hw, layout_for(hw, protocol), simulate=True)
        slm.write(grating_frame(slm.shape, 0))
        camera.grab()
        with self.assertRaisesRegex(RuntimeError, "without a new SLM image"):
            camera.grab()  # the real camera would hang here


class ReportTests(unittest.TestCase):
    def _capture(self, tmp, lag=False, read_noise=1.0):
        from tmbench.acquisition.report import capture_report
        hw = CaptureTests._hardware(self)
        hw["camera"].update(image_size_x=16, image_size_y=16)
        protocol = json.loads(json.dumps(FULL_PROTOCOL))
        protocol["repeats"].update(n_probes=4, n_cycles=5)
        slm, camera = open_devices(hw, layout_for(hw, protocol), simulate=True)
        camera._noise = read_noise
        if lag:  # camera returns the frame of the previously written pattern
            grab, held = camera.grab, []

            def lagged():
                held.append(grab())
                return held[-2] if len(held) > 1 else held[-1]

            camera.grab = lagged

        def light_switch(on):
            camera.light = on

        out = Path(tmp) / ("lag" if lag else "ok")
        try:
            run_capture(hw, protocol, out, slm, camera, progress=False,
                        light_switch=light_switch)
        except RuntimeError:
            pass  # a lagging camera can also fail the light check; report anyway
        return {c["name"]: c for c in capture_report(out, protocol)["checks"]}

    def test_good_capture_passes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            checks = self._capture(tmp)
        for name in ("Stages complete", "Light check", "Stuck frames",
                     "Frame/probe alignment", "Drift (repeat_end)"):
            self.assertEqual(checks[name]["status"], "PASS", (name, checks[name]))
        self.assertEqual(checks["Frame/probe alignment"]["value"], "lag 0")
        self.assertIn(checks["Signal-to-noise"]["status"], ("PASS", "WARN"))
        self.assertIn("min", checks["Full-run estimate"]["value"])

    def test_diagnostics_match_report(self):
        from tmbench.acquisition.report import capture_diagnostics
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            checks = self._capture(tmp)
            diag = capture_diagnostics(Path(tmp) / "ok")
        self.assertEqual(diag["snr_map"].shape, (8, 8))  # 0-degree channel of 16x16
        snr = float(checks["Signal-to-noise"]["value"].split()[0])
        self.assertAlmostEqual(float(np.median(diag["snr_map"])), snr, places=1)
        self.assertEqual(diag["lag"]["lag"], 0)
        self.assertEqual(diag["saturation_map"].shape, (16, 16))

    def test_lagging_camera_is_caught(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            checks = self._capture(tmp, lag=True)
        self.assertEqual(checks["Frame/probe alignment"]["status"], "FAIL")
        self.assertEqual(checks["Frame/probe alignment"]["value"], "lag 1")

    def test_periodic_order_is_undecidable(self):
        from tmbench.acquisition.report import frame_lag
        rng = np.random.default_rng(0)
        probes = rng.normal(size=(3, 50))
        index = np.tile(np.arange(3), 6)
        frames = probes[index] + 0.01 * rng.normal(size=(18, 50))
        self.assertTrue(frame_lag(frames, index)["periodic_order"])


if __name__ == "__main__":
    unittest.main()
