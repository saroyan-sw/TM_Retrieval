# Lab acquisition: Meadowlark PCIe SLM + Alkeria camera

`tmbench.acquisition` captures calibration probes on the local setup. It is
ported from the earlier `tm_engineering` project (`utils/utils.py`,
`model/utils.py`, `configs/config4.json`, `tm_retrieval_edvard.ipynb`,
state of 2026-11-26/27). That folder was only read, never modified.

## Hardware chain

1. A random phase level in `[0, max_level)` is drawn for each probe mode.
2. The modes are tiled as macropixels on the 1024x1024 Meadowlark SLM
   (`grid = ceil(sqrt(d)) x ceil(d / rows)`). A `gap_pixels` border is set to 0, and
   +128 is added on every other column, modulo 256. That grating sends the
   probe into the first diffraction order.
3. `Write_image` + `ImageWriteComplete`. The SLM's output pulse on image flip
   triggers the camera (external input 1, 3000 delay).
4. The Alkeria camera returns one raw 8-bit 96x96 crop per probe.
5. An Arduino (CH340 USB-serial, COM3, found automatically) drives the laser's
   TTL input from pin 8: `b'1'` on, `b'0'` off. The capture switches the laser
   off for the dark frames and back on afterwards (`laser` section of the
   hardware config, `acquisition/laser.py`). The port is opened with DTR held
   low so the Arduino is not reset (its firmware sets the pin LOW, laser off,
   at boot), and every program that opens it switches the laser on first.

The first `warmup_frames` (2) probes of each split are shown and grabbed
again before the stored sequence, as in the legacy code.

## Commands

Run from the repository root with the project venv (Python 3.11, created
with `--system-site-packages` so `alkusb3` is visible):

```powershell
.\.venv\Scripts\python.exe -m tmbench acquire-check --level 0
.\.venv\Scripts\python.exe -m tmbench acquire --output runs/lab_random_phase_64_001
.\.venv\Scripts\python.exe -m tmbench acquire --resume runs/lab_random_phase_64_001
.\.venv\Scripts\python.exe -m tmbench laser on      # or off
```

`acquire` and `acquire-check` switch the laser on when they start (and wait
`settle_on_s`), and leave it on when they finish or stop. `--manual-laser`
falls back to block/unblock prompts, e.g. if the Arduino is unplugged.

`acquire-check` shows a uniform level with the 0/128 column grating (the
`pattern.bias_level` of `--protocol`, 2 px period) so the light goes to the
first diffraction order and passes the pinhole, as in every probe.
`--no-grating` shows the plain level instead; its light stays in the zeroth
order, which the pinhole should block, so expect a near-dark frame.

`--shutter N` overrides the camera shutter. `--simulate` runs the same code
on software stand-ins (`simulate.py`) without hardware. Use it to check the
pipeline only; it says nothing about the optics. `--hardware` and
`--protocol` select other configs.

## Quick checks in Jupyter

[`notebooks/lab_quick_check.ipynb`](../notebooks/lab_quick_check.ipynb) checks the
SLM and camera with the project's drivers instead of the vendor apps: grating vs no
grating (pinhole check), shutter sweep, live view, probe patterns with repeatability,
polarization channels and timing. Start it with
`.\.venv\Scripts\python.exe -m jupyter lab`, close the Blink and Alkeria apps first,
and run its last cell (close devices) before using `acquire`. Only one program
can hold the laser's COM port at a time, too. Its section 3 switches the laser
off and on while grabbing frames and measures how long the laser takes to
recover full power: if that is longer than `settle_on_s` (5 s), raise it in the
hardware config.

[`notebooks/smoke_test.ipynb`](../notebooks/smoke_test.ipynb) runs the smoke
capture once per shutter value (default 1500, 2000, 2500; the laser is switched
off and on by code for the dark frames), shows each run's checklist and figures (example frame,
saturation map, histogram vs ideal speckle, signal-to-noise map, noise vs
brightness, frame mean over time), compares the shutters and recommends one.
Captures are saved under `runs/smoke_<timestamp>/shutter_<N>/`.

[`notebooks/full_run.ipynb`](../notebooks/full_run.ipynb) runs the full capture
(`SHUTTER`, `OUTPUT`, `RESUME = True` to continue an interrupted run), closes the
devices, then shows the stage table, the checklist (saved as `report.json`), the
figures, a timeline of frame mean and SLM temperature over the whole run, the
repeat probes at the start vs the end (drift), and loads train/test as the fit will.

## Experiment procedure

0. **Prepare the setup.** Switch on the laser and the SLM at least 30 minutes
   before capturing, so their output and temperature settle. Check that the
   laser wavelength matches the SLM LUT in the hardware config
   (`slm6914_at532.lut`, 532 nm); with another wavelength the phase levels are
   wrong.
1. **Device check:** `acquire-check --level 0 --output runs/check_001.npz`.
   The devices open, a frame comes back, and the SLM temperature is read.
2. **Smoke test:** `acquire --protocol configs/acquisition/smoke_test_64.json
   --output runs/smoke_001` (about 165 frames). Use it to set the shutter on
   real probe frames (`acquire-check` shows a flat SLM frame, which is not
   representative), to measure the time per frame, and to check the prompts,
   light check and saving. Then run
   `smoke-report runs/smoke_001`: it prints every check as PASS / WARN / FAIL
   (saturation, brightness, speckle contrast, stuck frames, frame interval and
   full-run estimate, repeat noise, signal-to-noise, frame/probe alignment,
   drift), saves `report.json` in the folder, and exits with 1 if anything
   failed. Thresholds are in `THRESHOLDS` in `report.py` and are starting
   points to tune on real data. Repeat with `--shutter N` and a new folder if
   needed.
3. **Full run:** `acquire --shutter N --output runs/lab_random_phase_64_002`
   (or `notebooks/full_run.ipynb`). It runs by itself, including switching the
   laser for the dark frames, so nothing on the table is touched.
4. **Fit** with an amplitude readout over all pixels and check predictions on
   the test probes.

## Output

Stages run in this order (dark and repeats only if the protocol has
`dark` / `repeats` sections; `random_phase_64` has both):

1. `dark`: the laser is switched **off** (waiting `settle_off_s`); 50 frames
   are grabbed while the SLM shows one fixed check probe. Then the laser is
   switched back **on** (waiting `settle_on_s`), and the same probe is grabbed
   again. The run stops unless the lit frame mean exceeds the dark mean by at
   least `max(min_signal_counts, lit/2)`. This catches a laser that did not
   switch, and a beam that no longer reaches the camera. If the dark stage is
   interrupted or fails, the laser is switched back on.
2. `repeat_start`: 5 fixed probes, cycled 20 times (measurement noise).
3. `train`, `test`: random probes.
4. `repeat_end`: the same 5 probes again (drift over the run).

A fresh directory (existing non-empty outputs are refused) containing
`metadata.json` and one subdirectory per stage with `.npy` arrays:

| Stage directory | Arrays |
|---|---|
| all stages | `frames` (n, 96, 96) raw counts, `slm_temperature_c`, `timestamp_unix`, `session` (which session took each frame) |
| `train/`, `test/` | plus `levels` (n, modes) uint8 |
| `repeat_*/` | plus `levels` and `probe_index` (n,) naming the fixed probe shown |
| `dark*/` | plus `check_levels` (the probe shown during the dark frames) |

`metadata.json` holds the hardware and protocol configs, device reports,
macropixel layout, sessions, the order stages actually ran in, and a report
per stage: status, `n_completed`, frame mean/max, saturation fraction, SLM
temperature range; dark mean and noise and the light-check result; repeat
noise (per-pixel std over repeats). `drift` compares every later repeat stage
with `repeat_start` (correlation of each fixed probe's mean frame).

Arrays are preallocated for the whole stage and written frame by frame. Only
the first `n_completed` rows are valid, so read captures with `load_capture`,
which truncates them. Frames are always stored raw (8-bit counts with the
current config), so the readout below can be chosen after capture.
`load_capture(path, "dark")` returns `fields=None`.

## Interruptions and resuming

- **Ctrl+C or an error:** the stage is marked `interrupted` / `failed` with
  every frame taken so far. Later stages are not started.
- **Hard crash** (process killed, power loss): progress is checkpointed every
  `capture.checkpoint_every` (50) frames, so at most that many frames are lost.
  The stage stays `running` in the metadata.
- **Resume** with `acquire --resume <dir>`, later the same day or on another
  day. It uses the stored hardware and protocol (no `--shutter`), and refuses a
  camera that gives a different frame size or bit depth. Before continuing, it
  takes new dark frames (`dark_s1`, switching the laser again) and shows
  the repeat probes again (`repeat_s1`). Then it continues the unfinished stage
  from its last saved frame and runs the remaining stages. The probes are
  regenerated from the same seeds, so the sequence is the same as an
  uninterrupted run.
- **Before merging sessions, check `drift.repeat_s1`.** The transmission
  matrix can change overnight (temperature, mechanics). If the correlation is
  well below the within-session `drift.repeat_end`, fit the sessions
  separately (split by `session`) or start a new run.

## Probe sets are distinct

Train, test, the repeat probes and the light-check probe must use different
seeds, and no probe may appear in two of these sets. A protocol that breaks
this is refused before anything is captured.

## Readout (chosen after capture)

Frames are stored raw because the two legacy code paths disagree:

| Preset | Source | Processing |
|---|---|---|
| `legacy_notebook` | `tm_retrieval_edvard.ipynb` (used for the measurements) | 0-degree sub-pixel of the 2x2 polarization mosaic, every 2nd pixel, first 4, intensity `counts/256` |
| `legacy_library` | `utils/utils.py get_setup_output` | mean of 4 sub-pixels, 2x2 block mean, amplitude `sqrt(counts/256)` |
| `raw_intensity` | - | every pixel, `counts/256` |

```python
from tmbench.acquisition import load_capture, ReadoutSpec
train = load_capture("runs/lab_random_phase_64_001", "train", "legacy_notebook")
X, Y = train["fields"], train["signal"]   # complex probes, detector measurements
```

Custom readouts use `ReadoutSpec(channel, block, stride, count, quantity, full_scale)`.

## Deliberate differences from the legacy code

- Pixels outside the macropixel grid are 0. Legacy `np.empty` left them uninitialized.
- The macropixel gap is set in the protocol (5, matching the notebook's
  override). The legacy `inter_pixel_distance` config key was never read;
  the library default was 8.
- Probe sequences use `numpy.random.default_rng(seed)`, so the same seeds
  give different probes than the legacy `np.random.seed` draws.
- `image_size_x` is treated as frame width and `image_size_y` as height.
  The legacy decoder used the opposite order. The two agree for the
  current square 96x96 crop. Check the orientation before using a non-square crop.
- Frames are rendered one at a time instead of building every 1-megapixel
  frame in memory (the legacy approach needed ~2 GB for 2000 probes).
- The legacy `config.json` (`color_coding: "mono8"`) was rejected by its own
  `open_camera`. It is not ported; the active config is `config4.json`.

## Not yet verified on hardware

The drivers reproduce the legacy calls one-for-one but have not been run
against the devices from this repository. Run `acquire-check` first: it
should report a non-saturated frame and the SLM temperature.
