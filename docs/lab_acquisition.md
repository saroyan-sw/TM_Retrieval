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

The first `warmup_frames` (2) probes of each split are shown and grabbed
again before the stored sequence, as in the legacy code.

## Commands

Run from the repository root with the project venv (Python 3.11, created
with `--system-site-packages` so `alkusb3` is visible):

```powershell
.\.venv\Scripts\python.exe -m tmbench acquire-check --level 0
.\.venv\Scripts\python.exe -m tmbench acquire --output runs/lab_random_phase_64_001
```

`--shutter N` overrides the camera shutter. `--simulate` runs the same code
on software stand-ins (`simulate.py`) without hardware. Use it to check the
pipeline only; it says nothing about the optics. `--hardware` and
`--protocol` select other configs.

## Output

Stages run in this order (dark and repeats only if the protocol has
`dark` / `repeats` sections; `random_phase_64` has both):

1. `dark`: the operator is prompted to **block** the laser; 50 frames are
   grabbed while the SLM shows one fixed check probe. Then the operator is
   prompted to **unblock**, and the same probe is grabbed again. The run stops
   unless the lit frame mean exceeds the dark mean by at least
   `max(min_signal_counts, lit/2)`. This catches a laser that was never
   blocked or never unblocked.
2. `repeat_start`: 5 fixed probes, cycled 20 times (measurement noise).
3. `train`, `test`: random probes.
4. `repeat_end`: the same 5 probes again (drift over the run).

A fresh directory (existing non-empty outputs are refused) containing:

| File | Content |
|---|---|
| `dark.npz` | `frames` raw counts, `check_levels`, `slm_temperature_c`, `timestamp_unix` |
| `repeat_start.npz`, `repeat_end.npz` | as below, plus `probe_index` (n,) naming the fixed probe shown |
| `train.npz`, `test.npz` | `levels` (n, modes) uint8, `frames` (n, 96, 96) raw counts, `slm_temperature_c`, `timestamp_unix` |
| `metadata.json` | hardware + protocol configs, device reports, macropixel layout, stage order, per-stage status, completed count, frame mean/max, saturation fraction, SLM temperature range; dark mean and noise, light-check result; repeat noise (per-pixel std over repeats); `drift` (start-vs-end correlation of each fixed probe's mean frame) |

Frames are always stored raw (8-bit counts with the current config), so the
readout below can be chosen after capture.

An interrupted (Ctrl+C) or failed stage is saved with the frames completed
so far and status `interrupted` / `failed`. Later stages are not started.
`load_capture(path, "dark")` returns `fields=None`.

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
