"""Capture calibration probes on the lab setup and load saved captures.

One capture run writes, into a fresh output directory:

* ``<split>.npz`` - ``levels`` (n, modes) uint8 SLM phase levels,
  ``frames`` (n, h, w) raw camera frames, ``slm_temperature_c`` (n,),
  ``timestamp_unix`` (n,) taken after each frame.
* ``metadata.json`` - hardware and protocol configs, device reports,
  macropixel layout, per-split status and completed counts.

Raw frames are kept so the detector readout can be chosen afterwards
(see ``readout.py``). Interrupted or failed splits are saved with the frames
completed so far and an explicit status.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .patterns import MacropixelLayout, levels_to_field, random_levels
from .readout import PRESETS, ReadoutSpec, detector_signal


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def layout_for(hardware: dict, protocol: dict) -> MacropixelLayout:
    pattern = protocol["pattern"]
    return MacropixelLayout(
        slm_height=hardware["slm"]["height"], slm_width=hardware["slm"]["width"],
        n_modes=pattern["n_modes"], gap_pixels=pattern["gap_pixels"],
        segment_factor=pattern.get("segment_factor", 1.0),
        bias_level=pattern.get("bias_level", 128),
    )


def open_devices(hardware: dict, layout: MacropixelLayout, simulate: bool = False):
    """Return (slm, camera). The SLM is opened first; it drives the camera trigger."""
    if simulate:
        from .simulate import SimulatedCamera, SimulatedSLM
        slm = SimulatedSLM(hardware)
        return slm, SimulatedCamera(hardware, slm, layout)
    from .camera import AlkeriaCamera
    from .slm import MeadowlarkSLM
    slm = MeadowlarkSLM(hardware)
    try:
        camera = AlkeriaCamera(hardware)
    except BaseException:
        slm.close()
        raise
    return slm, camera


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_metadata(path: Path, metadata: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class SplitBuffer:
    """Preallocated arrays for one split; ``done`` counts completed probes."""

    def __init__(self, n: int, camera):
        dtype = np.uint8 if camera.bit_depth == 8 else np.uint16
        self.frames = np.zeros((n, camera.height, camera.width), dtype=dtype)
        self.slm_temperature_c = np.full(n, np.nan)
        self.timestamp_unix = np.full(n, np.nan)
        self.done = 0

    def arrays(self) -> dict:
        d = self.done
        return {"frames": self.frames[:d], "slm_temperature_c": self.slm_temperature_c[:d],
                "timestamp_unix": self.timestamp_unix[:d]}


def capture_split(slm, camera, layout, levels, warmup_frames, buffer, progress=None) -> None:
    """Display each probe and grab one frame into ``buffer``."""
    n = len(levels)
    # Legacy behaviour: discard the first frames after (re)starting the sequence.
    for k in range(min(warmup_frames, n)):
        slm.write(layout.render(levels[k]))
        camera.grab()
    for k in range(n):
        slm.write(layout.render(levels[k]))
        buffer.frames[k] = camera.grab()
        buffer.timestamp_unix[k] = time.time()
        buffer.slm_temperature_c[k] = slm.temperature()
        buffer.done = k + 1
        if progress:
            progress(k + 1, n)


def run_capture(hardware: dict, protocol: dict, output: Path, slm, camera,
                sources: dict | None = None, progress: bool = True) -> int:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output {output} already exists; choose a fresh directory")
    output.mkdir(parents=True, exist_ok=True)
    layout = layout_for(hardware, protocol)
    if slm.shape != (layout.slm_height, layout.slm_width):
        raise ValueError(f"SLM shape {slm.shape} does not match layout")
    pattern = protocol["pattern"]
    warmup = protocol.get("capture", {}).get("warmup_frames", 2)
    metadata = {
        "format": "tmbench.lab_capture.v1",
        "started": _now(),
        "sources": {k: str(v) for k, v in (sources or {}).items()},
        "hardware": hardware,
        "protocol": protocol,
        "layout": layout.describe(),
        "devices": {"slm": slm.describe(), "camera": camera.describe()},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "platform": platform.platform()},
        "splits": {},
    }
    meta_path = output / "metadata.json"
    _write_metadata(meta_path, metadata)

    code = 0
    for name, split in protocol["splits"].items():
        levels = random_levels(split["n_patterns"], pattern["n_modes"],
                               pattern["max_level"], split["seed"])
        report = {"n_requested": len(levels), "seed": split["seed"], "started": _now(),
                  "status": "running"}
        metadata["splits"][name] = report
        _write_metadata(meta_path, metadata)

        def show(done, total, name=name):
            if progress and (done == total or done % max(1, total // 20) == 0):
                print(f"{name}: {done}/{total}", flush=True)

        error = None
        buffer = SplitBuffer(len(levels), camera)
        try:
            capture_split(slm, camera, layout, levels, warmup, buffer, show)
            report["status"] = "complete"
        except KeyboardInterrupt:
            report["status"], code = "interrupted", 130
        except Exception as exc:  # keep partial data, then stop the run
            report["status"], error = "failed", exc
            report["error"] = f"{type(exc).__name__}: {exc}"
        arrays, done = buffer.arrays(), buffer.done
        np.savez_compressed(output / f"{name}.npz", levels=levels[:done], **arrays)
        report.update({"n_completed": done, "finished": _now()})
        temps = arrays["slm_temperature_c"]
        if done and np.isfinite(temps).any():
            report["slm_temperature_c_range"] = [float(np.nanmin(temps)), float(np.nanmax(temps))]
        if done:
            report["frame_max"] = int(arrays["frames"].max())
            report["saturated_fraction"] = float(
                (arrays["frames"] >= 2 ** camera.bit_depth - 1).mean())
        _write_metadata(meta_path, metadata)
        if report["status"] != "complete":
            break
    metadata["finished"] = _now()
    _write_metadata(meta_path, metadata)
    if error is not None:
        raise error
    return code


def load_capture(path: Path, split: str, readout: str | ReadoutSpec = "legacy_notebook") -> dict:
    """Load one split as solver-ready arrays.

    Returns ``fields`` (n, modes) complex probes, ``signal`` (n, detectors)
    from the chosen readout, the raw ``levels``/``frames`` and metadata.
    """
    path = Path(path)
    spec = PRESETS[readout] if isinstance(readout, str) else readout
    metadata = read_json(path / "metadata.json")
    with np.load(path / f"{split}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return {
        "fields": levels_to_field(arrays["levels"]),
        "signal": detector_signal(arrays["frames"], spec) if len(arrays["frames"]) else
        np.zeros((0, 0)),
        "readout": spec.describe(),
        "status": metadata["splits"][split]["status"],
        "metadata": metadata,
        **arrays,
    }


def check_setup(slm, camera, level: int = 0, output: Path | None = None) -> dict:
    """Show a uniform SLM frame, grab one camera frame and report its statistics."""
    slm.write(np.full(slm.shape, level, dtype=np.uint8))
    camera.grab()  # discard one frame, matching the capture warm-up
    frame = camera.grab()
    top = 2 ** camera.bit_depth - 1
    report = {
        "slm_level": level,
        "frame_shape": list(frame.shape),
        "min": int(frame.min()), "max": int(frame.max()), "mean": float(frame.mean()),
        "saturated_fraction": float((frame >= top).mean()),
        "slm_temperature_c": slm.temperature(),
        "devices": {"slm": slm.describe(), "camera": camera.describe()},
    }
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, frame=frame, report=json.dumps(report))
    return report
