"""Capture calibration probes on the lab setup and load saved captures.

One capture run writes, into a fresh output directory, one ``<stage>.npz`` per
stage, in this order (dark and repeats only when the protocol asks for them):

1. ``dark`` - laser blocked: camera offset and read noise. The SLM shows one
   fixed check probe (``check_levels``); after unblocking, the same probe must
   look clearly brighter, which catches a laser never blocked or never unblocked.
2. ``repeat_start`` - a few fixed probes shown many times: measurement noise.
3. one stage per protocol split (``train``, ``test``) - random probes.
4. ``repeat_end`` - the same fixed probes again: drift over the run.

Every stage stores raw camera ``frames`` (n, h, w), ``slm_temperature_c``
(n,) and ``timestamp_unix`` (n,) taken after each frame. Probe stages also
store ``levels`` (n, modes) uint8 SLM phase levels; repeat stages store
``probe_index`` (n,) naming the fixed probe shown. ``metadata.json`` holds the
hardware and protocol configs, device reports, macropixel layout and a report
per stage (status, completed count, saturation, noise and drift summaries).

Raw frames are kept so the detector readout can be chosen afterwards
(see ``readout.py``). An interrupted or failed stage is saved with the frames
completed so far and an explicit status; later stages are not started.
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
    """Preallocated arrays for one stage; ``done`` counts completed frames."""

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


def capture_split(slm, camera, render, n, warmup_frames, buffer, progress=None) -> None:
    """Show ``render(k)`` for k in range(n) and grab one frame each into ``buffer``."""
    # Legacy behaviour: discard the first frames after (re)starting the sequence.
    for k in range(min(warmup_frames, n)):
        slm.write(render(k))
        camera.grab()
    for k in range(n):
        slm.write(render(k))
        buffer.frames[k] = camera.grab()
        buffer.timestamp_unix[k] = time.time()
        buffer.slm_temperature_c[k] = slm.temperature()
        buffer.done = k + 1
        if progress:
            progress(k + 1, n)


def _repeat_noise(frames: np.ndarray, probe_index: np.ndarray) -> dict | None:
    """Per-pixel spread over repeats of the same probe, in raw counts."""
    stds, means = [], []
    for p in np.unique(probe_index):
        shots = frames[probe_index == p].astype(float)
        if len(shots) >= 2:
            stds.append(shots.std(axis=0, ddof=1))
            means.append(shots.mean(axis=0))
    if not stds:
        return None
    std, mean = np.stack(stds), np.stack(means)
    bright = mean > np.median(mean)
    return {
        "pixel_std_counts_median": float(np.median(std)),
        "pixel_mean_counts_median": float(np.median(mean)),
        # Relative spread on the brighter half of the speckle, where it is meaningful.
        "bright_pixel_relative_std_median": float(np.median(std[bright] / mean[bright]))
        if bright.any() else None,
    }


def _drift(start: dict, end: dict) -> dict | None:
    """Correlation of each fixed probe's mean frame between the start and end repeats."""
    corrs = []
    for p in np.intersect1d(np.unique(start["probe_index"]), np.unique(end["probe_index"])):
        a = start["frames"][start["probe_index"] == p].astype(float).mean(axis=0).ravel()
        b = end["frames"][end["probe_index"] == p].astype(float).mean(axis=0).ravel()
        if a.std() > 0 and b.std() > 0:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    if not corrs:
        return None
    return {"probe_mean_frame_correlation": corrs, "min_correlation": min(corrs),
            "elapsed_s": float(end["timestamp_unix"][-1] - start["timestamp_unix"][-1])}


def _stages(protocol: dict, layout: MacropixelLayout) -> list[dict]:
    """Ordered capture stages: dark, repeat_start, protocol splits, repeat_end."""
    pattern = protocol["pattern"]
    n_modes, max_level = pattern["n_modes"], pattern["max_level"]
    stages = []

    dark = protocol.get("dark") or {}
    if dark.get("n_frames", 0) > 0:
        # Show the light-check probe during the dark frames too: if the laser was
        # never blocked, dark and check frames then look alike and the check fails.
        check = _check_levels(protocol)
        stages.append({"name": "dark", "kind": "dark", "n": dark["n_frames"],
                       "render": lambda k, frame=layout.render(check): frame,
                       "save": {"check_levels": check},
                       "report": {"check_seed": dark.get("check_seed", 0)}})

    repeats = protocol.get("repeats") or {}
    repeat_stages = {}
    if repeats.get("n_probes", 0) > 0 and repeats.get("n_cycles", 0) > 0:
        probes = random_levels(repeats["n_probes"], n_modes, max_level, repeats["seed"])
        # Cycle through the probes so repeats of one probe are spread over the stage.
        index = np.tile(np.arange(repeats["n_probes"]), repeats["n_cycles"])
        for at in repeats.get("at", ["start", "end"]):
            if at not in ("start", "end"):
                raise ValueError(f"repeats.at entries must be 'start' or 'end', got {at!r}")
            repeat_stages[at] = {
                "name": f"repeat_{at}", "kind": "repeat", "n": len(index),
                "levels": probes[index], "save": {"probe_index": index},
                "report": {"seed": repeats["seed"], "n_probes": repeats["n_probes"],
                           "n_cycles": repeats["n_cycles"]}}

    if "start" in repeat_stages:
        stages.append(repeat_stages["start"])
    for name, split in protocol["splits"].items():
        if name in ("dark", "repeat_start", "repeat_end"):
            raise ValueError(f"Split name {name!r} is reserved")
        levels = random_levels(split["n_patterns"], n_modes, max_level, split["seed"])
        stages.append({"name": name, "kind": "probes", "n": len(levels), "levels": levels,
                       "save": {}, "report": {"seed": split["seed"]}})
    if "end" in repeat_stages:
        stages.append(repeat_stages["end"])

    for stage in stages:
        if "levels" in stage:
            stage["render"] = lambda k, levels=stage["levels"]: layout.render(levels[k])
    _check_distinct(protocol, stages)
    return stages


def _check_distinct(protocol: dict, stages: list[dict]) -> None:
    """Refuse protocols whose probe sets share a seed or any identical probe.

    Train, test, the repeat probes and the light-check probe must be
    independent draws; a shared seed would silently make e.g. test == train.
    """
    seeds = {f"split {name}": split["seed"] for name, split in protocol["splits"].items()}
    if any(s["kind"] == "repeat" for s in stages):
        seeds["repeats"] = protocol["repeats"]["seed"]
    if any(s["kind"] == "dark" for s in stages):
        seeds["dark check_seed"] = protocol["dark"].get("check_seed", 0)
    by_seed = {}
    for owner, seed in seeds.items():
        if seed in by_seed:
            raise ValueError(f"{owner} and {by_seed[seed]} share seed {seed}; use distinct seeds")
        by_seed[seed] = owner

    # repeat_start and repeat_end deliberately show the same probes: one group.
    groups = {}
    for stage in stages:
        if stage["kind"] == "dark":
            rows = stage["save"]["check_levels"][None, :]
            group = "light-check probe"
        elif "levels" in stage:
            rows = stage["levels"]
            group = "repeat probes" if stage["kind"] == "repeat" else stage["name"]
        else:
            continue
        groups.setdefault(group, set()).update(row.tobytes() for row in rows)
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = len(groups[a] & groups[b])
            if shared:
                raise ValueError(f"{shared} identical probe(s) in both {a} and {b}")


def run_capture(hardware: dict, protocol: dict, output: Path, slm, camera,
                sources: dict | None = None, progress: bool = True,
                light_switch=None) -> int:
    """Run every capture stage into a fresh ``output`` directory.

    ``light_switch(on: bool)`` is called to block (False) and unblock (True)
    the laser around the dark stage; it is required when the protocol asks
    for dark frames. Returns 0, or 130 after Ctrl+C; re-raises a stage error
    after saving.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output {output} already exists; choose a fresh directory")
    layout = layout_for(hardware, protocol)
    if slm.shape != (layout.slm_height, layout.slm_width):
        raise ValueError(f"SLM shape {slm.shape} does not match layout")
    stages = _stages(protocol, layout)
    if any(s["kind"] == "dark" for s in stages) and light_switch is None:
        raise ValueError("Protocol asks for dark frames; pass light_switch to block the laser")
    output.mkdir(parents=True, exist_ok=True)
    pattern = protocol["pattern"]
    warmup = protocol.get("capture", {}).get("warmup_frames", 2)
    top = 2 ** camera.bit_depth - 1
    metadata = {
        "format": "tmbench.lab_capture.v2",
        "started": _now(),
        "sources": {k: str(v) for k, v in (sources or {}).items()},
        "hardware": hardware,
        "protocol": protocol,
        "layout": layout.describe(),
        "devices": {"slm": slm.describe(), "camera": camera.describe()},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "platform": platform.platform()},
        "stage_order": [s["name"] for s in stages],
        "splits": {},
    }
    meta_path = output / "metadata.json"
    _write_metadata(meta_path, metadata)

    code, error, kept = 0, None, {}
    for stage in stages:
        name = stage["name"]
        report = {"kind": stage["kind"], "n_requested": stage["n"], **stage["report"],
                  "started": _now(), "status": "running"}
        metadata["splits"][name] = report
        _write_metadata(meta_path, metadata)

        def show(done, total, name=name):
            if progress and (done == total or done % max(1, total // 20) == 0):
                print(f"{name}: {done}/{total}", flush=True)

        buffer = SplitBuffer(stage["n"], camera)
        try:
            if stage["kind"] == "dark":
                light_switch(False)
            capture_split(slm, camera, stage["render"], stage["n"], warmup, buffer, show)
            if stage["kind"] == "dark":
                light_switch(True)
                report["light_check"] = _light_check(slm, camera, layout, protocol, buffer)
            report["status"] = "complete"
        except KeyboardInterrupt:
            report["status"], code = "interrupted", 130
        except Exception as exc:  # keep partial data, then stop the run
            report["status"], error = "failed", exc
            report["error"] = f"{type(exc).__name__}: {exc}"
        arrays, done = buffer.arrays(), buffer.done
        extra = {key: (value[:done] if np.ndim(value) else value)
                 for key, value in stage["save"].items()}
        if "levels" in stage:
            extra["levels"] = stage["levels"][:done]
        np.savez_compressed(output / f"{name}.npz", **extra, **arrays)
        report.update({"n_completed": done, "finished": _now()})
        temps = arrays["slm_temperature_c"]
        if done and np.isfinite(temps).any():
            report["slm_temperature_c_range"] = [float(np.nanmin(temps)), float(np.nanmax(temps))]
        if done:
            frames = arrays["frames"]
            report["frame_max"] = int(frames.max())
            report["frame_mean"] = float(frames.mean())
            report["saturated_fraction"] = float((frames >= top).mean())
        if stage["kind"] == "dark" and done:
            report["dark_mean_counts"] = float(arrays["frames"].mean())
            report["dark_pixel_std_counts_median"] = float(
                np.median(arrays["frames"].astype(float).std(axis=0)))
        if stage["kind"] == "repeat" and done:
            kept[name] = {"frames": arrays["frames"], "probe_index": extra["probe_index"],
                          "timestamp_unix": arrays["timestamp_unix"]}
            report["noise"] = _repeat_noise(arrays["frames"], extra["probe_index"])
        _write_metadata(meta_path, metadata)
        if report["status"] != "complete":
            break
    if "repeat_start" in kept and "repeat_end" in kept:
        metadata["drift"] = _drift(kept["repeat_start"], kept["repeat_end"])
    metadata["finished"] = _now()
    _write_metadata(meta_path, metadata)
    if error is not None:
        raise error
    return code


def _check_levels(protocol: dict) -> np.ndarray:
    pattern = protocol["pattern"]
    return random_levels(1, pattern["n_modes"], pattern["max_level"],
                         protocol["dark"].get("check_seed", 0))[0]


def _light_check(slm, camera, layout, protocol, dark_buffer) -> dict:
    """After unblocking, confirm the check probe is clearly brighter than in the dark frames.

    The dark frames showed the same probe, so this fails if the laser was never
    blocked (both bright) or never unblocked (both dark): either makes the run useless.
    Passing needs lit - dark >= max(min_signal_counts, lit / 2).
    """
    probe = layout.render(_check_levels(protocol))
    slm.write(probe)
    camera.grab()  # discard, as in the capture warm-up
    slm.write(probe)
    lit = camera.grab()
    dark_mean = float(dark_buffer.frames[:dark_buffer.done].mean())
    lit_mean = float(lit.mean())
    threshold = max(float(protocol["dark"].get("min_signal_counts", 3.0)), lit_mean / 2)
    result = {"dark_mean_counts": dark_mean, "lit_mean_counts": lit_mean,
              "required_difference_counts": threshold,
              "passed": lit_mean - dark_mean >= threshold}
    if not result["passed"]:
        raise RuntimeError(
            f"Light check failed: probe frame mean {lit_mean:.1f} counts vs dark {dark_mean:.1f} "
            f"(need +{threshold:.1f}). Was the laser blocked for the dark frames and unblocked after?"
        )
    return result


def load_capture(path: Path, split: str, readout: str | ReadoutSpec = "legacy_notebook") -> dict:
    """Load one stage as solver-ready arrays.

    Returns ``fields`` (n, modes) complex probes (None for ``dark``), ``signal``
    (n, detectors) from the chosen readout, the raw arrays and metadata.
    """
    path = Path(path)
    spec = PRESETS[readout] if isinstance(readout, str) else readout
    metadata = read_json(path / "metadata.json")
    with np.load(path / f"{split}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return {
        "fields": levels_to_field(arrays["levels"]) if "levels" in arrays else None,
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
