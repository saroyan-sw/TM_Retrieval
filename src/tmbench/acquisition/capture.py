"""Capture calibration probes on the lab setup, resume interrupted runs, load captures.

A capture run lives in one output directory with ``metadata.json`` and one
subdirectory per stage. Stages run in this order (dark and repeats only when
the protocol asks for them):

1. ``dark`` - laser off (switched by ``light_switch``: the Arduino TTL box via
   ``laser.LaserSwitch``, or an operator prompt): camera offset and read noise.
   The SLM shows one fixed check probe (``check_levels``); with the laser back
   on, the same probe must look clearly brighter, which catches a laser that
   never went off, never came back, or a beam that no longer reaches the camera.
2. ``repeat_start`` - a few fixed probes shown many times: measurement noise.
3. one stage per protocol split (``train``, ``test``) - random probes.
4. ``repeat_end`` - the same fixed probes again: drift over the run.

Each stage directory holds ``.npy`` arrays preallocated for the whole stage
and written frame by frame: raw camera ``frames`` (n, h, w),
``slm_temperature_c``, ``timestamp_unix`` and ``session`` (n,). Probe stages
also hold ``levels`` (n, modes) uint8 phase levels; repeat stages hold
``probe_index`` (n,). Only the first ``n_completed`` rows (in the stage report
in ``metadata.json``) are valid; ``load_capture`` truncates to them.

Progress is checkpointed every ``capture.checkpoint_every`` frames, so a hard
crash loses at most that many frames. ``resume_capture`` continues an
unfinished run in a new session: it first takes new dark frames and shows the
repeat probes again (``dark_s1``, ``repeat_s1``, ...), so the metadata
``drift`` section shows whether the setup still matches the first session.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from .patterns import LEVELS_PER_2PI, MacropixelLayout, grating_frame, levels_to_field, random_levels
from .readout import PRESETS, ReadoutSpec, detector_signal

FORMAT = "tmbench.lab_capture.v2"
PER_FRAME = ("frames", "slm_temperature_c", "timestamp_unix", "session", "levels", "probe_index",
             "active_modes")
DEFAULT_CHECKPOINT_EVERY = 50


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def layout_for(hardware: dict, protocol: dict) -> MacropixelLayout:
    pattern = protocol["pattern"]
    active_shape = pattern.get("active_shape")
    origins = pattern.get("mode_origins")
    return MacropixelLayout(
        slm_height=hardware["slm"]["height"], slm_width=hardware["slm"]["width"],
        n_modes=pattern["n_modes"], gap_pixels=pattern["gap_pixels"],
        segment_factor=pattern.get("segment_factor", 1.0),
        bias_level=pattern.get("bias_level", 128),
        active_shape=tuple(active_shape) if active_shape is not None else None,
        footprint=pattern.get("footprint", "rectangle"), active_area=pattern.get("active_area"),
        placement=pattern.get("placement", "grid"), offset_pixels=pattern.get("offset_pixels", 0),
        placement_seed=pattern.get("placement_seed", 0),
        mode_origins=tuple(map(tuple, origins)) if origins is not None else None,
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


class StageStore:
    """On-disk arrays for one stage, written frame by frame through memory maps."""

    def __init__(self, directory: Path, arrays: dict):
        self.dir = Path(directory)
        self.arrays = arrays
        self.done = 0

    @classmethod
    def create(cls, directory: Path, n: int, camera, extra: dict) -> "StageStore":
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        dtype = np.uint8 if camera.bit_depth == 8 else np.uint16
        specs = {"frames": ((n, camera.height, camera.width), dtype, 0),
                 "slm_temperature_c": ((n,), np.float64, np.nan),
                 "timestamp_unix": ((n,), np.float64, np.nan),
                 "session": ((n,), np.int16, -1)}
        arrays = {}
        for name, (shape, dt_, fill) in specs.items():
            arrays[name] = open_memmap(directory / f"{name}.npy", mode="w+", dtype=dt_, shape=shape)
            arrays[name][:] = fill
        for name, value in extra.items():
            np.save(directory / f"{name}.npy", value)
        store = cls(directory, arrays)
        store.flush()
        return store

    @classmethod
    def open(cls, directory: Path, camera, done: int) -> "StageStore":
        directory = Path(directory)
        arrays = {name: np.load(directory / f"{name}.npy", mmap_mode="r+")
                  for name in ("frames", "slm_temperature_c", "timestamp_unix", "session")}
        dtype = np.uint8 if camera.bit_depth == 8 else np.uint16
        frames = arrays["frames"]
        if frames.shape[1:] != (camera.height, camera.width) or frames.dtype != dtype:
            raise ValueError(
                f"Stored frames are {frames.dtype} {frames.shape[1:]}; camera now gives "
                f"{np.dtype(dtype)} {(camera.height, camera.width)}. Resume needs the same camera settings."
            )
        store = cls(directory, arrays)
        store.done = done
        return store

    def __getattr__(self, name):
        try:
            return self.__dict__["arrays"][name]
        except KeyError:
            raise AttributeError(name) from None

    def flush(self) -> None:
        for array in self.arrays.values():
            array.flush()

    def view(self) -> dict:
        d = self.done
        return {name: array[:d] for name, array in self.arrays.items()}

    def close(self) -> None:
        self.flush()
        self.arrays = {}


def capture_split(slm, camera, render, start, n, warmup_frames, store, session,
                  checkpoint_every=0, checkpoint=None, progress=None) -> None:
    """Show ``render(k)`` for k in [start, n) and write one frame each into ``store``."""
    # Legacy behaviour: discard the first frames after (re)starting the sequence.
    for k in range(start, min(start + warmup_frames, n)):
        slm.write(render(k))
        camera.grab()
    unix_start, clock_start = time.time(), time.perf_counter()
    for k in range(start, n):
        slm.write(render(k))
        store.frames[k] = camera.grab()
        store.timestamp_unix[k] = unix_start + (time.perf_counter() - clock_start)
        store.slm_temperature_c[k] = slm.temperature()
        store.session[k] = session
        store.done = k + 1
        if checkpoint and checkpoint_every and (k + 1 - start) % checkpoint_every == 0:
            store.flush()
            checkpoint(k + 1)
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


def _drift(start: dict, later: dict) -> dict | None:
    """Correlation of each fixed probe's mean frame between two repeat stages."""
    corrs = []
    for p in np.intersect1d(np.unique(start["probe_index"]), np.unique(later["probe_index"])):
        a = start["frames"][start["probe_index"] == p].astype(float).mean(axis=0).ravel()
        b = later["frames"][later["probe_index"] == p].astype(float).mean(axis=0).ravel()
        if a.std() > 0 and b.std() > 0:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    if not corrs:
        return None
    return {"probe_mean_frame_correlation": corrs, "min_correlation": min(corrs),
            "elapsed_s": float(np.nanmax(later["timestamp_unix"]) - np.nanmax(start["timestamp_unix"]))}


def _phase_commands(pattern: dict, stage: dict, count: int, seed: int) -> np.ndarray:
    n_modes, max_level = pattern["n_modes"], pattern["max_level"]
    levels = random_levels(count, n_modes, max_level, seed)
    start = stage.get("relative_phase_start")
    if start is None:
        return levels
    if (n_modes < 2 or max_level != LEVELS_PER_2PI or type(start) is not int
            or not 0 <= start <= LEVELS_PER_2PI - count or "relative_phase_seed" not in pattern):
        raise ValueError("Relative-phase samples require two or more modes and a valid 255-level pool slice")
    order = np.random.default_rng(pattern["relative_phase_seed"]).permutation(LEVELS_PER_2PI)
    # Preserve the random global phase while sampling the first mode pair without replacement.
    levels[:, 1] = (levels[:, 0].astype(int) + order[start:start + count]) % LEVELS_PER_2PI
    return levels


def _check_levels(protocol: dict) -> np.ndarray:
    pattern = protocol["pattern"]
    dark = protocol["dark"]
    return _phase_commands(pattern, dark, 1, dark.get("check_seed", 0))[0]


def _dark_stage(protocol: dict, layout: MacropixelLayout, name: str) -> dict:
    # Show the light-check probe during the dark frames too: if the laser was
    # never blocked, dark and check frames then look alike and the check fails.
    check = _check_levels(protocol)
    return {"name": name, "kind": "dark", "n": protocol["dark"]["n_frames"],
            "render": lambda k, frame=layout.render(check): frame,
            "save": {"check_levels": check},
            "report": {"check_seed": protocol["dark"].get("check_seed", 0)}}


def _repeat_stage(protocol: dict, layout: MacropixelLayout, name: str) -> dict:
    pattern, repeats = protocol["pattern"], protocol["repeats"]
    probes = _phase_commands(pattern, repeats, repeats["n_probes"], repeats["seed"])
    # Each cycle shows every probe once, so repeats are spread over the stage.
    # The order inside a cycle is shuffled (seeded): with a fixed 0,1,2,... order
    # a camera lagging one probe behind would look exactly like a correct one.
    order_rng = np.random.default_rng([repeats["seed"], 1])
    index = np.concatenate([order_rng.permutation(repeats["n_probes"])
                            for _ in range(repeats["n_cycles"])])
    levels = probes[index]
    return {"name": name, "kind": "repeat", "n": len(index), "levels": levels,
            "render": lambda k: layout.render(levels[k]),
            "save": {"probe_index": index, "levels": levels},
            "report": {"seed": repeats["seed"], "n_probes": repeats["n_probes"],
                       "n_cycles": repeats["n_cycles"]}}


def _has_dark(protocol: dict) -> bool:
    return (protocol.get("dark") or {}).get("n_frames", 0) > 0


def _has_repeats(protocol: dict) -> bool:
    repeats = protocol.get("repeats") or {}
    return repeats.get("n_probes", 0) > 0 and repeats.get("n_cycles", 0) > 0


def mode_batch_indices(n_probes: int, n_modes: int, ranges: list, order: list) -> tuple[np.ndarray, np.ndarray]:
    """Return presentation indices and active-mode masks for a batch schedule."""
    if not ranges or n_probes % len(ranges) or sorted(order) != list(range(len(ranges))):
        raise ValueError("Mode batches require equally sized batches and a batch permutation")
    batch_size = n_probes // len(ranges)
    masks = np.zeros((len(ranges), n_modes), dtype=bool)
    for batch, (start, stop) in enumerate(ranges):
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= n_modes:
            raise ValueError("Mode batches must specify nonempty ranges within the mode vector")
        masks[batch, start:stop] = True
    indices = np.arange(n_probes).reshape(len(ranges), batch_size)[order].ravel()
    return indices, np.repeat(masks[order], batch_size, axis=0)


def _probe_stage(name: str, split: dict, pattern: dict, layout: MacropixelLayout) -> dict:
    n_modes, n_probes = pattern["n_modes"], split["n_patterns"]
    levels = _phase_commands(pattern, split, n_probes, split["seed"])
    active = None
    save = {}
    if "mode_batches" in split:
        ranges = split["mode_batches"]
        order = split.get("batch_order", list(range(len(ranges))))
        if layout.mode_origins is None:
            raise ValueError("Mode batches require explicit origins")
        indices, active = mode_batch_indices(n_probes, n_modes, ranges, order)
        levels = levels[indices]
        save.update(active_modes=active, probe_index=indices)
    return {"name": name, "kind": "probes", "n": n_probes, "levels": levels,
            "render": lambda k: layout.render(levels[k], active[k] if active is not None else None),
            "save": {"levels": levels, **save}, "report": {"seed": split["seed"]}}


def _stages(protocol: dict, layout: MacropixelLayout) -> list[dict]:
    """Ordered capture stages: dark, repeat_start, protocol splits, repeat_end."""
    pattern = protocol["pattern"]
    stages = []
    if _has_dark(protocol):
        stages.append(_dark_stage(protocol, layout, "dark"))

    at = protocol["repeats"].get("at", ["start", "end"]) if _has_repeats(protocol) else []
    for where in at:
        if where not in ("start", "end"):
            raise ValueError(f"repeats.at entries must be 'start' or 'end', got {where!r}")
    if "start" in at:
        stages.append(_repeat_stage(protocol, layout, "repeat_start"))
    for name, split in protocol["splits"].items():
        if name.startswith(("dark", "repeat_")):
            raise ValueError(f"Split name {name!r} is reserved")
        stages.append(_probe_stage(name, split, pattern, layout))
    if "end" in at:
        stages.append(_repeat_stage(protocol, layout, "repeat_end"))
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
        else:
            rows = stage["levels"]
            group = "repeat probes" if stage["kind"] == "repeat" else stage["name"]
        active = stage["save"].get("active_modes")
        keys = groups.setdefault(group, set())
        if active is None:
            keys.update(b"full" + row.tobytes() for row in rows)
        else:
            for row, mask in zip(rows, active):
                prefix = b"full" if mask.all() else b"partial" + np.packbits(mask).tobytes()
                keys.add(prefix + row[mask].tobytes())
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = len(groups[a] & groups[b])
            if shared:
                raise ValueError(f"{shared} identical probe(s) in both {a} and {b}")


def _light_check(slm, camera, layout, protocol, dark_frames: np.ndarray) -> dict:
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
    dark_mean = float(dark_frames.mean())
    lit_mean = float(lit.mean())
    threshold = max(float(protocol["dark"].get("min_signal_counts", 3.0)), lit_mean / 2)
    result = {"dark_mean_counts": dark_mean, "lit_mean_counts": lit_mean,
              "required_difference_counts": threshold,
              "passed": lit_mean - dark_mean >= threshold}
    if not result["passed"]:
        raise RuntimeError(
            f"Light check failed: probe frame mean {lit_mean:.1f} counts vs dark {dark_mean:.1f} "
            f"(need +{threshold:.1f}). Either the laser did not go off for the dark frames, or "
            f"it did not come back on, or the beam no longer reaches the camera "
            f"(alignment, pinhole)."
        )
    return result


def _execute(output: Path, metadata: dict, stages: list[dict], slm, camera, layout,
             light_switch, progress: bool, session: int) -> int:
    """Run ``stages`` in order, resuming any that already have a stage report."""
    protocol = metadata["protocol"]
    meta_path = output / "metadata.json"
    warmup = protocol.get("capture", {}).get("warmup_frames", 2)
    every = protocol.get("capture", {}).get("checkpoint_every", DEFAULT_CHECKPOINT_EVERY)
    top = 2 ** camera.bit_depth - 1
    code, error = 0, None

    for stage in stages:
        name = stage["name"]
        report = metadata["splits"].get(name)
        if report is None:
            report = {"kind": stage["kind"], "n_requested": stage["n"], **stage["report"],
                      "started": _now(), "status": "running", "n_completed": 0}
            metadata["splits"][name] = report
            store = StageStore.create(output / name, stage["n"], camera, stage["save"])
        else:
            start = report["n_completed"]
            report.setdefault("resumed", []).append(
                {"session": session, "from_frame": start, "at": _now()})
            report["status"] = "running"
            report.pop("error", None)
            store = StageStore.open(output / name, camera, start)
        metadata["stage_order"].append(name)
        _write_metadata(meta_path, metadata)

        def show(done, total, name=name):
            if progress and (done == total or done % max(1, total // 20) == 0):
                print(f"{name}: {done}/{total}", flush=True)

        def checkpoint(done, report=report):
            report["n_completed"] = done
            report["checkpoint"] = _now()
            _write_metadata(meta_path, metadata)

        light_off = False
        try:
            if stage["kind"] == "dark":
                light_off = True
                light_switch(False)
            capture_split(slm, camera, stage["render"], store.done, stage["n"], warmup, store,
                          session, every, checkpoint, show)
            if stage["kind"] == "dark":
                light_switch(True)
                light_off = False
                report["light_check"] = _light_check(slm, camera, layout, protocol,
                                                     store.view()["frames"])
            report["status"] = "complete"
        except KeyboardInterrupt:
            report["status"], code = "interrupted", 130
        except Exception as exc:  # keep partial data, then stop the run
            report["status"], error = "failed", exc
            report["error"] = f"{type(exc).__name__}: {exc}"
        if light_off and getattr(light_switch, "automatic", False):
            try:  # never leave the laser off after an error or Ctrl+C
                light_switch(True)
            except BaseException as exc:  # report, but keep the original outcome
                report["laser_restore_error"] = f"{type(exc).__name__}: {exc}"
        store.flush()
        done = store.done
        report.update({"n_completed": done, "finished": _now()})
        arrays = store.view()
        if done:
            frames, temps = arrays["frames"], arrays["slm_temperature_c"]
            if np.isfinite(temps).any():
                report["slm_temperature_c_range"] = [float(np.nanmin(temps)),
                                                     float(np.nanmax(temps))]
            report["frame_max"] = int(frames.max())
            report["frame_mean"] = float(frames.mean())
            report["saturated_fraction"] = float((frames >= top).mean())
            if stage["kind"] == "dark":
                report["dark_mean_counts"] = float(frames.mean())
                report["dark_pixel_std_counts_median"] = float(
                    np.median(frames.astype(float).std(axis=0)))
            if stage["kind"] == "repeat":
                report["noise"] = _repeat_noise(frames, stage["save"]["probe_index"][:done])
        del arrays
        store.close()
        _write_metadata(meta_path, metadata)
        if report["status"] != "complete":
            break

    metadata["drift"] = _drift_report(output, metadata)
    metadata["sessions"][session]["finished"] = _now()
    metadata["finished"] = _now()
    _write_metadata(meta_path, metadata)
    if error is not None:
        raise error
    return code


def _drift_report(output: Path, metadata: dict) -> dict:
    """Compare every later complete repeat stage with ``repeat_start``."""
    splits = metadata["splits"]
    if splits.get("repeat_start", {}).get("status") != "complete":
        return {}
    start = load_capture(output, "repeat_start", "raw_intensity")
    drift = {}
    for name, report in splits.items():
        if report["kind"] == "repeat" and name != "repeat_start" and report["status"] == "complete":
            drift[name] = _drift(start, load_capture(output, name, "raw_intensity"))
    return drift


def _light_control(light_switch) -> dict:
    describe = getattr(light_switch, "describe", None)
    if describe is not None:
        return describe()
    return {"mode": "manual" if light_switch is not None else "none"}


def _check_light_switch(stages: list[dict], light_switch) -> None:
    if any(s["kind"] == "dark" for s in stages) and light_switch is None:
        raise ValueError("Protocol asks for dark frames; pass light_switch to block the laser")


def run_capture(hardware: dict, protocol: dict, output: Path, slm, camera,
                sources: dict | None = None, progress: bool = True,
                light_switch=None) -> int:
    """Run every capture stage into a fresh ``output`` directory.

    ``light_switch(on: bool)`` switches the laser off (False) and back on
    (True) around the dark stage (``laser.LaserSwitch`` for the Arduino TTL
    box, or a function that prompts the operator); it is required when the
    protocol asks for dark frames. Returns 0, or 130 after Ctrl+C; re-raises a stage error
    after saving. An unfinished run can be continued with ``resume_capture``.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output {output} already exists; choose a fresh directory")
    layout = layout_for(hardware, protocol)
    if slm.shape != (layout.slm_height, layout.slm_width):
        raise ValueError(f"SLM shape {slm.shape} does not match layout")
    stages = _stages(protocol, layout)
    _check_light_switch(stages, light_switch)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": FORMAT,
        "started": _now(),
        "hardware": hardware,
        "protocol": protocol,
        "layout": layout.describe(),
        "devices": {"slm": slm.describe(), "camera": camera.describe(),
                    "light_control": _light_control(light_switch)},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "platform": platform.platform()},
        "sessions": [{"session": 0, "started": _now(),
                      "sources": {k: str(v) for k, v in (sources or {}).items()}}],
        "stage_order": [],
        "splits": {},
    }
    _write_metadata(output / "metadata.json", metadata)
    return _execute(output, metadata, stages, slm, camera, layout, light_switch, progress, 0)


def unfinished_stages(output: Path) -> list[str]:
    """Names of the protocol stages in ``output`` that are not complete yet."""
    metadata = read_json(Path(output) / "metadata.json")
    layout = layout_for(metadata["hardware"], metadata["protocol"])
    return [s["name"] for s in _stages(metadata["protocol"], layout)
            if metadata["splits"].get(s["name"], {}).get("status") != "complete"]


def resume_capture(output: Path, slm, camera, sources: dict | None = None,
                   progress: bool = True, light_switch=None) -> int:
    """Continue an unfinished capture in ``output`` as a new session.

    Uses the hardware and protocol stored in its metadata. Before continuing,
    takes new dark frames (``dark_s<k>``) and shows the repeat probes again
    (``repeat_s<k>``); metadata ``drift`` then compares them with the first
    session's ``repeat_start``. If the setup changed, do not merge sessions.
    """
    output = Path(output)
    metadata = read_json(output / "metadata.json")
    if metadata.get("format") != FORMAT:
        raise ValueError(f"Cannot resume format {metadata.get('format')!r}; expected {FORMAT}")
    protocol, hardware = metadata["protocol"], metadata["hardware"]
    layout = layout_for(hardware, protocol)
    if slm.shape != (layout.slm_height, layout.slm_width):
        raise ValueError(f"SLM shape {slm.shape} does not match layout")
    splits = metadata["splits"]
    pending = [s for s in _stages(protocol, layout)
               if splits.get(s["name"], {}).get("status") != "complete"]
    if not pending:
        raise ValueError(f"Capture in {output} is already complete")
    if pending[0]["name"] == "dark":
        raise ValueError("The first dark stage never completed; nothing to resume. Start a new run.")

    session = len(metadata["sessions"])
    stages = []
    if _has_dark(protocol):
        stages.append(_dark_stage(protocol, layout, f"dark_s{session}"))
    if splits.get("repeat_start", {}).get("status") == "complete":
        stages.append(_repeat_stage(protocol, layout, f"repeat_s{session}"))
    stages += pending
    _check_light_switch(stages, light_switch)
    metadata["sessions"].append({"session": session, "started": _now(),
                                 "sources": {k: str(v) for k, v in (sources or {}).items()},
                                 "devices": {"slm": slm.describe(), "camera": camera.describe(),
                                             "light_control": _light_control(light_switch)}})
    metadata.pop("finished", None)
    return _execute(output, metadata, stages, slm, camera, layout, light_switch, progress, session)


def load_capture(path: Path, split: str, readout: str | ReadoutSpec = "legacy_notebook") -> dict:
    """Load the completed frames of one stage as solver-ready arrays.

    Returns ``fields`` (n, modes) complex probes (None for dark stages),
    ``signal`` (n, detectors) from the chosen readout, the raw arrays
    (``frames``, ``levels``, ``session``, ...) and metadata.
    """
    path = Path(path)
    spec = PRESETS[readout] if isinstance(readout, str) else readout
    metadata = read_json(path / "metadata.json")
    report = metadata["splits"][split]
    n = report["n_completed"]
    arrays = {}
    for file in sorted((path / split).glob("*.npy")):
        value = np.load(file)
        arrays[file.stem] = value[:n] if file.stem in PER_FRAME else value
    return {
        "fields": levels_to_field(arrays["levels"], arrays.get("active_modes")) if "levels" in arrays else None,
        "signal": detector_signal(arrays["frames"], spec) if n else np.zeros((0, 0)),
        "readout": spec.describe(),
        "status": report["status"],
        "metadata": metadata,
        **arrays,
    }


def check_setup(slm, camera, level: int = 0, output: Path | None = None,
                bias_level: int | None = 128) -> dict:
    """Show a uniform SLM frame, grab one camera frame and report its statistics.

    By default the 0/128 column grating is added (``bias_level``), as in every
    probe, so the light reaches the first diffraction order and passes the
    pinhole. ``bias_level=None`` shows the plain uniform level instead.
    """
    if bias_level is None:
        pattern = np.full(slm.shape, level, dtype=np.uint8)
    else:
        pattern = grating_frame(slm.shape, level, bias_level)
    # In trigger mode every camera frame needs a new SLM write: show the pattern
    # twice, discard the first frame (as the capture warm-up does), keep the second.
    slm.write(pattern)
    camera.grab()
    slm.write(pattern)
    frame = camera.grab()
    top = 2 ** camera.bit_depth - 1
    report = {
        "slm_level": level,
        "grating_bias_level": bias_level,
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
