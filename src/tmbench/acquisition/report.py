"""Quality checks for a capture folder: the smoke-test report.

``capture_report(path)`` reads a finished or partial capture and returns a
list of checks, each PASS / WARN / FAIL / INFO / SKIP with a value and a
one-line explanation. Thresholds are collected in ``THRESHOLDS`` so they are
easy to review; they are starting points to be tuned on real data.

Image statistics use the 0-degree polarization sub-pixels with the mean dark
frame subtracted, so mosaic structure and camera offset do not distort them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .capture import _stages, layout_for, load_capture, read_json
from .readout import polarization_channel

PASS, WARN, FAIL, INFO, SKIP = "PASS", "WARN", "FAIL", "INFO", "SKIP"

THRESHOLDS = {
    # Fraction of saturated pixels in train frames. Pass allows about 2 pixels per
    # 96x96 frame: the first smoke test (2026-12-04) had 0.011 % at shutter 1500.
    "saturation_pass": 2e-4, "saturation_warn": 1e-3,
    # 99.9th percentile of train frames as a fraction of full scale.
    "bright_pass": 0.5, "bright_warn": 0.3,
    # Speckle contrast std/mean (about 1 for fully developed speckle).
    "contrast_pass": 0.7, "contrast_warn": 0.5,
    # Per-pixel signal-to-noise: probe-to-probe variance / repeat noise variance.
    "snr_pass": 10.0, "snr_warn": 3.0,
    # Minimum start-vs-later correlation of each repeat probe's mean frame.
    "drift_pass": 0.95, "drift_warn": 0.90,
    # Consecutive train frames (mean removed) more correlated than this count as stuck.
    "stuck_corr": 0.9,
    # A frame interval this many times the median counts as a gap.
    "gap_factor": 5.0,
}


@dataclass
class Check:
    name: str
    status: str
    value: str
    detail: str


def _channel(frames: np.ndarray, dark_mean: np.ndarray | None) -> np.ndarray:
    images = polarization_channel(frames, "0")
    return images - dark_mean if dark_mean is not None else images


def _graded(value, pass_at, warn_at, higher_is_better=True):
    if higher_is_better:
        return PASS if value >= pass_at else WARN if value >= warn_at else FAIL
    return PASS if value <= pass_at else WARN if value <= warn_at else FAIL


def frame_lag(frames: np.ndarray, probe_index: np.ndarray, max_lag: int = 2) -> dict | None:
    """Find how many probes the camera frames lag behind the SLM.

    Frames of the same true probe are highly correlated, frames of different
    probes are not. For each candidate lag L, frame k is assumed to show probe
    ``probe_index[k - L]``; the lag whose grouping separates same from
    different pairs best is the real one. Needs a non-periodic probe order.
    """
    n = len(frames)
    if n < 6 or len(np.unique(probe_index)) < 2:
        return None
    x = frames.reshape(n, -1).astype(float)
    x -= x.mean(axis=0)
    norms = np.linalg.norm(x, axis=1)
    if (norms == 0).any():
        return None
    x /= norms[:, None]
    corr = x @ x.T
    scores, groupings = {}, {}
    for lag in range(max_lag + 1):
        idx = np.arange(lag, n)
        shown = probe_index[idx - lag]
        same = shown[:, None] == shown[None, :]
        off_diag = ~np.eye(len(idx), dtype=bool)
        sub = corr[np.ix_(idx, idx)]
        if not (same & off_diag).any() or not (~same).any():
            continue
        scores[lag] = float(sub[same & off_diag].mean() - sub[~same].mean())
        groupings[lag] = shown
    if not scores:
        return None
    best = max(scores, key=scores.get)
    # A periodic order groups frames identically for every lag: undecidable.
    periodic = len(groupings) > 1 and all(
        np.array_equal(groupings[0][lag:] == groupings[0][lag:, None],
                       groupings[lag] == groupings[lag][:, None])
        for lag in groupings if lag)
    return {"lag": best, "scores": scores, "periodic_order": bool(periodic)}


def repeat_noise_var(images: np.ndarray, probe_index: np.ndarray) -> np.ndarray | None:
    """Per-pixel noise variance pooled over repeats of each fixed probe."""
    residuals = [images[probe_index == p] - images[probe_index == p].mean(axis=0)
                 for p in np.unique(probe_index) if (probe_index == p).sum() >= 2]
    if not residuals:
        return None
    counts = [len(r) for r in residuals]
    return sum((r ** 2).sum(axis=0) for r in residuals) / (sum(counts) - len(counts))


def capture_diagnostics(path: Path) -> dict:
    """Arrays behind the report's numbers, for plotting (e.g. in the smoke-test notebook).

    Image maps use the 0-degree channel with the dark mean subtracted, except
    ``saturation_map`` and ``example_frame``, which are raw camera pixels.
    Missing stages give None.
    """
    path = Path(path)
    meta = read_json(path / "metadata.json")
    splits = meta["splits"]
    top = 2 ** meta["devices"]["camera"]["bit_depth"] - 1

    def stage(name):
        if splits.get(name, {}).get("n_completed", 0) == 0:
            return None
        return load_capture(path, name, "raw_intensity")

    out = {"top": top, "shutter": meta["hardware"]["camera"]["shutter"],
           "drift": meta.get("drift") or {}}
    dark = stage("dark")
    dark_mean = polarization_channel(dark["frames"], "0").mean(axis=0) if dark else None
    out["dark_frame_means"] = dark["frames"].reshape(len(dark["frames"]), -1).mean(axis=1)         if dark else None

    train = stage("train")
    if train is not None:
        frames = train["frames"]
        out["example_frame"] = frames[len(frames) // 2]
        out["saturation_map"] = (frames >= top).mean(axis=0)
        out["histogram_values"] = frames.ravel()
        out["frame_means"] = frames.reshape(len(frames), -1).mean(axis=1)
        out["frame_interval_ms"] = np.diff(train["timestamp_unix"]) * 1000
        images = _channel(frames, dark_mean)
        out["signal_var"] = images.var(axis=0)
        out["mean_map"] = images.mean(axis=0)

    start = stage("repeat_start")
    if start is not None:
        rep = _channel(start["frames"], dark_mean)
        idx = start["probe_index"]
        out["noise_var"] = repeat_noise_var(rep, idx)
        out["repeat_means"] = np.stack([rep[idx == p].mean(axis=0) for p in np.unique(idx)])
        out["repeat_stds"] = np.stack([rep[idx == p].std(axis=0, ddof=1)
                                       for p in np.unique(idx) if (idx == p).sum() >= 2])
        out["lag"] = frame_lag(start["frames"], idx)
        if train is not None and out["noise_var"] is not None:
            out["snr_map"] = ((out["signal_var"] - out["noise_var"])
                              / np.maximum(out["noise_var"], 1e-12))
    return out


def planned_frames(protocol: dict, hardware: dict) -> int:
    """Frames a protocol grabs, including warm-ups and the light check."""
    stages = _stages(protocol, layout_for(hardware, protocol))
    warmup = protocol.get("capture", {}).get("warmup_frames", 2)
    total = sum(s["n"] + min(warmup, s["n"]) for s in stages)
    return total + (2 if any(s["kind"] == "dark" for s in stages) else 0)


def capture_report(path: Path, full_protocol: dict | None = None) -> dict:
    """Run every check on the capture in ``path``."""
    path = Path(path)
    meta = read_json(path / "metadata.json")
    splits = meta["splits"]
    top = 2 ** meta["devices"]["camera"]["bit_depth"] - 1
    t = THRESHOLDS
    checks: list[Check] = []

    def add(name, status, value, detail):
        checks.append(Check(name, status, value, detail))

    def stage(name):
        if splits.get(name, {}).get("n_completed", 0) == 0:
            return None
        return load_capture(path, name, "raw_intensity")

    # Stage status
    bad = {n: r["status"] for n, r in splits.items() if r["status"] != "complete"}
    add("Stages complete", FAIL if bad else PASS,
        f"{len(splits) - len(bad)}/{len(splits)}",
        "all stages finished" if not bad else
        "not complete: " + ", ".join(f"{n} ({s})" for n, s in bad.items()))

    # Dark frames and light check
    dark = stage("dark")
    dark_mean = None
    if dark is None:
        add("Dark frames", SKIP, "-", "no dark stage in this capture")
    else:
        dark_mean = polarization_channel(dark["frames"], "0").mean(axis=0)
        add("Dark level", INFO, f"{dark['frames'].mean():.1f} counts",
            f"camera offset; per-pixel noise {splits['dark'].get('dark_pixel_std_counts_median', 0):.2f} counts")
        lc = splits["dark"].get("light_check")
        if lc is None:
            add("Light check", FAIL, "-", splits["dark"].get("error", "light check did not run"))
        else:
            add("Light check", PASS if lc["passed"] else FAIL,
                f"lit {lc['lit_mean_counts']:.1f} vs dark {lc['dark_mean_counts']:.1f}",
                "laser was blocked for dark frames and unblocked after")

    train = stage("train")
    if train is None:
        add("Train frames", SKIP, "-", "no train frames; most image checks need them")
    else:
        frames = train["frames"]
        sat = float((frames >= top).mean())
        add("Saturation", _graded(sat, t["saturation_pass"], t["saturation_warn"], False),
            f"{sat:.4%}", f"pixels at {top} lose their true value; lower --shutter if high")
        p999 = float(np.percentile(frames, 99.9)) / top
        status = _graded(p999, t["bright_pass"], t["bright_warn"])
        if p999 >= 0.98:
            status, detail = WARN, "brightest pixels hit the top of the range: see Saturation"
        elif status == PASS:
            detail = "good exposure uses most of the range"
        else:
            detail = "too dark: raise --shutter"
        add("Brightness", status, f"{p999:.0%} of full scale (99.9th pct)", detail)
        images = _channel(frames, dark_mean)
        flat = images.reshape(len(images), -1)
        contrast = float(np.median(flat.std(axis=1) / np.maximum(flat.mean(axis=1), 1e-9)))
        add("Speckle contrast", _graded(contrast, t["contrast_pass"], t["contrast_warn"]),
            f"{contrast:.2f}", "about 1 = fully developed speckle; low suggests unmodulated "
            "light or speckle grains smaller than a pixel")

        # Very small bases can produce similar speckle for distinct adjacent probes.
        if len(flat) > 2:
            x = flat - flat.mean(axis=0)
            norms = np.linalg.norm(x, axis=1)
            x = x / np.where(norms == 0, 1, norms)[:, None]
            consecutive = np.sum(x[1:] * x[:-1], axis=1)
            stuck = int((consecutive > t["stuck_corr"]).sum())
            small_basis = train["fields"] is not None and train["fields"].shape[1] <= 4
            if small_basis:
                identical = int(np.all(frames[1:] == frames[:-1], axis=(1, 2)).sum())
                add("Stuck frames", FAIL if identical else WARN if stuck else PASS,
                    f"{identical} identical, {stuck} highly correlated",
                    "Distinct probes in a small basis can give similar frames. Check repeat-probe alignment.")
            else:
                add("Stuck frames", FAIL if stuck else PASS,
                    f"{stuck} (median neighbour corr {np.median(consecutive):.2f})",
                    "consecutive frames of different probes should be unrelated")

        # Timing
        ts = train["timestamp_unix"]
        if len(ts) > 2:
            dt_ = np.diff(ts)
            per_frame = float(np.median(dt_))
            gaps = int((dt_ > t["gap_factor"] * per_frame).sum())
            add("Frame interval", WARN if gaps else INFO,
                f"{per_frame * 1000:.1f} ms/frame ({1 / per_frame:.1f} fps)",
                f"{gaps} gap(s) longer than {t['gap_factor']:g}x median" if gaps else "no gaps")
            if full_protocol is not None:
                n_full = planned_frames(full_protocol, meta["hardware"])
                add("Full-run estimate", INFO, f"{n_full * per_frame / 60:.1f} min",
                    f"{n_full} frames for {full_protocol.get('protocol_id', 'full protocol')} "
                    "(excluding operator prompts)")
        temps = train["slm_temperature_c"]
        if np.isfinite(temps).any():
            add("SLM temperature", INFO, f"{np.nanmin(temps):.2f}-{np.nanmax(temps):.2f} C",
                "range during train")

    # Repeats: noise, SNR, alignment, drift
    start = stage("repeat_start")
    if start is None:
        add("Repeat probes", SKIP, "-", "no repeat_start stage")
    else:
        rep = _channel(start["frames"], dark_mean)
        idx = start["probe_index"]
        noise_var = repeat_noise_var(rep, idx)
        if noise_var is not None:
            noise_std = float(np.median(np.sqrt(noise_var)))
            add("Repeat noise", INFO, f"{noise_std:.2f} counts (median pixel std)",
                "spread of the same probe shown again")
            if train is not None:
                signal_var = _channel(train["frames"], dark_mean).var(axis=0)
                ratio = (signal_var - noise_var) / np.maximum(noise_var, 1e-12)
                snr = float(np.median(ratio))
                if np.median(noise_var) < 1e-6:
                    add("Signal-to-noise", PASS, "no measurable noise",
                        "repeats are identical to within a count")
                else:
                    add("Signal-to-noise", _graded(snr, t["snr_pass"], t["snr_warn"]),
                        f"{snr:.1f} (median pixel)",
                        "probe-to-probe variance / repeat noise variance")
        lag = frame_lag(start["frames"], idx)
        if lag is None:
            add("Frame/probe alignment", SKIP, "-", "too few repeat frames to test")
        elif lag["periodic_order"]:
            add("Frame/probe alignment", WARN, "undecidable",
                "repeat order is periodic (older capture); a lag cannot be detected")
        else:
            add("Frame/probe alignment", PASS if lag["lag"] == 0 else FAIL,
                f"lag {lag['lag']}",
                "camera frames match the probe just written" if lag["lag"] == 0 else
                f"camera frames show the probe from {lag['lag']} step(s) earlier: "
                "check trigger and delay")

    drift = meta.get("drift") or {}
    if not drift:
        add("Drift", SKIP, "-", "needs complete repeat_start and a later repeat stage")
    for name, d in drift.items():
        if d is None:
            continue
        add(f"Drift ({name})", _graded(d["min_correlation"], t["drift_pass"], t["drift_warn"]),
            f"min corr {d['min_correlation']:.3f} over {d['elapsed_s'] / 60:.1f} min",
            "repeat probes still look like at the start; low means the setup changed")

    summary = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL, INFO, SKIP)}
    return {"capture": str(path), "thresholds": THRESHOLDS, "summary": summary,
            "checks": [asdict(c) for c in checks]}


def print_report(report: dict) -> None:
    marks = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", INFO: "info", SKIP: "skip"}
    rows = report["checks"]
    w_name = max(len(c["name"]) for c in rows)
    w_value = max(len(c["value"]) for c in rows)
    print(f"Capture report: {report['capture']}\n")
    for c in rows:
        print(f"  [{marks[c['status']]}] {c['name']:<{w_name}}  {c['value']:<{w_value}}  {c['detail']}")
    s = report["summary"]
    print(f"\n  {s[PASS]} pass, {s[WARN]} warn, {s[FAIL]} fail")


def write_report(report: dict, path: Path) -> Path:
    out = Path(path) / "report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out
