"""Run, pause, and resume the all-pixel benchmark across saved simulation layouts."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time

from run_lab_benchmark import CHECKPOINT_DB, MATCHED, METHODS, checkpoint_count, file_hash, read_json
from tmbench.fit import write_json


PAUSE = "pause.requested"


@contextmanager
def controller_lock(output):
    """The OS releases the lock if the coordinator exits."""
    with (output / "controller.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"A coordinator is already running for {output}") from error
        yield


def completed(output, conditions):
    return [name for name in conditions if (output / "layouts" / name / "summary.json").is_file()]


def run(args):
    output = args.output.resolve()
    archive = args.capture_run.resolve()
    manifest_path = archive / "summary.json"
    manifest = read_json(manifest_path)
    inputs = {row["condition"]: row["camera_archive"] for row in manifest["trials"]}
    if len(inputs) != len(manifest["trials"]) or "lab_grid" not in inputs:
        raise ValueError("Use one simulated camera capture per spatial layout, including lab_grid")
    names = ["lab_grid", *[name for name in inputs if name != "lab_grid"]]
    expected = manifest["camera_shape"][0] * manifest["camera_shape"][1] * (len(METHODS) + len(MATCHED))
    config = dict(capture_run=str(archive), capture_sha256=file_hash([manifest_path]),
                  conditions=names, camera_shape=manifest["camera_shape"], fits_per_layout=expected,
                  workers=args.workers, methods=list(METHODS), matched_methods=list(MATCHED))
    output.mkdir(parents=True, exist_ok=True)
    with controller_lock(output):
        plan = output / "sweep.json"
        if plan.exists():
            if read_json(plan) != config:
                raise ValueError("The capture set or benchmark parameters changed. Use a new output directory.")
        else:
            write_json(plan, config)
        marker = output / PAUSE
        if args.resume:
            marker.unlink(missing_ok=True)
        done = completed(output, names)
        runner = Path(__file__).with_name("run_lab_benchmark.py")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        state_path = output / "status.json"
        print(f"Sweep has {len(done)}/{len(names)} layouts done, {expected:,} fits per layout.", flush=True)
        for name in names:
            if name in done or marker.exists():
                continue
            layout_output = output / "layouts" / name
            write_json(state_path, dict(state="running", layout=name, completed_layouts=len(done),
                                        total_layouts=len(names), layout_started_unix=time.time()))
            print(f"Layout {len(done) + 1}/{len(names)}: {name}", flush=True)
            try:
                subprocess.run([sys.executable, "-u", str(runner), "--capture", str(archive / inputs[name]),
                                "--output", str(layout_output), "--workers", str(args.workers),
                                "--detectors", "full", "--adc-bits", str(manifest["settings"]["adc_bits"]),
                                "--sqlite-checkpoints", "--compact", "--pause-file", str(marker)],
                               env=env, check=True)
            except (subprocess.CalledProcessError, KeyboardInterrupt):
                write_json(state_path, dict(state="interrupted", layout=name, completed_layouts=len(done),
                                            total_layouts=len(names)))
                raise
            if (layout_output / "summary.json").is_file():
                done.append(name)
            elif not marker.exists():
                raise RuntimeError(f"Layout {name} exited without a report or a pause request")
        pending = next((name for name in names if name not in done), None)
        state = "paused" if pending else "complete"
        write_json(state_path, dict(state=state, layout=pending, completed_layouts=len(done),
                                    total_layouts=len(names)))
        print(f"Sweep {state}: {len(done)}/{len(names)} layouts complete.", flush=True)


def status(output):
    config = read_json(output / "sweep.json")
    done = completed(output, config["conditions"])
    active = next((name for name in config["conditions"] if name not in done), None)
    state_path = output / "status.json"
    state = read_json(state_path)["state"] if state_path.exists() else "starting"
    current = output / "layouts" / active if active else None
    fit_count = checkpoint_count(current, True) if current and (current / CHECKPOINT_DB).is_file() else 0
    result = dict(state=state, pause_requested=(output / PAUSE).exists(), completed_layouts=len(done),
                  total_layouts=len(config["conditions"]), current_layout=active,
                  current_layout_completed_fits=fit_count, fits_per_layout=config["fits_per_layout"])
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run", help="Benchmark every layout, with the original lab grid first")
    start.add_argument("--capture-run", type=Path, required=True)
    start.add_argument("--workers", type=int, default=16)
    start.add_argument("--resume", action="store_true", help="Clear the pause marker and continue")
    pause = commands.add_parser("pause", help="Finish the active fits and pause")
    inspect = commands.add_parser("status", help="Show the completed layout and fit counts")
    for command in (start, pause, inspect):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.workers < 1:
            parser.error("Use a positive worker count")
        run(args)
    elif args.command == "pause":
        if not (args.output / "sweep.json").is_file():
            parser.error("Choose the output directory of an existing sweep")
        (args.output / PAUSE).touch()
        print("Pause requested. In-flight fits may finish and checkpoint.", flush=True)
    else:
        status(args.output)


if __name__ == "__main__":
    main()
