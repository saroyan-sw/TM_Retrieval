"""Run project checks from the command line."""

import argparse
import json
import os
from pathlib import Path

DEFAULT_MANIFEST = Path("data/manifests/rice_phase_slm_40x40.json")
DEFAULT_DATA_DIR = Path("data/raw/phase_slm_40x40")
DEFAULT_HARDWARE = Path("configs/hardware/meadowlark870_alkeria.json")
DEFAULT_PROTOCOL = Path("configs/acquisition/random_phase_64.json")


def check_files(manifest_path: Path, data_dir: Path) -> int:
    """Report missing or empty calibration files listed in the manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    any_problem = False
    for split, pair in manifest["calibration_pairs"].items():
        for role, filename in pair.items():
            path = data_dir / filename
            if not path.is_file():
                print(f"{split} {role}: missing {path}")
                any_problem = True
                continue
            size = path.stat().st_size
            if size == 0:
                print(f"{split} {role}: empty {path}")
                any_problem = True
                continue
            print(f"{split} {role}: {path} ({size:,} bytes)")
    return int(any_problem)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tmbench")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser('fit-prvamp', help='Fit fixed detector rows using training measurements only')
    fit.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    fit.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    fit.add_argument('--split-policy', type=Path, default=Path('configs/public/rice_phase_slm_40x40.json'))
    fit.add_argument('--config', type=Path, default=Path('configs/public/prvamp_i02.json'))
    fit.add_argument('--output', type=Path, default=Path('runs/prvamp_i02'))
    check = commands.add_parser("check-files", help="Check that calibration files are present")
    inspect = commands.add_parser(
        "inspect-data", help="Load Rice calibration pairs and write an inspection report"
    )
    for command in (check, inspect):
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    inspect.add_argument(
        "--split-policy", type=Path, default=Path("configs/public/rice_phase_slm_40x40.json")
    )
    inspect.add_argument(
        "--report", type=Path, default=Path("runs/rice_phase_slm_40x40/inspection.json")
    )
    acquire = commands.add_parser(
        "acquire", help="Capture calibration probes on the lab SLM + camera setup"
    )
    acquire_check = commands.add_parser(
        "acquire-check", help="Open the lab setup, show one uniform SLM frame and grab one camera frame"
    )
    for command in (acquire, acquire_check):
        command.add_argument("--hardware", type=Path, default=DEFAULT_HARDWARE)
        command.add_argument("--shutter", type=int, help="Override the camera shutter")
        command.add_argument("--simulate", action="store_true",
                             help="Use simulated devices (no hardware needed)")
        command.add_argument("--manual-laser", action="store_true",
                             help="Do not use the Arduino laser switch; prompt the operator "
                                  "to block/unblock the beam instead")
    acquire.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    target = acquire.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="Fresh directory for a new capture")
    target.add_argument("--resume", type=Path,
                        help="Continue an unfinished capture in this directory, with its stored "
                             "hardware and protocol configs")
    acquire_check.add_argument("--level", type=int, default=0, help="Uniform SLM level 0-255")
    acquire_check.add_argument("--output", type=Path, help="Optional .npz for the grabbed frame")
    acquire_check.add_argument("--no-grating", action="store_true",
                               help="Show the plain uniform level, without the 0/128 grating "
                                    "(its light stays in the zeroth order, blocked by the pinhole)")
    acquire_check.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL,
                               help="Protocol whose pattern.bias_level sets the grating level")
    laser = commands.add_parser("laser", help="Switch the laser on or off (Arduino TTL box)")
    laser.add_argument("state", choices=["on", "off"])
    laser.add_argument("--hardware", type=Path, default=DEFAULT_HARDWARE)
    report = commands.add_parser(
        "smoke-report", help="Check the quality of a capture folder (smoke test or full run)"
    )
    report.add_argument("capture", type=Path, help="Capture output directory")
    report.add_argument("--full-protocol", type=Path, default=DEFAULT_PROTOCOL,
                        help="Protocol used to estimate the full-run duration")
    args = parser.parse_args()

    if args.command in ("acquire", "acquire-check"):
        return acquire_command(args)
    if args.command == "laser":
        from tmbench.acquisition.capture import read_json
        from tmbench.acquisition.laser import open_laser
        hardware = read_json(args.hardware)
        if not hardware.get("laser"):
            print(f"{args.hardware} has no 'laser' section")
            return 2
        with open_laser(hardware, switch_on=False) as device:
            getattr(device, args.state)()
            print(f"Laser {args.state.upper()} ({device.port})")
        return 0
    if args.command == "smoke-report":
        from tmbench.acquisition.capture import read_json
        from tmbench.acquisition.report import capture_report, print_report, write_report
        result = capture_report(args.capture, read_json(args.full_protocol))
        print_report(result)
        print(f"  Saved {write_report(result, args.capture)}")
        return 1 if result["summary"]["FAIL"] else 0

    try:
        if args.command == 'fit-prvamp':
            for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ.setdefault(key, '4')
            from tmbench.fit import run
            return run(args.manifest, args.data_dir, args.split_policy, args.config, args.output)
        if args.command == "check-files":
            return check_files(args.manifest, args.data_dir)
        if check_files(args.manifest, args.data_dir):
            return 1
        return inspect_data(args.manifest, args.data_dir, args.split_policy, args.report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, MemoryError) as error:
        detail = str(error) or type(error).__name__
        parser.exit(2, f"Error reading calibration data: {detail}\n")


def acquire_command(args) -> int:
    """Run ``acquire`` or ``acquire-check``; devices are always closed afterwards."""
    from tmbench.acquisition.capture import (
        check_setup, layout_for, open_devices, read_json, resume_capture, run_capture,
        unfinished_stages,
    )
    from tmbench.acquisition.laser import LaserSwitch, open_laser

    resume = getattr(args, "resume", None)
    if resume is not None:
        if args.shutter is not None:
            print("--shutter cannot change when resuming; the stored camera settings are used")
            return 2
        stored = read_json(resume / "metadata.json")
        if not unfinished_stages(resume):
            print(f"Capture in {resume} is already complete; nothing to resume")
            return 0
        hardware, protocol = stored["hardware"], stored["protocol"]
        if not hardware.get("laser") and read_json(args.hardware).get("laser"):
            # Runs captured before the laser switch existed: use the current one.
            hardware = {**hardware, "laser": read_json(args.hardware)["laser"]}
        print(f"Resuming {resume} with its stored hardware and protocol configs")
    else:
        hardware = read_json(args.hardware)
        if args.shutter is not None:
            hardware["camera"]["shutter"] = args.shutter
        if args.command == "acquire":
            protocol = read_json(args.protocol)
            if args.output.exists() and any(args.output.iterdir()):
                print(f"Output {args.output} already exists; choose a fresh directory "
                      f"or continue it with --resume")
                return 2
        else:
            protocol = {"pattern": {"n_modes": 1, "max_level": 256, "gap_pixels": 0}}
    layout = layout_for(hardware, protocol)
    slm, camera = open_devices(hardware, layout, simulate=args.simulate)
    laser = None
    try:
        if not args.manual_laser:
            # Switches the laser on (and waits for it to settle) before anything is grabbed.
            laser = open_laser(hardware, camera, simulate=args.simulate)
            if laser is not None:
                print(f"Laser ON via {laser.port}", flush=True)
        if args.command == "acquire-check":
            bias = None if args.no_grating else                 read_json(args.protocol)["pattern"].get("bias_level", 128)
            report = check_setup(slm, camera, level=args.level, output=args.output,
                                 bias_level=bias)
            print(json.dumps({k: v for k, v in report.items() if k != "devices"}, indent=2))
            return 0
        if resume is not None:
            sources = {"resumed": resume, "simulated": args.simulate}
        else:
            sources = {"hardware": args.hardware, "protocol": args.protocol,
                       "simulated": args.simulate}

        def prompt_switch(on: bool) -> None:
            if args.simulate:
                camera.light = on
                print("Simulated laser " + ("unblocked" if on else "blocked"), flush=True)
            elif on:
                input("Dark frames done. UNBLOCK the laser, then press Enter... ")
            else:
                input("Dark frames next. BLOCK the laser beam (leave camera, crop and "
                      "shutter unchanged), then press Enter... ")

        light_switch = LaserSwitch(laser) if laser is not None else prompt_switch
        target = resume or args.output
        hint = f"Continue later with: python -m tmbench acquire --resume {target}"
        try:
            if resume is not None:
                code = resume_capture(resume, slm, camera, sources=sources,
                                      light_switch=light_switch)
            else:
                code = run_capture(hardware, protocol, args.output, slm, camera,
                                   sources=sources, light_switch=light_switch)
        except Exception:
            print(f"Capture stopped with an error (frames so far are saved). {hint}")
            raise
        print(f"Capture written to {target}" if code == 0 else f"Capture stopped. {hint}")
        return code
    finally:
        if laser is not None:
            laser.close()  # the laser stays on
        camera.close()
        slm.close()


def inspect_data(manifest_path: Path, data_dir: Path, policy_path: Path, report_path: Path) -> int:
    """Verify the calibration pairs and save provenance and source indices."""
    from tmbench.adapters.rice_phase import load

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    report = load(data_dir, manifest, policy).report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Pairing: {report['pairing_check']}")
    for name, split in report["splits"].items():
        print(
            f"{name}: X {tuple(split['pattern_shape'])}, "
            f"I {tuple(split['intensity_shape'])}, "
            f"{split['valid_observations']:,} valid observations"
        )
    print(f"Training rows excluded for test overlap: {len(report['training_rows_excluded_for_test_overlap'])}")
    print(f"Inspection report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
