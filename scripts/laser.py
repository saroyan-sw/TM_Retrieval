"""Switch the laser on/off through the Arduino TTL box (BNC on pin 8).

Same driver as the capture code (``tmbench.acquisition.laser``): the port is
opened without resetting the Arduino, so the laser keeps its state.
``python -m tmbench laser on|off`` does the same for a single command.

Usage:
    python scripts/laser.py on
    python scripts/laser.py off
    python scripts/laser.py            # interactive: type on / off / q
    python scripts/laser.py --port COM3 on
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmbench.acquisition.laser import ArduinoLaser  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("state", nargs="?", choices=["on", "off"],
                    help="omit for interactive mode")
    ap.add_argument("--port", help="e.g. COM3 (auto-detected if omitted)")
    args = ap.parse_args()

    with ArduinoLaser({"port": args.port}) as las:
        print(f"Connected to {las.port}")
        if args.state:
            getattr(las, args.state)()
            print(f"Laser {args.state.upper()}")
            return

        print("Type 'on', 'off' or 'q' to quit (the laser keeps its last state).")
        try:
            while True:
                cmd = input("> ").strip().lower()
                if cmd in ("on", "1"):
                    las.on(); print("Laser ON")
                elif cmd in ("off", "0"):
                    las.off(); print("Laser OFF")
                elif cmd in ("q", "quit", "exit"):
                    break
                elif cmd:
                    print("Unknown command")
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
