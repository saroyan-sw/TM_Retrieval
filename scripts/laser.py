"""Switch the laser on/off through the Arduino TTL box (BNC on pin 8).

The Arduino firmware listens at 9600 baud and sets pin 8 HIGH on b'1'
and LOW on b'0'.

Usage:
    python scripts/laser.py on
    python scripts/laser.py off
    python scripts/laser.py            # interactive: type on / off / q
    python scripts/laser.py --port COM3 on

From Python / a notebook:
    from laser import Laser
    with Laser() as las:
        las.on()
        ...
        las.off()
"""

from __future__ import annotations

import argparse
import time

import serial
from serial.tools import list_ports

BAUD = 9600
# The CH340 USB-serial chip on Arduino clones (VID 0x1A86, PID 0x7523).
CH340_VID_PID = (0x1A86, 0x7523)
# Opening the port pulses DTR, which resets the Arduino; its bootloader
# needs a moment before the sketch can read serial input.
BOOT_DELAY_S = 2.0


def find_port() -> str:
    """Return the COM port of the Arduino (the CH340 device, else any Arduino)."""
    ports = list(list_ports.comports())
    for p in ports:
        if (p.vid, p.pid) == CH340_VID_PID:
            return p.device
    for p in ports:
        if "arduino" in (p.description or "").lower():
            return p.device
    found = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    raise RuntimeError(f"No Arduino serial port found. Ports present: {found}")


class Laser:
    def __init__(self, port: str | None = None, baud: int = BAUD):
        self.port = port or find_port()
        self.ser = serial.Serial(self.port, baud, timeout=1)
        time.sleep(BOOT_DELAY_S)
        self.ser.reset_input_buffer()

    def _send(self, cmd: bytes) -> None:
        self.ser.write(cmd)
        self.ser.flush()

    def on(self) -> None:
        self._send(b"1")

    def off(self) -> None:
        self._send(b"0")

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()

    def __enter__(self) -> "Laser":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("state", nargs="?", choices=["on", "off"],
                    help="omit for interactive mode")
    ap.add_argument("--port", help="e.g. COM3 (auto-detected if omitted)")
    args = ap.parse_args()

    with Laser(args.port) as las:
        print(f"Connected to {las.port}")
        if args.state:
            getattr(las, args.state)()
            print(f"Laser {args.state.upper()}")
            return

        print("Type 'on', 'off' or 'q' to quit (laser is switched off on quit).")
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
        finally:
            las.off()
            print("Laser OFF")


if __name__ == "__main__":
    main()
