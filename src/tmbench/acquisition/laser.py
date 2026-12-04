"""Laser on/off through the Arduino TTL box (BNC on pin 8), for dark frames.

The Arduino firmware listens at 9600 baud and sets pin 8 HIGH (laser on) on
b'1' and LOW (laser off) on b'0'. It sets the pin LOW at boot.

Opening a serial port normally pulses DTR, which resets the Arduino, so the
laser would go off. The port is therefore opened with DTR and RTS held low,
and the laser is switched on explicitly afterwards (``open_laser``). If the
board resets anyway, the laser is off only for the boot delay plus the
``settle_on_s`` wait.

Hardware config section::

    "laser": {"driver": "arduino_ttl", "port": null, "baud": 9600,
              "boot_delay_s": 2.0, "settle_off_s": 1.0, "settle_on_s": 5.0}

``port: null`` finds the CH340 (Arduino clone) port automatically.
``settle_off_s`` / ``settle_on_s`` are waits after switching, before frames
are grabbed: the laser output takes a moment to stop and to recover.
"""

from __future__ import annotations

import time

BAUD = 9600
# The CH340 USB-serial chip on Arduino clones (VID 0x1A86, PID 0x7523).
CH340_VID_PID = (0x1A86, 0x7523)
DEFAULTS = {"driver": "arduino_ttl", "port": None, "baud": BAUD, "boot_delay_s": 2.0,
            "settle_off_s": 1.0, "settle_on_s": 5.0}


def find_port() -> str:
    """Return the COM port of the Arduino (the CH340 device, else any Arduino)."""
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:
        if (p.vid, p.pid) == CH340_VID_PID:
            return p.device
    for p in ports:
        if "arduino" in (p.description or "").lower():
            return p.device
    found = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    raise RuntimeError(f"No Arduino serial port found. Ports present: {found}")


class ArduinoLaser:
    """Laser TTL control. ``on()`` / ``off()`` switch it; ``is_on`` is the last command sent."""

    def __init__(self, config: dict | None = None):
        import serial

        self.config = {**DEFAULTS, **(config or {})}
        self.port = self.config["port"] or find_port()
        self.ser = serial.Serial()
        self.ser.port = self.port
        self.ser.baudrate = self.config["baud"]
        self.ser.timeout = 1
        # Hold DTR/RTS low before opening so the Arduino is (usually) not reset.
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        # If it did reset, the bootloader ignores commands for a moment.
        time.sleep(self.config["boot_delay_s"])
        self.ser.reset_input_buffer()
        self.is_on: bool | None = None  # unknown until the first command

    def _send(self, cmd: bytes) -> None:
        self.ser.write(cmd)
        self.ser.flush()

    def on(self) -> None:
        self._send(b"1")
        self.is_on = True

    def off(self) -> None:
        self._send(b"0")
        self.is_on = False

    def describe(self) -> dict:
        return {"device": "arduino_ttl", "port": self.port, **{
            k: self.config[k] for k in ("baud", "settle_off_s", "settle_on_s")}}

    def close(self) -> None:
        """Close the port. The laser keeps its last state (the board is not reset)."""
        if self.ser.is_open:
            self.ser.close()

    def __enter__(self) -> "ArduinoLaser":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class LaserSwitch:
    """``light_switch`` for capture runs: switches the laser and waits for it to settle.

    ``automatic`` tells the capture code it may switch the laser back on by
    itself after an error or Ctrl+C during the dark frames.
    """

    automatic = True

    def __init__(self, laser, settle_off_s: float | None = None,
                 settle_on_s: float | None = None, verbose: bool = True):
        config = getattr(laser, "config", {})
        self.laser = laser
        self.settle_off_s = config.get("settle_off_s", 1.0) if settle_off_s is None else settle_off_s
        self.settle_on_s = config.get("settle_on_s", 5.0) if settle_on_s is None else settle_on_s
        self.verbose = verbose

    def __call__(self, on: bool) -> None:
        if on:
            self.laser.on()
        else:
            self.laser.off()
        wait = self.settle_on_s if on else self.settle_off_s
        if self.verbose:
            print(f"Laser {'ON' if on else 'OFF'} (waiting {wait:g} s)", flush=True)
        time.sleep(wait)

    def describe(self) -> dict:
        return {"mode": "automatic", "settle_off_s": self.settle_off_s,
                "settle_on_s": self.settle_on_s, **self.laser.describe()}


def open_laser(hardware: dict, camera=None, simulate: bool = False, switch_on: bool = True):
    """Open the laser from the hardware config's ``laser`` section, or return None if absent.

    With ``switch_on`` the laser is switched on and given ``settle_on_s`` to
    settle, so it is on whatever state the board was left in.
    """
    config = hardware.get("laser")
    if not config:
        return None
    if simulate:
        from .simulate import SimulatedLaser
        laser = SimulatedLaser(camera, {**DEFAULTS, **config, "settle_off_s": 0.0,
                                        "settle_on_s": 0.0, "boot_delay_s": 0.0})
    elif config.get("driver", "arduino_ttl") == "arduino_ttl":
        laser = ArduinoLaser(config)
    else:
        raise ValueError(f"Unknown laser driver {config.get('driver')!r}")
    if switch_on:
        laser.on()
        time.sleep(laser.config["settle_on_s"])
    return laser
