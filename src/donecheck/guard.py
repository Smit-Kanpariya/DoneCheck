"""Keep long local jobs inside the heat, power and disk limits (FINISH_PLAN.md, section 4 and decision 5).

The heat level comes from the runner's `heat-level` script (the larger of the macOS thermal state and the
chip and battery sensors): 0 normal, 1 warm (rest), 2 hot (stop everything). A job calls Pace.tick() between
small units of work. It rests after `work_minutes` of work, or early when the level reaches 1, and it raises
Stop on level 2, on battery power, below `min_free_gb` of free disk, when the heat check itself fails,
or when the stop file exists (the way to stop a job between steps).
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

HEAT_LEVEL = Path(os.environ.get("DONECHECK_HEAT_LEVEL",
                                 Path.home() / "Documents/DoneCheck/.donecheck-loop/runner/heat-level"))
BROKEN = 9  # a failed heat check counts as hot


class Stop(RuntimeError):
    """A limit was reached; the job must stop and can be resumed later."""


def heat_level() -> int:
    """The current heat level, or BROKEN when the check cannot be read."""
    try:
        out = subprocess.run([str(HEAT_LEVEL), "9"], capture_output=True, text=True, timeout=60)
        return int(out.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return BROKEN


def on_ac() -> bool:
    try:
        return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False


def free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 1e9


class Pace:
    def __init__(self, work_minutes: float = 5, rest_minutes: float = 5, min_free_gb: float = 10,
                 log: str | Path | None = None, check_every_s: float = 30, sleep=time.sleep, clock=time.monotonic,
                 level=heat_level, ac=on_ac, disk=free_gb, stop_file: str | Path | None = None):
        self.work, self.rest, self.min_free = work_minutes * 60, rest_minutes * 60, min_free_gb
        self.log, self.every = (Path(log) if log else None), check_every_s
        self.sleep, self.clock, self.level, self.ac, self.disk = sleep, clock, level, ac, disk
        self.stop_file = Path(stop_file) if stop_file else None
        self.started = self.clock()
        self.last_check = -1e18
        self.rested_s = 0.0

    def _note(self, event: str, **kw) -> None:
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as fh:
                fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}) + "\n")

    def check_limits(self) -> int:
        """Raise Stop on a hard limit; otherwise return the heat level."""
        if self.stop_file and self.stop_file.exists():
            self._note("stop", reason="stop file")
            raise Stop(f"stop file {self.stop_file}")
        level = self.level()
        if level >= 2:
            self._note("stop", reason=f"heat level {level}")
            raise Stop(f"heat level {level}" if level != BROKEN else "heat check unreadable")
        if not self.ac():
            self._note("stop", reason="battery power")
            raise Stop("on battery power")
        if self.disk() < self.min_free:
            self._note("stop", reason="disk")
            raise Stop(f"less than {self.min_free} GB of free disk")
        return level

    def tick(self) -> None:
        """Call between units of work: rests when due, raises Stop on a hard limit."""
        now = self.clock()
        level = None
        if now - self.last_check >= self.every:
            level, self.last_check = self.check_limits(), now
        if now - self.started >= self.work or (level is not None and level >= 1):
            self.rest_now(reason="warm" if level and level >= 1 else "duty cycle")

    def rest_now(self, reason: str) -> None:
        begin = self.clock()
        self._note("rest", reason=reason)
        self.sleep(self.rest)
        while self.check_limits() >= 1:  # still warm: keep resting
            self.sleep(self.every)
        self.rested_s += self.clock() - begin
        self.started = self.last_check = self.clock()
