#!/usr/bin/env python3
"""
Safety, distance and search tests of the follow controller (suites 13-15 of test_system.py).
They need no hardware, camera or serial port: time, sensors and detections are simulated.

    python test_follow.py            # all suites of this file
    python test_follow.py 13         # one suite
"""

import os
import random
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("CART_SETTINGS_FILE", os.path.join(tempfile.gettempdir(), "cart_test_no_settings.json"))
os.environ.setdefault("CART_OPERATORS_FILE", os.path.join(tempfile.gettempdir(), "cart_test_no_operators.json"))

from config import CartConfig
from pid_controller import DualPIDCartController

TICK = 1.0 / 30.0
# Tunables of the test drive of 23.12.2026
CART = dict(
    camera_height_m=0.14, camera_pitch_deg=20.0, camera_hfov_deg=36.0, follow_distance_m=1.0,
    follow_band_m=0.25, obstacle_stop_cm=35, obstacle_slow_cm=75, corner_search_enabled=False,
)
CLEAR = (200, 200, 150, 150)


def cart_config(**changes: Any) -> CartConfig:
    return CartConfig(**{**CART, **changes})


class Drive:
    """Feeds a controller tick by tick and remembers the last command."""

    def __init__(self, cfg: Optional[CartConfig] = None, start: float = 100.0) -> None:
        self.cfg = cfg or cart_config()
        self.ctrl = DualPIDCartController(self.cfg)
        self.now = start
        self.metrics: Dict[str, Any] = {}

    def tick(self, sensors: Tuple[int, int, int, int] = CLEAR, detected: bool = True, dist: float = 2.6,
             bearing: float = 0.0, **kw: Any) -> Tuple[int, int]:
        self.now += TICK
        args: Dict[str, Any] = dict(
            detected=detected, cx=320 + int(bearing * 17), cy=240, box_height=400 if detected else 0,
            box_width=180, sensors_cm=sensors, vx=0.0, v_box_height=0.0, now=self.now,
        )
        if detected:
            args.update(distance_m=dist, v_distance_mps=0.0, distance_source="WIDTH", bearing_deg=bearing)
        args.update(kw)
        left, right, self.metrics = self.ctrl.compute_auto_command(**args)
        return left, right

    def run(self, ticks: int, *args: Any, **kw: Any) -> List[Tuple[int, int]]:
        return [self.tick(*args, **kw) for _ in range(ticks)]

    @property
    def reason(self) -> str:
        return self.ctrl.status_reason


def check_interlock(cmd: Tuple[int, int], d1: int, d2: int, what: str, stop: int = 35) -> None:
    left, right = cmd
    if d1 <= stop:
        assert left <= 0 and right <= 0, f"Forward command {cmd} with D1={d1} ({what})"
    if d2 <= stop:
        assert left >= 0 and right >= 0, f"Reverse command {cmd} with D2={d2} ({what})"
    if d1 <= stop and d2 <= stop:
        assert cmd == (0, 0), f"Command {cmd} with both sides blocked ({what})"


# Suite 13: protection that no change of the driving behaviour may weaken
def test_13_obstacle_protection():
    # Forward thresholds: the steady command follows the slowdown curve, never exceeds it
    free = Drive()
    free.run(5)
    full = {}
    for d1 in (76, 75, 74, 60, 50, 36, 35, 34, 20, 2, 0):
        drive = Drive()
        reference = Drive()
        for _ in range(25):
            left, right = drive.tick((d1, 200, 150, 150))
            asked, _ = reference.tick((400, 200, 150, 150))
        full[d1] = left
        share = max(0.0, min(1.0, (d1 - 35) / 40.0))
        assert left == right and left <= round(asked * share) + 1, f"D1={d1}: {left} of {asked}"
        check_interlock((left, right), d1, 200, "steady forward")
    assert full[76] == full[75] > full[74] > full[60] > full[50] > 0 and full[36] == full[35] == full[34] == 0

    # Reverse thresholds (reverse is off by default, the interlock has to work anyway)
    for d2, moves in ((34, False), (35, False), (36, True), (75, True)):
        drive = Drive(cart_config(speed_max_reverse_pwm=120))
        cmd = drive.run(15, (200, d2, 150, 150), dist=0.4)[-1]
        assert (cmd[0] < 0 and cmd[1] < 0) == moves, f"D2={d2}: {cmd}"
    assert Drive().run(15, dist=0.4)[-1] == (0, 0), "Automatic reverse must stay off by default"

    # Full speed and a sudden obstacle: no forward command in the very same tick
    for d1 in (35, 34, 10, 0):
        drive = Drive()
        assert drive.run(30)[-1][0] > 150
        for _ in range(5):
            check_interlock(drive.tick((d1, 200, 150, 150)), d1, 200, "sudden obstacle")
        # and the start after it is a ramp, not a jump to the old speed
        assert drive.tick()[0] <= drive.cfg.soft_ramp_accel_step + 1
    # Lost link: the UART bridge reports zeros, nothing moves whatever the camera says
    drive = Drive()
    drive.run(20, bearing=20.0)
    assert set(drive.run(20, (0, 0, 0, 0), bearing=20.0)) == {(0, 0)}

    # Turns to both sides and the search, each with a blocked front, rear or both
    for d1, d2 in ((34, 200), (35, 200), (200, 34), (200, 35), (35, 35), (20, 30)):
        for side in (-1, 1):
            for scene in ("curve", "pivot", "search"):
                drive = Drive()
                if scene == "search":
                    drive.run(5, bearing=16.0 * side, vx=300.0 * side)
                    drive.run(20, detected=False)
                else:
                    drive.run(20, dist=2.6 if scene == "curve" else 1.0, bearing=20.0 * side)
                for _ in range(60):
                    cmd = drive.tick((d1, d2, 150, 150), detected=scene != "search",
                                     dist=2.6 if scene == "curve" else 1.0, bearing=20.0 * side)
                    check_interlock(cmd, d1, d2, f"{scene} {side:+d}")

    # Random drives: whatever the state left by the ticks before, the interlock holds
    rnd = random.Random(23122026)
    values = (0, 16, 34, 35, 36, 41, 42, 53, 58, 62, 74, 75, 76, 120, 400)
    for run in range(60):
        drive = Drive(cart_config(speed_max_reverse_pwm=rnd.choice((0, 0, 120)),
                                  ai_full_power_mode=rnd.random() < 0.3))
        for _ in range(25):
            sensors = tuple(rnd.choice(values) for _ in range(4))
            seen = rnd.random() < 0.7
            dist, bearing = rnd.uniform(0.3, 5.0), rnd.uniform(-18.0, 18.0)
            vx = rnd.uniform(-400.0, 400.0)
            source = rnd.choice(("US", "WIDTH", "BBOX_FULL", "HOLD", "UNKNOWN"))
            for _ in range(rnd.randint(1, 25)):
                extra = dict(vx=vx, distance_source=source) if seen else {}
                cmd = drive.tick(sensors, detected=seen, dist=dist, bearing=bearing, **extra)
                check_interlock(cmd, sensors[0], sensors[1], f"random drive {run}")
                assert max(map(abs, cmd)) <= 255
    print("[PASS] 13/15 Obstacle protection: 34..76 cm, both sides, turns, search, sudden obstacle, lost link.")


SUITES = {13: test_13_obstacle_protection}

if __name__ == "__main__":
    for number in [int(a) for a in sys.argv[1:]] or sorted(SUITES):
        SUITES[number]()
