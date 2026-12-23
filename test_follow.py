#!/usr/bin/env python3
"""
Safety, distance and search tests of the follow controller (suites 13-16 of test_system.py).
They need no hardware, camera or serial port: time, sensors and detections are simulated.

    python test_follow.py            # all suites of this file
    python test_follow.py 13         # one suite
"""

import math
import os
import random
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("CART_SETTINGS_FILE", os.path.join(tempfile.gettempdir(), "cart_test_no_settings.json"))
os.environ.setdefault("CART_OPERATORS_FILE", os.path.join(tempfile.gettempdir(), "cart_test_no_operators.json"))

from config import CartConfig
from pid_controller import DualPIDCartController
from vision_tracker import PersonTracker, SHOULDER_WIDTH_M, analyze_distance, compute_camera_focal_px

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
    print("[PASS] 13/16 Obstacle protection: 34..76 cm, both sides, turns, search, sudden obstacle, lost link.")


class Follow(Drive):
    """Detections go through the real tracker (distance, jump filter) and then to the controller."""

    def __init__(self, ai_fps: float = 6.0, **changes: Any) -> None:
        super().__init__(cart_config(allow_simulation="always", preferred_detector="demo", **changes))
        self._dir = tempfile.mkdtemp(prefix="cart_follow_")
        self.eyes = PersonTracker(self.cfg, base_dir=self._dir, operators_path=os.path.join(self._dir, "o.json"))
        self.eyes.stop()
        self.period = 1.0 / ai_fps
        self.next_ai = 0.0
        self.sources: List[str] = []
        self.det = None

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def step(self, seconds: float, width_m: Optional[float], d1: int, d2: int = 200, side: Tuple[int, int] = (150, 150),
             bearing: float = 0.0, box: Optional[Tuple[int, int, int, int]] = None, **kw: Any) -> List[Tuple[int, int]]:
        """`width_m` is the distance that the box width stands for; None = nobody in the picture."""
        out = []
        for _ in range(int(round(seconds / TICK))):
            self.now += TICK
            self.eyes._us_history.append(d1)
            if self.now >= self.next_ai:
                self.next_ai = self.now + self.period
                raw = box or (None if width_m is None else person_box(width_m, bearing))
                self.eyes._apply_inference_output(raw, 0.8, "TEST", self.now, 1, d1_front_cm=d1)
            det = self.det = self.eyes._build_current_result(640, 480, self.now)
            sensors = (d1, d2) + side
            left, right, self.metrics = self.ctrl.compute_auto_command(
                detected=det.detected, cx=det.cx, cy=det.cy, box_height=det.box_height, box_width=det.box_width,
                sensors_cm=sensors, vx=det.vx, v_box_height=det.v_box_height, now=self.now,
                posture_state=det.posture_state, distance_m=det.distance_m, v_distance_mps=det.v_distance_mps,
                distance_source=det.distance_source, bearing_deg=det.bearing_deg,
                distance_conflict=det.distance_conflict, front_object=det.front_object, track_hits=det.track_hits, **kw)
            check_interlock((left, right), d1, d2, "tracker and controller")
            self.sources.append(det.distance_source)
            out.append((left, right))
        return out


FOCAL = compute_camera_focal_px(640, 36.0)


def person_box(width_m: float, bearing: float = 0.0, top: int = 0, bottom: int = 479) -> Tuple[int, int, int, int]:
    """Box of a person whose width stands for `width_m`; the tilted camera cuts the feet and the head."""
    half = FOCAL * SHOULDER_WIDTH_M / width_m / 2.0
    cx = 320.0 + FOCAL * math.tan(math.radians(bearing))
    return int(max(0, cx - half)), top, int(min(639, cx + half)), bottom


def moving(cmds: List[Tuple[int, int]]) -> bool:
    return any(left > 0 and right > 0 for left, right in cmds)


# Suite 14: whose echo is it - the person's or something else's
def test_14_distance_to_the_person():
    cfg = cart_config()

    def verdict(box, d1, bearing=0.0, **kw):
        return analyze_distance(box, d1_front_cm=d1, bearing_rad=math.radians(bearing), cfg=cfg, **kw)

    # Boxes and echoes of the six stops of 23.12.2026: (box width px, D1 cm)
    for width_px, d1 in ((241, 62), (144, 63), (210, 62), (134, 58), (115, 65), (171, 64)):
        box = (320 - width_px // 2, 0, 320 + width_px // 2, 479)
        est = verdict(box, d1)
        assert est.us_verdict == "CLOSER_THAN_PERSON" and est.source == "WIDTH", f"{width_px} px, {d1} cm: {est}"
        # the rule is geometric, no particular reading is special
        for other in range(20, 76, 5):
            assert verdict(box, other).source == "WIDTH", f"{width_px} px, {other} cm"
    # People who really are close: from the front, sideways (narrow box), filling the picture
    for box, d1 in ((person_box(0.75), 60), (person_box(1.1), 100), (person_box(1.05), 60),
                    ((0, 0, 639, 479), 25), ((0, 0, 639, 479), 45)):
        est = verdict(box, d1)
        assert est.source == "US" and abs(est.distance_m - d1 / 100.0) < 0.01, f"{box}, {d1} cm: {est}"
    # A far echo behind a close person never pulls the distance out, off axis D1 sees something else
    assert verdict(person_box(1.0), 180).us_verdict == "FARTHER_THAN_PERSON"
    assert verdict(person_box(1.0, 14.0), 90, 14.0).us_verdict == "OFF_AXIS"
    # No echo (400) is no distance, an echo below 20 cm is not taken for the person
    assert verdict(person_box(2.6), 400).us_verdict == "NO_ECHO" and verdict(person_box(2.6), 17).source == "WIDTH"
    # The learned width correction comes from the echo, so it must not vouch for the echo
    assert verdict(person_box(2.6), 58, width_scale=0.65).us_verdict == "CLOSER_THAN_PERSON"
    # A box cut by a side edge gives no distance, only a limit
    cut = (0, 0, 300, 479)
    assert verdict(cut, 400).source == "UNKNOWN"
    assert verdict(cut, 400, last_trusted_m=4.0).distance_m < 1.6
    # A person half hidden by a table: a small box is not a person 5 m away
    hidden = verdict((120, 100, 520, 400), 400)
    assert hidden.source == "WIDTH" and hidden.distance_m < 1.3, hidden
    # +20 deg and 36 deg: the feet are never in the picture, GROUND cannot appear
    assert not any(verdict((200, 0, 400, y2), 400).ground_m for y2 in range(200, 480))
    assert verdict((200, 0, 400, 460), 400).ground_m is None
    level = cart_config(camera_pitch_deg=5.0)
    assert analyze_distance((200, 0, 400, 470), None, 0.0, cfg=level).ground_m is not None

    # Person at 2.6 m, then D1 drops to 58 cm as in the drive: slower, but no stop and no US label
    for fps in (12.0, 6.0, 3.5):
        run = Follow(fps)
        run.step(2.0, 2.6, 250)
        free = run.step(0.5, 2.6, 250)[-1][0]
        near = run.step(4.0, 2.6, 58)
        slowed = near[-1][0]
        assert all(left > 0 for left, _ in near), f"Stopped in the free aisle at {fps} fps: {run.reason}"
        assert slowed <= free * (58 - 35) / 40.0 + 2, f"58 cm must still slow the cart: {slowed} of {free}"
        assert run.det.front_object and not run.det.distance_conflict and "US" not in run.sources[-60:]
        assert run.det.distance_m > 2.0 and run.eyes._width_scale > 0.9, "A foreign echo changed the distance"
        # the object is real and comes closer: full stop, and a gentle start when it is gone
        assert run.step(0.5, 2.6, 34)[0] == (0, 0)
        assert run.step(1.0, 2.6, 17)[-1] == (0, 0)
        first = run.step(0.1, 2.6, 250)
        assert first[0][0] <= 21, f"Jump after the obstacle: {first}"
        run.close()

    # Echo is short from the very beginning: the camera has to prove itself before the cart moves
    run = Follow(6.0)
    start = run.step(0.25, 2.6, 58)
    assert not moving(start) and run.det.distance_conflict and "DISTANCE_CONFLICT_HOLD" in run.reason
    assert moving(run.step(1.5, 2.6, 58)), "Stands forever although the camera is sure"
    run.close()

    # The person steps close in one moment: the older, far pictures do not count
    run = Follow(6.0)
    run.step(2.0, 2.6, 250)
    run.step(0.6, 0.85, 60)
    assert run.step(1.0, 0.85, 60)[-1] == (0, 0) and run.det.distance_source == "US"
    assert abs(run.det.distance_m - 0.6) < 0.1
    # and leaves again: following resumes by itself
    assert moving(run.step(2.0, 2.4, 230))
    run.close()

    # Neither person nor object for sure: wait in place, however long it lasts, then go on smoothly
    run = Follow(6.0)
    run.step(1.0, 1.4, 130)
    run.step(1.0, 1.4, 58)
    assert set(run.step(6.0, 1.4, 58)) == {(0, 0)} and run.det.distance_conflict
    resume = run.step(2.0, 1.6, 150)
    assert moving(resume) and all(b[0] - a[0] <= 41 for a, b in zip(resume, resume[1:]))  # ramp + dead zone
    run.close()

    # One missing echo (400) does not end the doubt
    run = Follow(6.0)
    run.step(1.0, 1.4, 58)
    run.step(0.4, 1.4, 400)
    assert run.det.distance_conflict
    run.close()

    # Half of the person is outside the picture: no distance, so no driving, but the cart turns to them
    run = Follow(6.0)
    cut = person_box(1.2, 14.0)
    assert cut[2] == 639
    cmds = run.step(1.5, None, 200, box=cut, bearing=0.0)
    assert not moving(cmds) and any(left > 0 > right for left, right in cmds), run.reason
    run.close()

    # Hold at 1 m, and a standing person is not approached when the echo is lost
    run = Follow(6.0)
    run.step(3.0, 1.1, 100)
    assert set(run.step(4.0, 1.1, 100) + run.step(3.0, 1.1, 400)) == {(0, 0)}
    run.close()

    # Contradicting jumps do not confirm each other and do not take over the label
    eyes = Follow(6.0)
    eyes.step(1.0, 1.05, 100)
    tracker = eyes.eyes
    assert tracker._last_distance_source == "US"
    now = eyes.now
    tracker._us_history.clear()
    for i, width_m in enumerate((2.2, 3.4, 2.2, 3.4, 2.2, 3.4)):
        now += 0.05
        tracker._apply_inference_output(person_box(width_m), 0.8, "TEST", now, 1, d1_front_cm=400)
        assert tracker._last_distance_source == "US" and tracker._dist_debug["rejected"] == "JUMP_FARTHER", i
        assert abs(tracker.dist_filter.x - 1.0) < 0.1 and tracker._dist_trusted_m < 1.2
    for _ in range(3):
        now += 0.05
        tracker._apply_inference_output(person_box(3.4), 0.8, "TEST", now, 1, d1_front_cm=400)
    assert tracker._last_distance_source == "WIDTH" and tracker.dist_filter.x > 3.0
    eyes.close()

    # A short false echo that passes for a close person does not spoil the width afterwards
    run = Follow(6.0)
    run.step(1.0, 1.2, 110)
    run.step(0.6, 1.2, 58)
    assert run.eyes._width_scale > 0.95, run.eyes._width_scale
    run.close()
    print("[PASS] 14/16 Distance: foreign echo, close person, contradiction, cut and hidden boxes, jumps, resume.")


def lose(side: int, start: float = 100.0, **changes: Any) -> Drive:
    """The person walks out of the picture to the right (+1) or left (-1)."""
    drive = Drive(cart_config(**changes), start=start)
    drive.run(10, bearing=5.0 * side, dist=1.05)
    drive.run(4, bearing=15.0 * side, dist=1.05, vx=300.0 * side)
    return drive


def one_sided(cmds: List[Tuple[int, int]]) -> int:
    return sum((left == 0) != (right == 0) for left, right in cmds)


def turning(cmds: List[Tuple[int, int]], side: int) -> bool:
    return any(left * side > 0 > right * side for left, right in cmds)


# Suite 15: search and turns on the spot next to an obstacle, and a person who changes direction
def test_15_blocked_turns_and_search():
    # Log lines 1101-1119 and 1130-1187 (a table leg in front) and 1972-2029 (a rack behind): the old
    # code pushed with one wheel side for up to 11 s. Now both stay still and the search is given up.
    for name, sensors, esp in (("front", (17, 400, 150, 150), "OBSTACLE"), ("rear", (53, 29, 111, 61), "OBSTACLE"),
                               ("both", (17, 24, 150, 150), "OBSTACLE"), ("ESP32 only", (40, 200, 150, 150), "OBSTACLE"),
                               ("rear sensor broken", (200, 400, 150, 150), "SENSOR_ERR")):
        for side in (-1, 1):
            drive = lose(side)
            cmds = drive.run(150, sensors, detected=False, esp_state=esp)
            assert set(cmds) == {(0, 0)}, f"{name} {side:+d}: {sorted(set(cmds))}"
            assert drive.reason.startswith(("TARGET_LOST", "OBSTACLE_")) and drive.metrics["nav_state"] == "DONE"
            assert drive.metrics["look_total_deg"] == 0.0, "A blocked turn was counted as an angle"
            # The obstacle goes away later: the cart does not start turning by itself
            assert set(drive.run(300, detected=False, esp_state="STOP")) == {(0, 0)}, name

    # The block goes away in time: a pause first, then the search goes on with both wheel sides
    drive = lose(1)
    drive.run(45, (30, 200, 150, 150), detected=False)
    assert "BLOCKED" in drive.reason or "OBSTACLE" in drive.reason
    assert set(drive.run(9, detected=False)) == {(0, 0)}, "Turned before the way was clear for a while"
    cmds = drive.run(20, detected=False)
    assert turning(cmds, 1) and one_sided(cmds) == 0 and max(abs(c[0]) for c in cmds[:4]) < 200
    # ... and an obstacle in the middle of a turn stops both sides in the same tick
    assert drive.tick((30, 200, 150, 150), detected=False) == (0, 0)
    # Again and again blocked: no endless attempts
    attempts = 0
    for _ in range(12):
        attempts += turning(drive.run(20, detected=False), 1)
        drive.run(5, (30, 200, 150, 150), detected=False)
    assert attempts <= 3 and drive.metrics["nav_state"] == "DONE"

    # A person at the side of a blocked cart: no one-sided turn either, a normal one after the release
    drive = Drive()
    assert set(drive.run(60, (30, 200, 150, 150), dist=1.0, bearing=20.0)) == {(0, 0)}
    assert "OBSTACLE_FRONT_STOP" in drive.reason and drive.metrics["base_reason"] == "PIVOT_BLOCKED_FRONT"
    assert turning(drive.run(30, dist=1.0, bearing=20.0), 1)
    # A curve is not a turn on the spot: something behind the cart does not stop it
    cmds = Drive().run(30, (200, 20, 150, 150), dist=2.6, bearing=12.0, esp_state="OK")
    assert cmds[-1][0] > cmds[-1][1] >= 0 and cmds[-1][0] > 100

    # Free space, log lines 1444-1448: the search to the right starts after 0.35 s and steps with pauses
    drive = lose(1)
    waiting = drive.run(9, detected=False)
    assert set(waiting[4:]) == {(0, 0)}  # The turn towards the person ramps down first
    cmds = drive.run(60, detected=False)
    assert turning(cmds, 1) and not turning(cmds, -1) and one_sided(cmds) == 0 and max(cmds)[0] == 255
    assert (0, 0) in cmds[10:], "No pause between the steps"
    # The picture stands still although the wheels are powered: stop after about a second
    drive = lose(1)
    cmds = drive.run(120, detected=False, visual_yaw_deg=0.0, visual_yaw_response=0.5)
    assert sum(c != (0, 0) for c in cmds) < 45 and drive.metrics["nav_state"] == "DONE"
    # Budgets: an endless search in a free room ends
    drive = lose(-1)
    cmds = drive.run(40 * 30, detected=False, visual_yaw_deg=-0.1, visual_yaw_response=0.5)
    assert drive.reason == "TARGET_LOST" and set(cmds[-30:]) == {(0, 0)}
    assert sum(c != (0, 0) for c in cmds) * TICK < 16.0

    # Log lines 2125-2188: out to the right, back and out to the left, then one single frame
    def feint(last_look: Optional[Tuple[float, float]]) -> Follow:
        run = Follow(6.0)
        run.step(1.5, 1.1, 100)
        for bearing in (4.0, 10.0):
            run.step(1 / 6, 1.1, 100, bearing=bearing)
        assert turning(run.step(0.8, None, 100), 1)
        for bearing in (4.0, -4.0, -12.0):
            run.step(1 / 6, 1.1, 100, bearing=bearing)
        cmds = run.step(1.4, None, 100)
        assert turning(cmds, -1) and not turning(cmds[-20:], 1), "The new direction has to win"
        if last_look:
            cmds = run.step(1 / 6, last_look[0], 56, bearing=last_look[1]) + run.step(0.3, None, 56)
            assert not moving(cmds), f"One frame made the cart drive: {cmds}"
        return run

    run = feint((2.58, -6.8))
    cmds = run.step(1.5, None, 56)
    assert turning(cmds, -1), f"The search did not go on after a single frame: {run.reason}"
    # Single frames now and then do not renew the search for ever
    powered = 0
    for _ in range(40):
        run.step(1 / 6, 2.6, 100, bearing=-6.8)
        powered += sum(c != (0, 0) for c in run.step(1.2, None, 100))
    assert powered * TICK < 20.0 and set(run.step(3.0, None, 100)) == {(0, 0)}
    run.close()

    # One frame on the other side keeps the old side, two in a row change it
    for hits, side in ((1, -1), (2, 1)):
        run = feint(None)
        run.step(hits / 6.0 - 0.02, 1.1, 100, bearing=8.0)
        cmds = run.step(2.0, None, 100)
        assert turning(cmds, side) and not turning(cmds[8:], -side), f"{hits} hits: {cmds[::6]}"
        run.close()
    # Calm in the middle, then gone for a moment: there is no side to search on, wait
    run = Follow(6.0)
    run.step(2.0, 1.1, 100)
    assert set(run.step(4.0, None, 100)) == {(0, 0)} and run.reason == "TARGET_LOST"
    # The person is back: three looks, then following resumes from a ramp
    back = run.step(2.0, 2.6, 250)
    first = next(i for i, c in enumerate(back) if c[0] > 0)
    assert 0.25 < first * TICK < 1.2 and back[first][0] <= 41 and back[-1][0] > 150
    run.close()
    print("[PASS] 15/16 Blocked turns, search budgets, change of direction, single frames, resume.")


# Suite 16: the whole loop with the symptom of the test drive, and the telemetry of the decisions
def test_16_false_echo_loop_and_diagnostics():
    from tools.follow_sim import CART_NOW, FollowSim

    # Free aisle, but D1 reads ~58 cm while the motors are powered. The old code stopped ~27 times.
    for seed in (1, 2):
        sim = FollowSim(CART_NOW, missed_echo=0.05, seed=seed, false_echo_cm=58.0)
        reasons = []
        original = sim.controller.compute_auto_command

        def spy(**kw):
            result = original(**kw)
            reasons.append(sim.controller.status_reason)
            return result

        sim.controller.compute_auto_command = spy
        log = sim.run(26.0, lambda t: (1.1 + max(0.0, min(t - 2.0, 14.0)) * 0.45, 0.0))
        sim.close()
        starts, rolling = 0, False
        for row in log:
            if row["speed"] > 0.05:
                starts += not rolling
                rolling = True
            elif row["speed"] < 0.02:
                rolling = False
        assert starts <= 11, f"Jerky drive in a free aisle: {starts} starts (seed {seed})"
        assert not any(r.startswith("TOO_CLOSE") for r in reasons)
        assert log[-1]["distance"] < 1.6 and min(r["distance"] for r in log) > 0.95

    # Asked, allowed and why: visible separately
    drive = Drive()
    drive.run(20, (55, 200, 150, 150), front_object=True)
    m = drive.metrics
    assert m["base_reason"] == "FOLLOWING (WIDTH)" and m["limits"] == ["FRONT_SLOW"]
    assert m["asked_linear_pwm"] > 200 and m["allowed_left_pwm"] == round(m["asked_linear_pwm"] * 0.5)
    drive.tick((30, 20, 150, 150), bearing=20.0)
    assert {"FRONT_STOP", "REAR_STOP", "TURN_BLOCK_FRONT"} <= set(drive.metrics["limits"])
    assert drive.metrics["allowed_left_pwm"] == drive.metrics["allowed_right_pwm"] == 0
    drive.tick(distance_conflict=True)
    assert "DISTANCE_CONFLICT" in drive.metrics["limits"] and drive.metrics["asked_linear_pwm"] == 0
    # An angle counted by the clock is marked as such
    for yaw, source in (({}, "TIMER"), (dict(visual_yaw_deg=1.0, visual_yaw_response=0.5), "VISUAL")):
        drive = lose(1)
        drive.run(14, detected=False, **yaw)
        assert drive.metrics["yaw_source"] == source and "SEARCH_LOOK_RIGHT" in drive.reason
    print("[PASS] 16/16 Free aisle with false echoes, telemetry of asked and allowed commands.")


SUITES = {
    13: test_13_obstacle_protection,
    14: test_14_distance_to_the_person,
    15: test_15_blocked_turns_and_search,
    16: test_16_false_echo_loop_and_diagnostics,
}

if __name__ == "__main__":
    for number in [int(a) for a in sys.argv[1:]] or sorted(SUITES):
        SUITES[number]()
