#!/usr/bin/env python3
"""
Closed-loop follow simulator: the real PersonTracker + DualPIDCartController drive a simple model
of the cart (camera geometry, HC-SR04 with lost echoes, ESP32 ramps, stiction, AI latency).

    ./venv/bin/python tools/follow_sim.py          # table of all scenarios
Used by test_system.py (suite 11). The model is rough: it finds jerks, creeping and oscillation,
it does not replace a test with the wheels on the floor.
"""

from collections import deque
import logging
import math
import os
import random
import shutil
import sys
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CartConfig
from pid_controller import DualPIDCartController
from vision_tracker import PersonTracker, compute_camera_focal_px

DT = 0.01
PERSON_HEIGHT_M = 1.70
# (fraction of the height, body width in metres)
BODY = [(0, 0.30), (0.05, 0.30), (0.42, 0.33), (0.50, 0.42), (0.60, 0.46), (0.80, 0.46), (0.84, 0.30), (0.88, 0.17), (1, 0.15)]
Path = Callable[[float], Tuple[float, float]]

SCENARIOS: Dict[str, Tuple[float, Path]] = {
    "stand": (20.0, lambda t: (1.0, 0.0)),
    "walk": (20.0, lambda t: (1.1 + max(0.0, min(t - 2.0, 11.0)) * 0.35, 0.0)),
    "side": (8.0, lambda t: (1.1, -0.45 * max(0.0, min(1.0, (t - 1.5) / 0.6)))),
    "leave": (12.0, lambda t: (1.1, -max(0.0, min(t, 3.2) - 1.5) * 1.2)),
}


def _ramp01(t: float, start: float, duration: float) -> float:
    return max(0.0, min(1.0, (t - start) / duration))


def _around(t: float, speed: float) -> Tuple[float, float]:
    """Walks out to the side and stops behind the cart."""
    angle = math.radians(160.0) * _ramp01(t, 1.5, 3.4 / speed)
    return 1.3 * math.cos(angle), -1.3 * math.sin(angle)


# Ways to get lost: speed in m/s -> path. The sign of y is mirrored by search_success().
LOST_PATHS: Dict[str, Callable[[float], Path]] = {
    "quick": lambda speed: lambda t: (1.3, -1.8 * _ramp01(t, 1.5, 1.8 / speed)),
    "feint": lambda speed: lambda t: (1.3, 0.25 * _ramp01(t, 1.2, 0.35) - 2.0 * _ramp01(t, 1.7, 2.0 / speed)),
    "around": lambda speed: lambda t: _around(t, speed),
}


def search_success(name: str, settings: Optional[Dict[str, object]] = None, runs: int = 12) -> Tuple[int, int]:
    """How many times the cart faces the person again (within 13 deg) at the end of 26 s."""
    found = total = 0
    for speed in (1.2, 1.6, 2.0):
        for seed in range(runs):
            path = LOST_PATHS[name](speed)
            mirror = 1.0 if seed % 2 else -1.0
            sim = FollowSim(settings, missed_echo=0.05, seed=seed)
            try:
                log = sim.run(26.0, lambda t: (path(t)[0], mirror * path(t)[1]))
            finally:
                sim.close()
            total += 1
            found += int(abs(log[-1]["bearing"]) < 13.0)
    return found, total


def _body_width(fr: float) -> float:
    for (a, wa), (b, wb) in zip(BODY, BODY[1:]):
        if a <= fr <= b:
            return wa + (wb - wa) * (fr - a) / (b - a)
    return BODY[-1][1]


class FollowSim:
    """Cart at the origin looking along +x; right turns give a positive bearing in the program."""

    def __init__(
        self,
        settings: Optional[Dict[str, object]] = None,
        missed_echo: float = 0.0,
        seed: int = 1,
        drive_breakaway_pwm: int = 90,
        pivot_breakaway_pwm: int = 190,
        pivot_efficiency: float = 0.6,
        max_speed_mps: float = 0.65,
        false_echo_cm: Optional[float] = None,
    ) -> None:
        self.rnd = random.Random(seed)
        self.cfg = CartConfig(allow_simulation="always", preferred_detector="demo")
        for key, value in (settings or {}).items():
            setattr(self.cfg, key, value)
        self._dir = tempfile.mkdtemp(prefix="follow_sim_")
        self.tracker = PersonTracker(self.cfg, base_dir=self._dir, operators_path=os.path.join(self._dir, "operators.json"))
        self.tracker.stop()
        self.controller = DualPIDCartController(self.cfg)
        self.focal = compute_camera_focal_px(640, self.cfg.camera_hfov_deg)
        self.pitch = math.radians(self.cfg.camera_pitch_deg)
        self.missed_echo = missed_echo
        self.drive_breakaway = drive_breakaway_pwm
        self.pivot_breakaway = pivot_breakaway_pwm
        self.pivot_efficiency = pivot_efficiency
        self.max_speed = max_speed_mps
        # As in the drive of 23.12.2026: with the motors powered D1 reads ~58 cm although the way is
        # free. The cause is unknown, this only repeats the symptom.
        self.false_echo_cm = false_echo_cm
        self.x = self.y = self.heading = 0.0
        self.v_left = self.v_right = 0.0
        self.pwm_left = self.pwm_right = 0.0
        self.d1 = 200.0
        self.misses = 0
        self.clear_echoes = 0
        self.latched = False
        self.blind = (0.0, 0.0)  # The detector sees nobody from .. to (s)

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def _relative(self, px: float, py: float) -> Tuple[float, float]:
        dx, dy = px - self.x, py - self.y
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, dx * s - dy * c

    def _bbox(self, px: float, py: float) -> Optional[Tuple[int, int, int, int]]:
        forward, lateral = self._relative(px, py)
        if forward < 0.15:
            return None
        left, right, top, bottom = 1e9, -1e9, 1e9, -1e9
        for i in range(21):
            fr = i / 20.0
            dz = fr * PERSON_HEIGHT_M - self.cfg.camera_height_m
            depth = forward * math.cos(self.pitch) + dz * math.sin(self.pitch)
            if depth < 0.05:
                continue
            row = 240.0 - self.focal * (dz * math.cos(self.pitch) - forward * math.sin(self.pitch)) / depth
            if row < 0.0:
                top = 0.0
                continue
            if row > 480.0:
                bottom = 480.0
                continue
            half = _body_width(fr) / 2.0
            left = min(left, 320.0 + self.focal * (lateral - half) / depth)
            right = max(right, 320.0 + self.focal * (lateral + half) / depth)
            top, bottom = min(top, row), max(bottom, row)
        if right < left or right <= 8.0 or left >= 632.0:
            return None
        box = []
        for value, limit in ((left, 640), (top, 480), (right, 640), (bottom, 480)):
            value = max(0.0, min(float(limit), value))
            noise = self.rnd.gauss(0.0, 3.0) if 0.0 < value < limit else 0.0
            box.append(int(max(0.0, min(float(limit), value + noise))))
        x1, y1, x2, y2 = box
        return (x1, y1, x2, y2) if x2 - x1 >= 40 and y2 - y1 >= 40 else None

    def _ultrasonic(self, px: float, py: float) -> None:
        """Front HC-SR04 with the filtering of the ESP32 firmware."""
        forward, lateral = self._relative(px, py)
        driven = max(abs(self.pwm_left), abs(self.pwm_right)) >= 95.0
        false_echo = self.false_echo_cm is not None and driven and self.rnd.random() < 0.8
        in_beam = forward > 0.02 and math.degrees(math.atan2(max(0.0, abs(lateral) - 0.165), forward)) <= 7.5
        stop_cm = self.cfg.obstacle_stop_cm
        if false_echo or (in_beam and self.rnd.random() >= self.missed_echo):
            raw = max(2.0, forward * 100.0 - 12.0) if in_beam else 400.0
            if false_echo:
                raw = min(raw, self.rnd.gauss(float(self.false_echo_cm), 3.0))
            self.misses = 0
            self.clear_echoes = self.clear_echoes + 1 if raw >= stop_cm + 7 else 0
            if raw <= stop_cm:
                self.d1 = raw
            else:
                self.d1 = (raw * 9.0 + self.d1) / 10.0 if raw < self.d1 else (raw + self.d1) / 2.0
        else:
            self.misses += 1
            if self.misses >= 5:
                self.d1 = 400.0
        if self.d1 <= stop_cm:
            self.latched = True
        elif self.d1 >= stop_cm + 7 and (self.clear_echoes >= 3 or self.misses >= 5):
            self.latched = False

    def _ramp(self, current: float, target: float) -> float:
        braking = abs(target) < abs(current) or target * current < 0
        step = (45.0 if self.latched else 39.0) if braking else 6.0
        delta = target - current
        return target if abs(delta) <= step else current + math.copysign(step, delta)

    def _wheel_speed(self, pwm: float, speed: float, pivot: bool) -> float:
        breakaway = self.pivot_breakaway if pivot else self.drive_breakaway
        if abs(speed) > 0.02:  # Already rolling
            breakaway = breakaway * 0.75 if pivot else 60.0
        if abs(pwm) < breakaway:
            return 0.0
        return math.copysign(self.max_speed * (abs(pwm) - 30.0) / 225.0, pwm)

    def run(self, duration_s: float, person: Path) -> List[Dict[str, float]]:
        log: List[Dict[str, float]] = []
        pending: deque = deque()
        ai_t = self.rnd.random() * 0.08
        control_t = uart_t = 0.0
        command = sent = (0, 0)
        previous_heading = 0.0
        stat = 200
        for i in range(int(duration_s / DT)):
            t = i * DT
            px, py = person(t)
            if i % 10 == 0:
                self._ultrasonic(px, py)
            new_stat = i % 5 == 0
            if new_stat:
                stat = int(self.d1)
                self.tracker._us_history.append(stat)
            if t >= ai_t:
                ai_t += 1.0 / 12.0
                box = None if self.blind[0] <= t < self.blind[1] else self._bbox(px, py)
                pending.append((t + 0.105, t, box))
            if t >= control_t:
                control_t += 1.0 / 30.0
                now = 100.0 + t
                while pending and pending[0][0] <= t:
                    _, seen_at, box = pending.popleft()
                    self.tracker._apply_inference_output(box, 0.8, "SIM", 100.0 + seen_at, 1, d1_front_cm=stat)
                det = self.tracker._build_current_result(640, 480, now)
                yaw = -math.degrees(self.heading - previous_heading) + self.rnd.gauss(0.0, 0.15)
                previous_heading = self.heading
                need_yaw = self.controller.needs_visual_yaw()
                left, right, _ = self.controller.compute_auto_command(
                    detected=det.detected,
                    cx=det.cx,
                    cy=det.cy,
                    box_height=det.box_height,
                    box_width=det.box_width,
                    sensors_cm=(stat, 200, 200, 200),
                    vx=det.vx,
                    v_box_height=det.v_box_height,
                    now=now,
                    posture_state=det.posture_state,
                    distance_m=det.distance_m,
                    v_distance_mps=det.v_distance_mps,
                    distance_source=det.distance_source,
                    bearing_deg=det.bearing_deg,
                    distance_conflict=det.distance_conflict,
                    front_object=det.front_object,
                    track_hits=det.track_hits,
                    esp_state="OBSTACLE" if self.latched else "OK",
                    visual_yaw_deg=yaw if need_yaw else None,
                    visual_yaw_response=0.5 if need_yaw else 0.0,
                )
                command = (left, right)
            if t >= uart_t:
                uart_t += 0.04
                sent = command
            target_l, target_r = sent
            if self.latched:
                target_l, target_r = min(0, target_l), min(0, target_r)
            self.pwm_left = self._ramp(self.pwm_left, target_l)
            self.pwm_right = self._ramp(self.pwm_right, target_r)
            pivot = self.pwm_left * self.pwm_right < 0
            self.v_left += (self._wheel_speed(self.pwm_left, self.v_left, pivot) - self.v_left) * 0.1
            self.v_right += (self._wheel_speed(self.pwm_right, self.v_right, pivot) - self.v_right) * 0.1
            speed = (self.v_left + self.v_right) / 2.0
            rate = (self.v_right - self.v_left) / 0.36 * (self.pivot_efficiency if pivot else 0.8)
            self.heading += rate * DT
            self.x += speed * math.cos(self.heading) * DT
            self.y += speed * math.sin(self.heading) * DT
            bearing = math.degrees(math.atan2(py - self.y, px - self.x) - self.heading)
            log.append(
                {
                    "t": t,
                    "distance": math.hypot(px - self.x, py - self.y),
                    "bearing": (bearing + 180.0) % 360.0 - 180.0,
                    "speed": speed,
                    "yaw_rate": math.degrees(rate),
                }
            )
        return log


def simulate(scenario: str, settings: Optional[Dict[str, object]] = None, **kwargs) -> Dict[str, float]:
    """Runs one scenario and returns its summary (first 2 s are the start-up and do not count)."""
    duration, person = SCENARIOS[scenario]
    sim = FollowSim(settings, **kwargs)
    try:
        log = sim.run(duration, person)
    finally:
        sim.close()
    starts = reversals = 0
    moving = False
    last_turn = 0
    for row in log:
        if abs(row["yaw_rate"]) > 10.0:
            turn = 1 if row["yaw_rate"] > 0 else -1
            reversals += int(last_turn != 0 and turn != last_turn)
            last_turn = turn
        if row["t"] < 2.0:
            continue
        if abs(row["speed"]) > 0.05 or abs(row["yaw_rate"]) > 8.0:
            starts += int(not moving)
            moving = True
        elif abs(row["speed"]) < 0.02 and abs(row["yaw_rate"]) < 3.0:
            moving = False
    return {
        "starts": starts,
        "reversals": reversals,
        "min_distance": min(r["distance"] for r in log),
        "max_distance": max(r["distance"] for r in log),
        "end_distance": log[-1]["distance"],
        "end_bearing": log[-1]["bearing"],
    }


# Camera of the real cart as of 22.12.2026, and the recommended mounting
CART_NOW = {"camera_height_m": 0.14, "camera_pitch_deg": 20.0, "camera_hfov_deg": 36.0, "follow_distance_m": 1.0}
CART_LEVEL = {**CART_NOW, "camera_pitch_deg": 5.0}


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    for name, camera in (("+20 deg", CART_NOW), ("+5 deg", CART_LEVEL)):
        for scenario in SCENARIOS:
            for missed in (0.05, 0.30):
                result = simulate(scenario, camera, missed_echo=missed, seed=3)
                values = "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items())
                print(f"{name:8s} {scenario:6s} lost echoes {missed:4.0%}  {values}")
        for lost in LOST_PATHS:
            print(f"{name:8s} {lost:6s} found again: %d of %d" % search_success(lost, camera, runs=8))
