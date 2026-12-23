"""
Follow controller: steering and distance PIDs, camera + front ultrasonic distance fusion
(FUSED_US), corner pass / search pivot after losing the target, ultrasonic obstacle limits,
and a differential-drive mixer that outputs left/right PWM.
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple
from config import CartConfig, CONFIG


class PIDController:
    """
    Discrete-time PID controller with deadband, integral anti-windup,
    and derivative smoothing filter.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        min_out: float,
        max_out: float,
        deadband: float = 0.0,
        integral_limit: float = 100.0,
        d_filter_alpha: float = 0.35,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_out = min_out
        self.max_out = max_out
        self.deadband = deadband
        self.integral_limit = integral_limit
        self.d_filter_alpha = d_filter_alpha

        self._integral: float = 0.0
        self._prev_error: Optional[float] = None
        self._filtered_d: float = 0.0
        self._last_time: Optional[float] = None
        self.last_p: float = 0.0
        self.last_i: float = 0.0
        self.last_d: float = 0.0
        self.last_output: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None
        self._filtered_d = 0.0
        self._last_time = None
        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_output = 0.0

    def update(
        self,
        error: float,
        now: Optional[float] = None,
        error_rate: Optional[float] = None,
    ) -> float:
        if now is None:
            now = time.monotonic()

        if self._last_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(0.005, min(0.25, now - self._last_time))
        self._last_time = now

        if abs(error) <= self.deadband:
            self._integral *= 0.80
            self._prev_error = 0.0
            self._filtered_d = 0.0
            self.last_p = 0.0
            self.last_i = 0.0
            self.last_d = 0.0
            self.last_output = 0.0
            return 0.0

        effective_error = (
            error - self.deadband if error > 0 else error + self.deadband
        )

        if self._prev_error is not None and (effective_error * self._prev_error < 0):
            self._integral = 0.0

        self.last_p = self.kp * effective_error

        self._integral += effective_error * dt
        self._integral = max(
            -self.integral_limit, min(self.integral_limit, self._integral)
        )
        self.last_i = self.ki * self._integral

        if error_rate is not None:
            raw_d = float(error_rate)
        elif self._prev_error is None:
            raw_d = 0.0
        else:
            raw_d = (effective_error - self._prev_error) / dt
        self._filtered_d = (
            self.d_filter_alpha * raw_d + (1.0 - self.d_filter_alpha) * self._filtered_d
        )
        self.last_d = self.kd * self._filtered_d
        self._prev_error = effective_error

        output = self.last_p + self.last_i + self.last_d
        output = max(self.min_out, min(self.max_out, output))
        self.last_output = output
        return output


# ESP32 states in which it refuses at least one direction of the wheels
ESP_BLOCKED_STATES = ("OBSTACLE", "SENSOR_ERR", "WATCHDOG", "SIM_OBSTACLE", "ESP_DISCONNECTED", "ESP_RX_TIMEOUT")
TURN_RELEASE_CM = 7         # Same release margin as in the ESP32 (stop + 7 cm)
TURN_RELEASE_S = 0.35       # The way has to stay clear this long before a turn is tried again
REACQUIRE_LOOK_HITS = 2     # Detections in a row that count as "the person is back" for the search
REACQUIRE_DRIVE_HITS = 3    # ... and for driving forward again


class DualPIDCartController:
    """
    Angular PID steers on the horizontal target offset (cx - frame centre); linear PID drives
    on box-height error to keep the operator at 1.0-1.5 m. Output is slew-limited and clamped
    by the front/rear ultrasonic sensors.
    """

    def __init__(self, config: CartConfig = CONFIG) -> None:
        self.cfg = config

        self.steering_pid = PIDController(
            kp=self.cfg.steer_kp,
            ki=self.cfg.steer_ki,
            kd=self.cfg.steer_kd,
            min_out=-self.cfg.steer_max_pwm,
            max_out=self.cfg.steer_max_pwm,
            deadband=self.cfg.steer_deadband_px,
            integral_limit=120.0,
        )

        self.speed_pid = PIDController(
            kp=self.cfg.speed_kp,
            ki=self.cfg.speed_ki,
            kd=self.cfg.speed_kd,
            min_out=-self.cfg.speed_max_reverse_pwm,
            max_out=self.cfg.speed_max_forward_pwm,
            deadband=0.0,
            integral_limit=100.0,
        )

        self._smooth_linear: float = 0.0
        self._smooth_angular: float = 0.0
        self._last_seen_time: Optional[float] = None
        self._occlusion_active: bool = False
        self._hold_linear: float = 0.0
        self._hold_angular: float = 0.0
        self._in_hold_band: bool = False
        self._prev_dist_err_m: Optional[float] = None
        self._prev_dist_time: Optional[float] = None
        self._filtered_dist_rate: float = 0.0
        self.status_reason: str = "IDLE"

        # Search state (optional PASS_CORNER -> stepped LOOK_TURN / LOOK_PAUSE)
        self._last_exit_dir: int = 0          # -1 (left), +1 (right), 0 (none)
        self._exit_sure: bool = False         # The target was on its way out of the picture: search at once
        self._center_stable_since: Optional[float] = None
        self._search_start: float = 0.0
        self._nav_state: str = "NONE"         # "NONE" | "PASS_CORNER" | "LOOK_TURN" | "LOOK_PAUSE" | "DONE"
        self._nav_phase_start: float = 0.0
        self._look_step_accum_deg: float = 0.0
        self._look_total_accum_deg: float = 0.0
        self._prev_search_time: Optional[float] = None
        self._look_turn_time_s: float = 0.0   # Turning time of the whole search
        self._look_step_time_s: float = 0.0   # Turning time of the current step
        self._search_open: bool = False       # Budgets of the last search still count
        self._search_blocked_since: Optional[float] = None
        self._search_blocks: int = 0
        self._reacquire: bool = True          # The person was lost: one lucky frame is not enough to drive
        # A turn on the spot needs both wheel directions, so one blocked side blocks all of it
        self._turn_block: str = ""            # "" | "FRONT" | "REAR" | "ESP32"
        self._turn_clear_since: Optional[float] = None
        self._yaw_source: str = "NONE"        # How the last turn was measured: "VISUAL" | "TIMER" | "NONE"

        # In-place pivot: one burst metered by the measured yaw, then a pause for a fresh frame
        self._pivot_state: str = "NONE"       # "NONE" | "TURN" | "SETTLE"
        self._pivot_dir: int = 0
        self._pivot_goal_deg: float = 0.0
        self._pivot_yaw_deg: float = 0.0
        self._pivot_rate_deg_s: float = 0.0
        self._pivot_start: float = 0.0
        self._pivot_prev_time: float = 0.0
        self._pivot_fails: int = 0            # Bursts in a row that did not move the cart
        self._drive_since: Optional[float] = None
        self._drive_boost: float = 0.0

    def is_look_search_active(self) -> bool:
        return self._nav_state in ("LOOK_TURN", "LOOK_PAUSE")

    def needs_visual_yaw(self) -> bool:
        """True while the camera has to measure how far the cart itself has turned."""
        return self.is_look_search_active() or self._pivot_state == "TURN"

    def reset(self) -> None:
        self.steering_pid.reset()
        self.speed_pid.reset()
        self._smooth_linear = 0.0
        self._smooth_angular = 0.0
        self._last_seen_time = None
        self._occlusion_active = False
        self._hold_linear = 0.0
        self._hold_angular = 0.0
        self._in_hold_band = False
        self._prev_dist_err_m = None
        self._prev_dist_time = None
        self._filtered_dist_rate = 0.0
        self._last_exit_dir = 0
        self._exit_sure = False
        self._center_stable_since = None
        self._search_start = 0.0
        self._nav_state = "NONE"
        self._nav_phase_start = 0.0
        self._look_step_accum_deg = 0.0
        self._look_total_accum_deg = 0.0
        self._prev_search_time = None
        self._look_turn_time_s = 0.0
        self._look_step_time_s = 0.0
        self._search_open = False
        self._search_blocked_since = None
        self._search_blocks = 0
        self._reacquire = True
        self._turn_block = ""
        self._turn_clear_since = None
        self._pivot_state = "NONE"
        self._pivot_fails = 0
        self._drive_since = None
        self._drive_boost = 0.0
        self.status_reason = "STOPPED"

    def sync_from_config(self) -> None:
        """Copies PID gains and limits from self.cfg (after reset or bulk settings update)."""
        self.steering_pid.kp = float(self.cfg.steer_kp)
        self.steering_pid.ki = float(self.cfg.steer_ki)
        self.steering_pid.kd = float(self.cfg.steer_kd)
        self.steering_pid.deadband = float(self.cfg.steer_deadband_px)
        self.steering_pid.min_out = -float(self.cfg.steer_max_pwm)
        self.steering_pid.max_out = float(self.cfg.steer_max_pwm)

        self.speed_pid.kp = float(self.cfg.speed_kp)
        self.speed_pid.ki = float(self.cfg.speed_ki)
        self.speed_pid.kd = float(self.cfg.speed_kd)
        self.speed_pid.min_out = -float(self.cfg.speed_max_reverse_pwm)
        self.speed_pid.max_out = float(self.cfg.speed_max_forward_pwm)

    def update_gains(self, **kwargs: Any) -> None:
        """Applies any subset of the CartConfig settings and syncs the PIDs."""
        if "target_box_height" in kwargs and "target_box_height_px" not in kwargs:
            kwargs["target_box_height_px"] = kwargs.pop("target_box_height")
        for key, val in kwargs.items():
            if val is None:
                continue
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, val)
        self.sync_from_config()

    @staticmethod
    def _slew_limit(current: float, target: float, accel_step: float, decel_step: float) -> float:
        diff = target - current
        step = decel_step if (abs(target) < abs(current) or target * current < 0) else accel_step
        if abs(diff) <= step:
            return target
        return current + step if diff > 0 else current - step

    def _note_exit_side(
        self, now: float, cx: int, box_width: int, vx: float, bearing_deg: float, rate_deg_s: float
    ) -> None:
        """
        Remembers where to look if the target disappears right now. With a 36 deg lens a quick side
        step is seen only 2-4 times, often never at the edge, so the last motion decides, not only
        the edge. The newest motion always wins over an older one (a feint to the other side).
        """
        width = float(self.cfg.frame_width)
        half_box = 0.5 * float(max(0, box_width))
        half_fov = 0.5 * max(20.0, min(130.0, float(self.cfg.camera_hfov_deg)))
        ahead_deg = bearing_deg + rate_deg_s * 0.7
        side, sure = 0, False
        if (cx <= 60 or cx - half_box <= 6) and vx < -20.0:
            side, sure = -1, True
        elif (cx >= width - 60 or cx + half_box >= width - 6) and vx > 20.0:
            side, sure = 1, True
        elif abs(rate_deg_s) >= 6.0 and abs(ahead_deg) >= 0.6 * half_fov and ahead_deg * rate_deg_s > 0.0:
            side, sure = (1 if ahead_deg > 0.0 else -1), True
        elif abs(rate_deg_s) >= 3.0 and abs(ahead_deg) >= 0.3 * half_fov and ahead_deg * rate_deg_s > 0.0:
            side = 1 if ahead_deg > 0.0 else -1
        # No motion, no side: someone who stands still and drops out for a second is still there

        if side != 0:
            self._last_exit_dir = side
            self._exit_sure = sure
            self._center_stable_since = None
        elif self._center_stable_since is None:
            self._center_stable_since = now
        elif (now - self._center_stable_since) >= 0.5:
            self._last_exit_dir = 0  # Calmly in the middle again: the old side means nothing
            self._exit_sure = False

    def _update_turn_block(self, d1_front: int, d2_rear: int, esp_state: str, now: float) -> None:
        """
        Remembers which side keeps the cart from turning on the spot. The ESP32 holds its stop up to
        stop + 7 cm, so the release here is not earlier than there. Zeros from a lost link block too.
        """
        stop_cm = int(self.cfg.obstacle_stop_cm)
        if d1_front <= stop_cm:
            side = "FRONT"
        elif d2_rear <= stop_cm:
            side = "REAR"
        elif esp_state in ESP_BLOCKED_STATES:
            side = "ESP32"
        else:
            side = ""
        if side:
            self._turn_block = side
            self._turn_clear_since = None
        elif self._turn_block:
            if min(d1_front, d2_rear) < stop_cm + TURN_RELEASE_CM:
                self._turn_clear_since = None
            elif self._turn_clear_since is None:
                self._turn_clear_since = now
            elif now - self._turn_clear_since >= TURN_RELEASE_S:
                self._turn_block = ""

    def _end_search(self) -> None:
        self._nav_state = "DONE"
        self._last_exit_dir = 0
        self._search_blocked_since = None

    def _begin_look_turn(self, now: float) -> None:
        self._nav_state = "LOOK_TURN"
        self._nav_phase_start = now
        self._look_step_accum_deg = 0.0
        self._look_step_time_s = 0.0

    def _forward_boost(self, now: float, dt: float) -> float:
        """
        Extra PWM while the cart is told to drive but the distance does not shrink: a loaded cart
        that needs more than drive_min_pwm to break away, or an operator walking faster.
        """
        if self._drive_since is None:
            self._drive_since = now
            self._drive_boost = 0.0
        if self._filtered_dist_rate < -0.05:
            self._drive_boost = max(0.0, self._drive_boost - 150.0 * dt)
        elif (now - self._drive_since) >= 0.5:
            self._drive_boost = min(120.0, self._drive_boost + 120.0 * dt)
        return self._drive_boost

    def _pivot_command(
        self,
        e_pred_deg: float,
        now: float,
        yaw_deg: Optional[float],
        yaw_response: float,
        threshold_deg: float,
    ) -> float:
        """
        In-place turn towards the target. The camera bearing is ~0.15 s old, so steering by it at
        full power swings past the target and back. One burst is therefore metered by the yaw that
        the camera measures frame to frame, and the bearing is looked at again after a standstill.
        """
        if self._pivot_state == "SETTLE":
            stuck = self._pivot_fails >= 2
            if (now - self._pivot_start) < (3.0 if stuck else float(self.cfg.pivot_settle_s)):
                self.status_reason = "PIVOT_STALLED" if stuck else "PIVOT_SETTLE"
                return 0.0
            self._pivot_state = "NONE"

        if self._pivot_state == "NONE":
            if abs(e_pred_deg) <= threshold_deg:
                return 0.0
            self._pivot_state = "TURN"
            self._pivot_dir = 1 if e_pred_deg > 0.0 else -1
            self._pivot_goal_deg = abs(e_pred_deg)
            self._pivot_yaw_deg = 0.0
            self._pivot_rate_deg_s = 0.0
            self._pivot_start = now
            self._pivot_prev_time = now

        elapsed = now - self._pivot_start
        dt = max(0.0, min(0.25, now - self._pivot_prev_time))
        self._pivot_prev_time = now
        if dt > 0.0:
            measured = yaw_deg is not None and yaw_response >= 0.12
            self._yaw_source = "VISUAL" if measured else "TIMER"
            if measured:
                step_deg = max(0.0, self._pivot_dir * float(yaw_deg))
            else:  # Blurred or empty picture: fall back to the typical turn rate after the ramp-up
                step_deg = float(self.cfg.search_turn_rate_deg_s) * dt if elapsed > 0.30 else 0.0
            self._pivot_yaw_deg += step_deg
            self._pivot_rate_deg_s += 0.5 * (step_deg / dt - self._pivot_rate_deg_s)

        coast_deg = self._pivot_rate_deg_s * float(self.cfg.pivot_stop_lead_s)
        if (
            self._pivot_yaw_deg + coast_deg >= self._pivot_goal_deg
            or elapsed >= float(self.cfg.pivot_max_s)
        ):
            # Wheels that cannot turn the cart get long breaks, so the motors and L298N do not cook
            self._pivot_fails = self._pivot_fails + 1 if self._pivot_yaw_deg < 3.0 else 0
            self._pivot_state = "SETTLE"
            self._pivot_start = now
            self._smooth_angular = 0.0  # The ESP32 ramp is enough to stop gently
            self.status_reason = "PIVOT_SETTLE"
            return 0.0

        turn_min = float(self.cfg.turn_min_pwm)
        turn_max = max(turn_min, float(self.cfg.turn_max_pwm))
        mag = turn_min + float(self.cfg.steer_kp_deg) * max(
            0.0, self._pivot_goal_deg - float(self.cfg.pivot_threshold_deg)
        )
        if getattr(self.cfg, "ai_full_power_mode", False) or (elapsed > 0.6 and self._pivot_yaw_deg < 2.0):
            mag = turn_max  # Not turning at the calibrated threshold (load, carpet): give everything
        self.status_reason = "PIVOT_TO_TARGET"
        return math.copysign(min(turn_max, mag), self._pivot_dir)

    def compute_auto_command(
        self,
        detected: bool,
        cx: int,
        cy: int,
        box_height: int,
        sensors_cm: Tuple[int, int, int, int],
        vx: Optional[float] = None,
        v_box_height: Optional[float] = None,
        now: Optional[float] = None,
        posture_state: str = "STANDING",
        sensor_bypass: bool = False,
        distance_m: Optional[float] = None,
        v_distance_mps: Optional[float] = None,
        distance_source: str = "CAMERA",
        bearing_deg: Optional[float] = None,
        visual_yaw_deg: Optional[float] = None,
        visual_yaw_response: float = 0.0,
        box_width: int = 0,
        distance_conflict: bool = False,
        front_object: bool = False,
        track_hits: Optional[int] = None,
        esp_state: str = "",
    ) -> Tuple[int, int, Dict[str, Any]]:
        """
        Calculates (left_pwm, right_pwm, debug_metrics) in AUTO AI mode.
        sensors_cm = (D1_front, D2_rear, D3_left, D4_right) in centimeters.
        distance_conflict: D1 and the camera contradict each other, do not drive towards the person.
        front_object: D1 sees something in front of the person; it slows and stops the cart as any
        obstacle, and the cart must not push harder because the distance does not shrink.
        track_hits: detections in a row (None = unknown, taken as confirmed).
        esp_state: last state from <STAT>, "" when there is none.
        """
        if now is None:
            now = time.monotonic()
        d1_front, d2_rear, d3_left, d4_right = sensors_cm
        if sensor_bypass:
            self._turn_block = ""
        else:
            self._update_turn_block(d1_front, d2_rear, esp_state, now)
        self._yaw_source = "NONE"
        limits: List[str] = []  # Every protection that is active in this tick, for the telemetry

        frame_center_x = self.cfg.frame_width // 2
        error_x = 0.0
        error_h = 0.0
        dist_err_m = 0.0
        e_deg = 0.0
        e_pred_deg = 0.0
        used_source = distance_source if distance_source else "CAMERA"
        fused_dist_m = (
            float(distance_m)
            if (distance_m is not None and distance_m > 0.0)
            else (round(self.cfg.distance_calib_k / max(30.0, float(box_height)), 3) if box_height > 20 else 0.0)
        )

        if detected and (box_height > 20 or fused_dist_m > 0.0):
            self._last_seen_time = now
            self._occlusion_active = False
            if self._nav_state == "LOOK_TURN":
                # Found while the cart was still spinning: stop and look again before turning
                self._smooth_angular = 0.0
                self._pivot_state = "SETTLE"
                self._pivot_start = now
            self._nav_state = "NONE"
            self._look_step_accum_deg = 0.0
            self._prev_search_time = None
            self._search_blocked_since = None
            hits = REACQUIRE_DRIVE_HITS if track_hits is None else int(track_hits)
            reacquiring = self._reacquire
            if hits >= REACQUIRE_LOOK_HITS:
                self._search_open = False  # Really back: the next search starts with full budgets
                self._look_total_accum_deg = 0.0
                self._look_turn_time_s = 0.0
                self._search_blocks = 0
            if hits >= REACQUIRE_DRIVE_HITS:
                self._reacquire = False

            offset_x = cx - frame_center_x
            vx_val = float(vx) if vx is not None else 0.0

            # Predicted bearing angle (deg) and rate from camera geometry
            error_x = float(offset_x)
            half_w = max(1.0, float(self.cfg.frame_width) * 0.5)
            hfov_rad = math.radians(max(20.0, min(130.0, float(self.cfg.camera_hfov_deg))))
            focal_px = half_w / math.tan(hfov_rad * 0.5)
            u_norm = error_x / max(1.0, focal_px)
            e_deg = float(bearing_deg) if bearing_deg is not None else math.degrees(math.atan(u_norm))
            rate_deg_s = math.degrees(vx_val / (max(1.0, focal_px) * (1.0 + u_norm * u_norm)))
            e_pred_deg = e_deg + rate_deg_s * float(self.cfg.steer_lead_s)
            if hits >= REACQUIRE_LOOK_HITS:
                self._note_exit_side(now, cx, box_width, vx_val, e_deg, rate_deg_s)
                half_fov = 0.5 * max(20.0, min(130.0, float(self.cfg.camera_hfov_deg)))
                if reacquiring and abs(e_deg) >= 0.3 * half_fov and e_deg * self._last_exit_dir < 0.0:
                    # Found again on the other side: the side of the old search is out of date
                    self._last_exit_dir = 1 if e_deg > 0.0 else -1
                    self._exit_sure = False
            raw_angular = 0.0

            # Distance: meter-based proportional-derivative controller with deadband & deadzone linearization
            dist_unknown = distance_source == "UNKNOWN"
            if dist_unknown:
                eff_dist_m = float(self.cfg.follow_distance_m)  # Turn towards the target, do not drive
                used_source = "UNKNOWN"
            elif distance_m is not None and distance_m > 0.0:
                eff_dist_m = float(distance_m)
                used_source = distance_source if distance_source else "CAMERA"
            else:
                cam_dist_m = self.cfg.distance_calib_k / max(30.0, float(box_height))
                eff_dist_m = cam_dist_m
                used_source = "CAMERA"
                if (
                    not sensor_bypass
                    and abs(offset_x) <= 135
                    and self.cfg.obstacle_stop_cm <= d1_front <= 240
                ):
                    us_dist_m = d1_front / 100.0
                    if abs(us_dist_m - cam_dist_m) <= 0.60:
                        eff_dist_m = 0.40 * cam_dist_m + 0.60 * us_dist_m
                        used_source = "FUSED_US"
            fused_dist_m = round(eff_dist_m, 2)
            distance_source = used_source

            err_m = eff_dist_m - float(self.cfg.follow_distance_m)
            dist_err_m = err_m
            error_h = err_m * 100.0  # Telemetry compat (cm error)
            half_band = float(self.cfg.follow_band_m) * 0.5
            hyst = 0.10 if self._in_hold_band else 0.0

            # Compute smoothed distance rate (m/s)
            if self._prev_dist_time is None:
                dt_dist = 1.0 / 30.0
            else:
                dt_dist = max(0.005, min(0.25, now - self._prev_dist_time))
            if v_distance_mps is not None:
                raw_rate = float(v_distance_mps)
            elif self._prev_dist_err_m is not None:
                raw_rate = (err_m - self._prev_dist_err_m) / dt_dist
            else:
                raw_rate = 0.0
            self._filtered_dist_rate = 0.35 * raw_rate + 0.65 * self._filtered_dist_rate
            self._prev_dist_err_m = err_m
            self._prev_dist_time = now

            ttc_looming = (
                (v_distance_mps is not None and float(v_distance_mps) < -0.90)
                or (
                    v_box_height is not None
                    and box_height > 20
                    and (float(v_box_height) / float(max(box_height, 30))) > 0.55
                )
            )

            # CLIPPED_NEAR no longer halts movement; only CROUCHED holds position
            if posture_state == "CROUCHED":
                self._in_hold_band = False
                self.speed_pid.reset()
                raw_linear = 0.0
                self.status_reason = f"POSTURE_HOLD ({posture_state})"
            elif ttc_looming and err_m > -half_band:
                self._in_hold_band = False
                self.speed_pid.reset()
                raw_linear = 0.0
                self.status_reason = "TTC_LOOMING_BRAKE"
            elif abs(err_m) <= (half_band + hyst):
                self._in_hold_band = True
                self.speed_pid.reset()
                raw_linear = 0.0
                self.status_reason = (
                    f"TARGET_DIST_OK ({used_source})" if used_source != "CAMERA" else "TARGET_DIST_OK"
                )
            elif err_m > 0.0:
                self._in_hold_band = False
                eff_err = err_m - half_band
                max_pwm = float(self.cfg.speed_max_forward_pwm)
                if getattr(self.cfg, "ai_full_power_mode", False):
                    # 4WD full-power AI drive: eliminates weak start/stop stutter on heavy chassis
                    raw_linear = max_pwm
                    self.speed_pid.last_p = round(eff_err, 3)
                    self.speed_pid.last_i = 0.0
                    self.speed_pid.last_d = round(self._filtered_dist_rate, 3)
                    self.speed_pid.last_output = 1.0
                    self.status_reason = (
                        f"FOLLOWING ({used_source})" if used_source != "CAMERA" else "FOLLOWING_FORWARD"
                    )
                else:
                    v_norm = float(self.cfg.kp_lin) * eff_err + float(self.cfg.kd_lin) * self._filtered_dist_rate
                    v_norm = max(0.0, min(1.0, v_norm))
                    self.speed_pid.last_p = round(float(self.cfg.kp_lin) * eff_err, 3)
                    self.speed_pid.last_i = 0.0
                    self.speed_pid.last_d = round(float(self.cfg.kd_lin) * self._filtered_dist_rate, 3)
                    self.speed_pid.last_output = round(v_norm, 3)
                    if v_norm > 0.0 or eff_err > 0.10:
                        min_pwm = min(max_pwm, float(self.cfg.drive_min_pwm))
                        raw_linear = min_pwm + (max_pwm - min_pwm) * v_norm
                        if front_object or d1_front < self.cfg.obstacle_stop_cm + 7:
                            self._drive_since = None  # Never build up thrust against an obstacle
                            self._drive_boost = 0.0
                        else:
                            raw_linear = min(max_pwm, raw_linear + self._forward_boost(now, dt_dist))
                        self.status_reason = (
                            f"FOLLOWING ({used_source})" if used_source != "CAMERA" else "FOLLOWING_FORWARD"
                        )
                    else:
                        # Closing in fast right before the band: roll out and wait in the wide band
                        self._in_hold_band = True
                        raw_linear = 0.0
                        self.status_reason = "HOLDING_DISTANCE"
            else:
                # Target closer than follow_distance_m - half_band
                self._in_hold_band = False
                max_rev = float(self.cfg.speed_max_reverse_pwm)
                if max_rev > 0.0:
                    eff_err = abs(err_m) - half_band
                    v_rev = float(self.cfg.kp_lin) * eff_err - float(self.cfg.kd_lin) * self._filtered_dist_rate
                    v_rev = max(0.0, min(1.0, v_rev))
                    if v_rev > 0.0:
                        min_pwm = float(self.cfg.min_effective_pwm)
                        raw_linear = -(min_pwm + (max_rev - min_pwm) * v_rev)
                        self.status_reason = "TOO_CLOSE_BACKING_OFF"
                    else:
                        raw_linear = 0.0
                        self.status_reason = "TOO_CLOSE_HOLD"
                else:
                    raw_linear = 0.0
                    self.status_reason = "TOO_CLOSE_HOLD"

            if raw_linear > 0.0 and distance_conflict:
                raw_linear = 0.0
                self.status_reason = f"DISTANCE_CONFLICT_HOLD ({d1_front}cm)"
            if raw_linear > 0.0 and self._reacquire:
                raw_linear = 0.0
                self.status_reason = f"REACQUIRE_CONFIRM ({hits})"
            if raw_linear <= 0.0:
                self._drive_since = None
                self._drive_boost = 0.0
            if dist_unknown:
                self.status_reason = "DISTANCE_UNKNOWN_HOLD"

            # Proportional bearing steering:
            # - While moving (raw_linear > 0): curve mix capped at ±k_curve * linear so inner track never reverses
            # - While stationary (raw_linear == 0): metered pivot when |e_pred| > pivot_threshold_deg
            deadband_deg = float(self.cfg.steer_deadband_deg)
            kp_deg = float(self.cfg.steer_kp_deg)
            if abs(e_pred_deg) <= deadband_deg:
                e_eff_deg = 0.0
            else:
                e_eff_deg = e_pred_deg - deadband_deg if e_pred_deg > 0.0 else e_pred_deg + deadband_deg

            if posture_state == "CROUCHED" or self.status_reason == "TTC_LOOMING_BRAKE":
                raw_angular = 0.0
                self._pivot_state = "NONE"
            elif raw_linear > 0.0:
                self._pivot_state = "NONE"
                if getattr(self.cfg, "ai_full_power_mode", False):
                    # Outer track stays at 100% (raw_linear), inner track slows down proportionally
                    # from 100% toward 0 without reversing (W+A / W+D feel for 4WD skid-steer)
                    max_delta = float(self.cfg.k_curve) * raw_linear
                    delta = min(max_delta, abs(2.0 * kp_deg * e_eff_deg))
                    if delta > 0.0:
                        raw_linear = raw_linear - (delta * 0.5)
                        raw_angular = math.copysign(delta * 0.5, e_eff_deg)
                    else:
                        raw_angular = 0.0
                else:
                    max_curve_ang = float(self.cfg.k_curve) * raw_linear
                    raw_angular = max(-max_curve_ang, min(max_curve_ang, kp_deg * e_eff_deg))
            elif raw_linear == 0.0 and self._reacquire and hits < REACQUIRE_LOOK_HITS:
                raw_angular = 0.0  # Wait for the second look before turning towards a single detection
                if self._pivot_state == "TURN":
                    self._pivot_state = "NONE"
            elif raw_linear == 0.0:
                # A person cut off by the edge of the picture has no distance, and the visible half
                # makes the bearing look smaller: turn earlier instead of waiting there for good
                threshold_deg = float(self.cfg.pivot_threshold_deg) * (0.6 if dist_unknown else 1.0)
                if self._turn_block:
                    raw_angular = 0.0
                    if self._pivot_state == "TURN":
                        self._pivot_state = "NONE"
                    if abs(e_pred_deg) > threshold_deg:
                        self.status_reason = f"PIVOT_BLOCKED_{self._turn_block}"
                else:
                    raw_angular = self._pivot_command(
                        e_pred_deg, now, visual_yaw_deg, visual_yaw_response, threshold_deg
                    )
            else:
                raw_angular = 0.0
                self._pivot_state = "NONE"

            self.steering_pid.last_p = round(kp_deg * e_eff_deg, 1)
            self.steering_pid.last_i = 0.0
            self.steering_pid.last_d = 0.0
            self.steering_pid.last_output = round(raw_angular, 1)

            self._hold_linear = raw_linear
            self._hold_angular = raw_angular
        else:
            self._pivot_state = "NONE"
            self._drive_since = None
            self._drive_boost = 0.0
            lost_elapsed = (
                (now - self._last_seen_time)
                if self._last_seen_time is not None
                else float("inf")
            )
            calm_s = float(self.cfg.target_lost_timeout_s)
            if self._exit_sure and self._last_exit_dir != 0:
                calm_s = min(calm_s, float(self.cfg.search_quick_start_s))
            if lost_elapsed < calm_s:
                # Calm loss window: linear smoothly ramps down to 0, steering stays stationary
                self._occlusion_active = True
                tau = max(0.05, float(self.cfg.occlusion_decay_tau_s))
                decay = math.exp(-lost_elapsed / tau)
                raw_linear = self._hold_linear * decay
                raw_angular = 0.0
                self._prev_search_time = now
                self.status_reason = f"OCCLUSION_HOLD ({lost_elapsed:.2f}s)"
            elif self._last_exit_dir != 0 and self._nav_state != "DONE":
                self._occlusion_active = False
                self._reacquire = True
                self._center_stable_since = None  # Time without the person is not "calm in the middle"
                self.steering_pid.reset()
                self.speed_pid.reset()
                turn_dir = self._last_exit_dir  # -1 = left, +1 = right
                side_cm = d3_left if turn_dir < 0 else d4_right
                dir_label = "LEFT" if turn_dir < 0 else "RIGHT"
                dt_s = 0.033 if self._prev_search_time is None else max(0.0, min(0.25, now - self._prev_search_time))
                self._prev_search_time = now

                if self._nav_state == "NONE":
                    if not self._search_open:
                        self._search_open = True
                        self._search_start = now
                        self._look_total_accum_deg = 0.0
                        self._look_turn_time_s = 0.0
                        self._search_blocks = 0
                    self._look_step_accum_deg = 0.0
                    if (
                        self.cfg.corner_search_enabled
                        and (not sensor_bypass)
                        and (side_cm <= self.cfg.corner_wall_cm)
                        and (d1_front >= self.cfg.obstacle_stop_cm + 8)
                    ):
                        self._nav_state = "PASS_CORNER"
                        self._nav_phase_start = now
                    else:
                        self._begin_look_turn(now)

                if self._nav_state == "PASS_CORNER":
                    pass_elapsed = now - self._nav_phase_start
                    front_blocked = (not sensor_bypass) and (d1_front < self.cfg.obstacle_stop_cm + 6)
                    if (
                        sensor_bypass
                        or side_cm >= self.cfg.corner_clear_cm
                        or pass_elapsed >= self.cfg.corner_pass_max_s
                        or front_blocked
                    ):
                        self._begin_look_turn(now)
                    else:
                        raw_linear = float(self.cfg.corner_pass_pwm)
                        raw_angular = (-turn_dir * 16.0) if side_cm < self.cfg.corner_wall_cm else 0.0
                        self.status_reason = f"PASS_CORNER_{dir_label} ({side_cm}cm)"

                if (now - self._search_start) >= float(self.cfg.search_max_s):
                    # Also ends a search that stands blocked: it must not start turning minutes later
                    self._end_search()

                if self._nav_state == "LOOK_TURN":
                    side_blocked = (not sensor_bypass) and min(d3_left, d4_right) < 20
                    if side_blocked or self._turn_block:
                        # Nothing turns, so neither the angle nor the turning time grows
                        raw_linear = 0.0
                        raw_angular = 0.0
                        self._smooth_linear = 0.0
                        self._smooth_angular = 0.0
                        if self._search_blocked_since is None:
                            self._search_blocked_since = now
                            self._search_blocks += 1
                        self.status_reason = (
                            f"SEARCH_LOOK_BLOCKED_SIDE ({min(d3_left, d4_right)}cm)"
                            if side_blocked
                            else f"SEARCH_LOOK_BLOCKED_{self._turn_block}"
                        )
                        if (
                            now - self._search_blocked_since >= float(self.cfg.search_blocked_max_s)
                            or self._search_blocks > int(self.cfg.search_blocked_max_count)
                        ):
                            self._end_search()
                            self.status_reason = "TARGET_LOST"
                    else:
                        if self._search_blocked_since is not None:
                            self._search_blocked_since = None
                            self._begin_look_turn(now)
                        yaw_measured = visual_yaw_deg is not None and visual_yaw_response >= 0.12
                        self._yaw_source = "VISUAL" if yaw_measured else "TIMER"
                        if yaw_measured:
                            dyaw = abs(float(visual_yaw_deg))
                        else:
                            dyaw = dt_s * float(self.cfg.search_turn_rate_deg_s)
                        self._look_step_accum_deg += dyaw
                        self._look_total_accum_deg += dyaw
                        self._look_turn_time_s += dt_s
                        self._look_step_time_s += dt_s
                        # Wheels get full PWM but the picture stands still: do not grind the motors
                        stalled = (
                            yaw_measured
                            and self._look_step_time_s >= 1.0
                            and self._look_step_accum_deg < 3.0
                        )

                        if (
                            self._look_total_accum_deg >= float(self.cfg.search_max_deg)
                            or self._look_turn_time_s >= float(self.cfg.search_turn_budget_s)
                            or stalled
                        ):
                            self._end_search()
                            raw_linear = 0.0
                            raw_angular = 0.0
                            self.status_reason = "TARGET_LOST"
                        elif self._look_step_accum_deg >= float(self.cfg.search_step_deg):
                            self._look_step_accum_deg = 0.0
                            self._smooth_angular = 0.0
                            self._nav_state = "LOOK_PAUSE"
                            self._nav_phase_start = now
                            raw_linear = 0.0
                            raw_angular = 0.0
                            self.status_reason = f"SEARCH_LOOK_PAUSE_{dir_label} ({self._look_total_accum_deg:.0f}°)"
                        else:
                            turn_pwm = max(float(self.cfg.turn_min_pwm), float(self.cfg.turn_max_pwm))
                            raw_linear = 0.0
                            raw_angular = float(turn_dir * turn_pwm)
                            self.status_reason = f"SEARCH_LOOK_{dir_label} ({self._look_total_accum_deg:.0f}°)"
                elif self._nav_state == "LOOK_PAUSE":
                    if visual_yaw_deg is not None and visual_yaw_response >= 0.12:
                        self._look_total_accum_deg += abs(float(visual_yaw_deg))  # Coasting counts too
                    raw_linear = 0.0
                    raw_angular = 0.0
                    if (now - self._nav_phase_start) >= float(self.cfg.search_pause_s):
                        self._begin_look_turn(now)
                        self.status_reason = f"SEARCH_LOOK_{dir_label} ({self._look_total_accum_deg:.0f}°)"
                    else:
                        self.status_reason = f"SEARCH_LOOK_PAUSE_{dir_label} ({self._look_total_accum_deg:.0f}°)"
                elif self._nav_state == "DONE":
                    raw_linear = 0.0
                    raw_angular = 0.0
                    self.status_reason = "TARGET_LOST"
            else:
                self._occlusion_active = False
                self._reacquire = True
                self._center_stable_since = None
                self._hold_linear = 0.0
                self._hold_angular = 0.0
                raw_linear = 0.0
                raw_angular = 0.0
                self.steering_pid.reset()
                self.speed_pid.reset()
                self._prev_search_time = None
                self.status_reason = "TARGET_LOST"

        base_reason = self.status_reason
        asked_linear, asked_angular = raw_linear, raw_angular
        if "CONFLICT" in base_reason:
            limits.append("DISTANCE_CONFLICT")
        if "REACQUIRE" in base_reason:
            limits.append("REACQUIRE")
        if self._turn_block:
            limits.append(f"TURN_BLOCK_{self._turn_block}")

        # Ultrasonic obstacle limits (skipped when bench sensor_bypass is active)
        if not sensor_bypass:
            if d1_front <= self.cfg.obstacle_stop_cm:
                limits.append("FRONT_STOP")
                if raw_linear > 0:
                    raw_linear = 0.0
                if self._smooth_linear > 0:
                    self._smooth_linear = 0.0
                self.status_reason = f"OBSTACLE_FRONT_STOP ({d1_front}cm <= {self.cfg.obstacle_stop_cm}cm)"
            elif d1_front < self.cfg.obstacle_slow_cm and raw_linear > 0 and self._nav_state != "PASS_CORNER":
                scale = (d1_front - self.cfg.obstacle_stop_cm) / float(
                    max(1, self.cfg.obstacle_slow_cm - self.cfg.obstacle_stop_cm)
                )
                raw_linear *= max(0.0, min(1.0, scale))
                limits.append("FRONT_SLOW")
                self.status_reason = f"OBSTACLE_SLOWDOWN ({d1_front}cm)"

            if d2_rear <= self.cfg.obstacle_stop_cm:
                limits.append("REAR_STOP")
                if raw_linear < 0:
                    raw_linear = 0.0
                if self._smooth_linear < 0:
                    self._smooth_linear = 0.0
                if "OBSTACLE_FRONT" not in self.status_reason:
                    self.status_reason = f"OBSTACLE_REAR_STOP ({d2_rear}cm <= {self.cfg.obstacle_stop_cm}cm)"

            # Steer slightly away from a close side wall when moving forward
            if min(d3_left, d4_right) < 20 and self._nav_state == "LOOK_TURN":
                limits.append("SIDE_STOP")
            if raw_linear > 15.0 and self._nav_state == "NONE":
                if min(d3_left, d4_right) < self.cfg.side_nudge_cm and d3_left != d4_right:
                    limits.append("SIDE_NUDGE")
                if d3_left < self.cfg.side_nudge_cm and d3_left < d4_right:
                    raw_angular += 28.0 * (1.0 - d3_left / float(max(1, self.cfg.side_nudge_cm)))
                elif d4_right < self.cfg.side_nudge_cm and d4_right < d3_left:
                    raw_angular -= 28.0 * (1.0 - d4_right / float(max(1, self.cfg.side_nudge_cm)))

        # Slew-rate limiting
        self._smooth_linear = self._slew_limit(
            self._smooth_linear,
            raw_linear,
            self.cfg.soft_ramp_accel_step,
            self.cfg.soft_ramp_decel_step,
        )
        self._smooth_angular = self._slew_limit(
            self._smooth_angular,
            raw_angular,
            self.cfg.soft_ramp_accel_step * 1.4,
            self.cfg.soft_ramp_decel_step * 1.5,
        )

        # Differential drive mixing
        left_f = self._smooth_linear + self._smooth_angular
        right_f = self._smooth_linear - self._smooth_angular

        peak = max(abs(left_f), abs(right_f))
        if peak > self.cfg.max_pwm:
            scale = self.cfg.max_pwm / peak
            left_f *= scale
            right_f *= scale

        # One wheel side of a turn on the spot is forbidden: the other one alone would only drag the
        # cart sideways and grind the motors, so both stay still. A curve that is just starting may
        # have opposite signs for a moment; there the forbidden side alone is cut below.
        if self._turn_block and raw_linear == 0.0 and left_f * right_f < 0.0:
            left_f = right_f = 0.0
            self._smooth_angular = 0.0
            self._smooth_linear = 0.0

        left_pwm = int(round(left_f))
        right_pwm = int(round(right_f))

        if abs(left_pwm) < self.cfg.min_effective_pwm:
            left_pwm = 0
        if abs(right_pwm) < self.cfg.min_effective_pwm:
            right_pwm = 0

        # Final front/rear stop applied to the wheel outputs
        if not sensor_bypass:
            if d1_front <= self.cfg.obstacle_stop_cm:
                if left_pwm > 0:
                    left_pwm = 0
                if right_pwm > 0:
                    right_pwm = 0
            if d2_rear <= self.cfg.obstacle_stop_cm:
                if left_pwm < 0:
                    left_pwm = 0
                if right_pwm < 0:
                    right_pwm = 0

        metrics: Dict[str, Any] = {
            "error_x": round(error_x, 1),
            "error_h": round(error_h, 1),
            "dist_err_m": round(dist_err_m, 3),
            "bearing_deg": round(e_deg, 2),
            "e_pred_deg": round(e_pred_deg, 2),
            "linear_pwm": round(self._smooth_linear, 1),
            "angular_pwm": round(self._smooth_angular, 1),
            "steer_p": round(self.steering_pid.last_p, 1),
            "steer_i": round(self.steering_pid.last_i, 1),
            "steer_d": round(self.steering_pid.last_d, 1),
            "speed_p": round(self.speed_pid.last_p, 1),
            "speed_i": round(self.speed_pid.last_i, 1),
            "speed_d": round(self.speed_pid.last_d, 1),
            "distance_source": distance_source,
            "fused_distance_m": fused_dist_m,
            "nav_state": self._nav_state,
            "base_reason": base_reason,
            "limits": limits,
            # Wanted by the follow logic -> allowed by the limits and ramps. Not the wheel speed.
            "asked_linear_pwm": round(asked_linear, 1),
            "asked_angular_pwm": round(asked_angular, 1),
            "allowed_left_pwm": left_pwm,
            "allowed_right_pwm": right_pwm,
            "yaw_source": self._yaw_source,
            "look_total_deg": round(self._look_total_accum_deg, 1),
        }
        return left_pwm, right_pwm, metrics
