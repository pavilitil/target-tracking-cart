"""
Dual PID Controller (Angular Steering + Linear Distance/Speed),
Sensor Fusion (Camera + Front US-025A -> FUSED_US),
Corridor Navigation (PASS_CORNER + SEARCH_PIVOT 180°),
360° Ultrasonic Safety Layer (D1 Front, D2 Rear, D3 Left, D4 Right),
and Differential Drive Mixer for the Target Tracking Assistant Cart.
"""

import math
import time
from typing import Any, Dict, Optional, Tuple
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


class DualPIDCartController:
    """
    Combines:
      1. Angular PID (Steering by horizontal target offset cx - frame_center_x)
      2. Linear PID  (Speed by fused distance / box_height for 1.0m - 1.5m target distance)
      3. Sensor Fusion (Camera + Front US-025A D1 -> FUSED_US)
      4. Corridor Navigation: PASS_CORNER (clear side wall >= 65cm) & SEARCH_PIVOT 180°
      5. Smooth Slew-Rate Ramp + 360° Ultrasonic Safety (D1 Front, D2 Rear, D3 Left, D4 Right)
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
        self.status_reason: str = "IDLE"

        # Corridor navigation state (PASS_CORNER -> SEARCH_PIVOT 180°)
        self._last_exit_dir: int = 0          # -1 (left), +1 (right), 0 (none)
        self._center_stable_since: Optional[float] = None
        self._nav_state: str = "NONE"         # "NONE" | "PASS_CORNER" | "SEARCH_PIVOT" | "DONE"
        self._nav_phase_start: float = 0.0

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
        self._last_exit_dir = 0
        self._center_stable_since = None
        self._nav_state = "NONE"
        self._nav_phase_start = 0.0
        self.status_reason = "STOPPED"

    def sync_from_config(self) -> None:
        """Synchronizes internal PID limits/gains from self.cfg (after reset or bulk settings update)."""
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
        """Applies any subset of the 31 CartConfig settings and syncs PID internals."""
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
    ) -> Tuple[int, int, Dict[str, Any]]:
        """
        Calculates (left_pwm, right_pwm, debug_metrics) in AUTO AI mode.
        sensors_cm = (D1_front, D2_rear, D3_left, D4_right) in centimeters.
        """
        if now is None:
            now = time.monotonic()
        d1_front, d2_rear, d3_left, d4_right = sensors_cm

        frame_center_x = self.cfg.frame_width // 2
        error_x = 0.0
        error_h = 0.0
        distance_source = "CAMERA"
        fused_dist_m = round(self.cfg.distance_calib_k / max(30.0, float(box_height)), 2) if box_height > 20 else 0.0

        if detected and box_height > 20:
            self._last_seen_time = now
            self._occlusion_active = False
            self._nav_state = "NONE"

            # Record exit-side hint for corridor corner pass / 180° pivot if target disappears off-edge
            offset_x = cx - frame_center_x
            vx_val = float(vx) if vx is not None else 0.0
            if cx <= 190 or vx_val <= -70.0:
                self._last_exit_dir = -1
                self._center_stable_since = None
            elif cx >= (self.cfg.frame_width - 190) or vx_val >= 70.0:
                self._last_exit_dir = 1
                self._center_stable_since = None
            elif box_height >= int(self.cfg.target_box_height_px * 0.85) and abs(offset_x) >= 30:
                # Close operator walking past the cart -> remember which side they passed on
                self._last_exit_dir = -1 if offset_x < 0 else 1
                self._center_stable_since = None
            elif abs(offset_x) <= 95 and abs(vx_val) < 40.0:
                # Target stably back in center -> clear stale exit direction after 1.0 s
                if self._center_stable_since is None:
                    self._center_stable_since = now
                elif (now - self._center_stable_since) >= 1.0:
                    self._last_exit_dir = 0
            else:
                self._center_stable_since = None

            # 1. Angular Error (Steering) — full configured turn torque for 4WD skid-steer
            error_x = float(offset_x)
            error_x_rate = float(vx) if vx is not None else None
            raw_angular = self.steering_pid.update(error_x, now, error_rate=error_x_rate)
            if abs(raw_angular) > 0.0:
                raw_angular = math.copysign(float(self.cfg.steer_max_pwm), raw_angular)

            # 2. Sensor Fusion (Camera + Front US-025A D1 -> FUSED_US)
            # Guard: never allow a far wall behind the person (between legs) to pull a close
            # camera distance outward and drive the cart forward into the operator.
            eff_box_height = float(box_height)
            cam_dist_m = self.cfg.distance_calib_k / max(30.0, eff_box_height)
            fused_dist_m = round(cam_dist_m, 2)
            if (
                not sensor_bypass
                and abs(offset_x) <= 135
                and self.cfg.obstacle_stop_cm <= d1_front <= 240
            ):
                us_dist_m = d1_front / 100.0
                if (
                    us_dist_m <= (cam_dist_m + 0.25)
                    and (abs(us_dist_m - cam_dist_m) <= 0.90 or us_dist_m <= 1.80)
                ):
                    fused_dist_m = round(0.40 * cam_dist_m + 0.60 * us_dist_m, 2)
                    eff_box_height = self.cfg.distance_calib_k / max(0.35, fused_dist_m)
                    distance_source = "FUSED_US"

            # 3. Linear Error (Hold Band with Hysteresis + Posture Guard + TTC Brake)
            error_h_rate = -float(v_box_height) if v_box_height is not None else None
            low_bh = self.cfg.target_box_height_px - self.cfg.hold_band_far_px
            high_bh = self.cfg.target_box_height_px + self.cfg.hold_band_near_px
            hyst = 8 if self._in_hold_band else 0

            if posture_state != "STANDING":
                self._in_hold_band = False
                self.speed_pid.reset()
                error_h = 0.0
                raw_linear = 0.0
                self.status_reason = f"POSTURE_HOLD ({posture_state})"
            elif (low_bh - hyst) <= eff_box_height <= (high_bh + hyst):
                self._in_hold_band = True
                self.speed_pid.reset()
                error_h = 0.0
                raw_linear = 0.0
                self.status_reason = (
                    "TARGET_DIST_OK (FUSED_US)" if distance_source == "FUSED_US" else "TARGET_DIST_OK (1.0-1.5m)"
                )
            else:
                self._in_hold_band = False
                if eff_box_height < low_bh:
                    error_h = float(low_bh - eff_box_height)
                else:
                    error_h = float(high_bh - eff_box_height)
                raw_linear = self.speed_pid.update(error_h, now, error_rate=error_h_rate)

                # Visual Time-To-Contact (TTC) Looming Brake
                if (
                    v_box_height is not None
                    and raw_linear > 0
                    and (v_box_height / float(max(box_height, 30))) > 0.55
                ):
                    raw_linear = 0.0
                    self.status_reason = "TTC_LOOMING_BRAKE"
                elif raw_linear > 0:
                    # Full configured AI forward drive power, with 4WD tank-turn priority when off-center
                    raw_linear = float(self.cfg.speed_max_forward_pwm)
                    turn_pivot_thresh = max(self.cfg.steer_deadband_px + 32, 50)
                    if abs(raw_angular) > 0.0 and abs(error_x) > turn_pivot_thresh:
                        raw_linear = 0.0
                        self.status_reason = "TURNING_TO_TARGET"
                    else:
                        if abs(raw_angular) > 0.0:
                            raw_linear *= 0.55
                        self.status_reason = (
                            "FOLLOWING_FUSED_US" if distance_source == "FUSED_US" else "FOLLOWING_FORWARD"
                        )
                elif raw_linear < 0:
                    self.status_reason = "TOO_CLOSE_BACKING_OFF"
                else:
                    self.status_reason = "HOLDING_DISTANCE"

            self._hold_linear = raw_linear
            self._hold_angular = raw_angular
        else:
            lost_elapsed = (
                (now - self._last_seen_time)
                if self._last_seen_time is not None
                else float("inf")
            )
            if lost_elapsed < self.cfg.target_lost_timeout_s:
                self._occlusion_active = True
                tau = max(0.05, float(self.cfg.occlusion_decay_tau_s))
                decay = math.exp(-lost_elapsed / tau)
                raw_linear = self._hold_linear * decay
                raw_angular = self._hold_angular * decay
                self.status_reason = f"OCCLUSION_HOLD ({lost_elapsed:.2f}s)"
            elif self.cfg.corner_search_enabled and self._last_exit_dir != 0 and self._nav_state != "DONE":
                # Corridor Navigation: PASS_CORNER (clear side wall) -> SEARCH_PIVOT 180°
                self._occlusion_active = False
                self.steering_pid.reset()
                self.speed_pid.reset()
                turn_dir = self._last_exit_dir  # -1 = left, +1 = right
                side_cm = d3_left if turn_dir < 0 else d4_right
                dir_label = "LEFT" if turn_dir < 0 else "RIGHT"

                if self._nav_state == "NONE":
                    if (not sensor_bypass) and (side_cm <= self.cfg.corner_wall_cm) and (d1_front >= self.cfg.obstacle_stop_cm + 8):
                        self._nav_state = "PASS_CORNER"
                        self._nav_phase_start = now
                    else:
                        self._nav_state = "SEARCH_PIVOT"
                        self._nav_phase_start = now

                if self._nav_state == "PASS_CORNER":
                    pass_elapsed = now - self._nav_phase_start
                    front_blocked = (not sensor_bypass) and (d1_front < self.cfg.obstacle_stop_cm + 6)
                    if (
                        sensor_bypass
                        or side_cm >= self.cfg.corner_clear_cm
                        or pass_elapsed >= self.cfg.corner_pass_max_s
                        or front_blocked
                    ):
                        self._nav_state = "SEARCH_PIVOT"
                        self._nav_phase_start = now
                    else:
                        raw_linear = float(self.cfg.corner_pass_pwm)
                        # Keep gently clear of the corner wall while passing straight
                        raw_angular = (-turn_dir * 16.0) if side_cm < self.cfg.corner_wall_cm else 0.0
                        self.status_reason = f"PASS_CORNER_{dir_label} ({side_cm}cm)"

                if self._nav_state == "SEARCH_PIVOT":
                    pivot_elapsed = now - self._nav_phase_start
                    if (not sensor_bypass) and min(d3_left, d4_right) < 20:
                        raw_linear = 0.0
                        raw_angular = 0.0
                        self.status_reason = f"SEARCH_PIVOT_BLOCKED_SIDE ({min(d3_left, d4_right)}cm)"
                    elif pivot_elapsed >= self.cfg.search_pivot_max_s:
                        self._nav_state = "DONE"
                        self._last_exit_dir = 0
                        raw_linear = 0.0
                        raw_angular = 0.0
                        self.status_reason = "TARGET_LOST_SOFT_STOP"
                    else:
                        raw_linear = 0.0
                        raw_angular = float(turn_dir * self.cfg.search_pivot_pwm)
                        self.status_reason = f"SEARCH_PIVOT_{dir_label} ({pivot_elapsed:.1f}s)"
                elif self._nav_state == "DONE":
                    raw_linear = 0.0
                    raw_angular = 0.0
                    self.status_reason = "TARGET_LOST_SOFT_STOP"
            else:
                self._occlusion_active = False
                self._hold_linear = 0.0
                self._hold_angular = 0.0
                raw_linear = 0.0
                raw_angular = 0.0
                self.steering_pid.reset()
                self.speed_pid.reset()
                self.status_reason = "TARGET_LOST_SOFT_STOP"

        # 4. 360° Ultrasonic Safety & Obstacle Avoidance Layer (unless bench sensor_bypass is active)
        if not sensor_bypass:
            if d1_front <= self.cfg.obstacle_stop_cm:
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
                self.status_reason = f"OBSTACLE_SLOWDOWN ({d1_front}cm)"

            if d2_rear <= self.cfg.obstacle_stop_cm:
                if raw_linear < 0:
                    raw_linear = 0.0
                if self._smooth_linear < 0:
                    self._smooth_linear = 0.0
                if "OBSTACLE_FRONT" not in self.status_reason:
                    self.status_reason = f"OBSTACLE_REAR_STOP ({d2_rear}cm <= {self.cfg.obstacle_stop_cm}cm)"

            # Gentle side obstacle avoidance nudge when moving forward
            if raw_linear > 15.0 and self._nav_state == "NONE":
                if d3_left < self.cfg.side_nudge_cm and d3_left < d4_right:
                    raw_angular += 28.0 * (1.0 - d3_left / float(max(1, self.cfg.side_nudge_cm)))
                elif d4_right < self.cfg.side_nudge_cm and d4_right < d3_left:
                    raw_angular -= 28.0 * (1.0 - d4_right / float(max(1, self.cfg.side_nudge_cm)))

        # 5. Smooth Slew-Rate Limiting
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

        # 6. Differential Drive Mixing
        left_f = self._smooth_linear + self._smooth_angular
        right_f = self._smooth_linear - self._smooth_angular

        peak = max(abs(left_f), abs(right_f))
        if peak > self.cfg.max_pwm:
            scale = self.cfg.max_pwm / peak
            left_f *= scale
            right_f *= scale

        left_pwm = int(round(left_f))
        right_pwm = int(round(right_f))

        if abs(left_pwm) < self.cfg.min_effective_pwm:
            left_pwm = 0
        if abs(right_pwm) < self.cfg.min_effective_pwm:
            right_pwm = 0

        # Final 360° safety guarantee on wheel outputs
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
        }
        return left_pwm, right_pwm, metrics
