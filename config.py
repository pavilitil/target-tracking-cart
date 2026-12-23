"""
Configuration for the Target Tracking Assistant Cart (Raspberry Pi 4 master).
Hardware: Waveshare OV5647 CSI camera (640x480 @ 30 FPS), ESP32 DevKit V1 over USB UART
(/dev/ttyUSB0 @ 115200 baud), 4WD drive with 4x JGY-370 12V 160 RPM worm gear motors on
2x L298N (2 kHz PWM), four HC-SR04 sensors (D1 Front, D2 Rear, D3 Left, D4 Right).

The tunable settings (`PERSISTED_SETTINGS` + `PERSISTED_BOOL_SETTINGS`) are kept in `settings.json`
and loaded at start-up, so that file overrides the defaults below. When new code needs other
values, raise `SETTINGS_VERSION` and add a migration: the file is then updated once, with a backup.
"""

import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Dict, List, Mapping, Tuple

logger = logging.getLogger("CartConfig")

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The environment variables let the tests run without touching the cart's own files
SETTINGS_FILE = os.environ.get("CART_SETTINGS_FILE", "settings.json")
OPERATORS_FILE = os.environ.get("CART_OPERATORS_FILE", "operators.json")

SETTINGS_VERSION = 3
# Version 2 (follow-v2 safety fixes): values tuned for 100% PWM are replaced once by the defaults of
# this file. Camera, Re-ID, wheel balance, following distance and the calibrated turn_min_pwm stay.
SETTINGS_RESET_IN_V2 = (
    "obstacle_stop_cm",
    "obstacle_slow_cm",
    "ai_full_power_mode",
    "drive_min_pwm",
    "min_effective_pwm",
    "kp_lin",
    "kd_lin",
    "follow_band_m",
    "steer_kp_deg",
    "steer_deadband_deg",
    "steer_lead_s",
    "k_curve",
    "pivot_threshold_deg",
    "corner_search_enabled",
)
# Version 3: the search for a lost operator looks around the full circle instead of 90 deg.
SETTINGS_RESETS = {2: SETTINGS_RESET_IN_V2, 3: ("search_max_deg",)}


@dataclass
class CartConfig:
    # --- Camera & Vision ---
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    camera_fov_deg: float = 53.5  # Legacy alias; control uses camera_hfov_deg
    camera_hfov_deg: float = 53.5  # Measured horizontal FOV (user cart: 36.0° @ 65 cm / 1.00 m)
    camera_height_m: float = 0.19  # Lens height above floor (m)
    camera_pitch_deg: float = 0.0  # Lens pitch angle (deg, + = tilted upward)
    person_height_m: float = 1.70  # Assumed operator height for full-body fallback (m)
    camera_hflip: bool = False
    camera_vflip: bool = False

    # AI Detector backend priority: "yolov8n-ncnn" -> "yolov8n" -> "demo"
    preferred_detector: str = "yolov8n"
    yolo_model_path: str = "yolov8n.pt"
    # Exported NCNN model directory inside models/ (preferred over .pt on ARM64 CPU):
    #   yolo export model=models/yolov8n.pt format=ncnn imgsz=320
    yolo_ncnn_model_dir: str = "yolov8n_ncnn_model"
    yolo_conf_threshold: float = 0.42
    yolo_imgsz: int = 320  # Fast inference resolution on Raspberry Pi 4 CPU
    torch_num_threads: int = 2  # Cap PyTorch/OpenMP CPU threads to prevent thermal runaway
    min_color_similarity: float = 0.35  # Two-zone HSV Re-ID match threshold

    # --- Thermal throttling & eco pacing (Raspberry Pi 4) ---
    thermal_warn_c: float = 70.0        # Enter THERMAL_ECO above 70°C
    thermal_protect_c: float = 78.0     # Enter THERMAL_PROTECT above 78°C
    ai_max_fps_normal: float = 12.0     # Max YOLO inference rate below 70°C (Alpha-Beta fills 30 FPS)
    ai_max_fps_eco: float = 6.0         # Max YOLO inference rate at 70..78°C
    ai_max_fps_protect: float = 3.5     # Max YOLO inference rate >= 78°C
    ai_max_fps_idle: float = 0.8        # Eco AI rate when STOP (with viewer) or MANUAL

    # --- Target Alpha-Beta Filter & Occlusion Handling ---
    track_cx_alpha: float = 0.60        # Position gain for horizontal centre (cx)
    track_cx_beta: float = 0.20         # Velocity gain for cx
    track_bh_alpha: float = 0.50        # Position gain for bounding-box height
    track_bh_beta: float = 0.12         # Velocity gain for bounding-box height
    track_predict_horizon_s: float = 0.30   # Max extrapolation between AI results
    occlusion_decay_tau_s: float = 0.45     # Velocity / command decay while target is occluded
    detection_stale_timeout_s: float = 1.0  # No AI result for this long -> treat target as lost

    # --- Distance Estimation & Target Zone (1.0m - 1.5m) ---
    # Empirical optical constant K for OV5647 (60.6° FOV) at 640x480:
    # distance_m = distance_calib_k / box_height_px
    #   box_height = 350 px -> 1.00 m (minimum follow distance)
    #   box_height = 280 px -> 1.25 m (target setpoint)
    #   box_height = 233 px -> 1.50 m (outer follow threshold)
    distance_calib_k: float = 350.0  # Legacy demo-only constant (unused in control loop)
    follow_distance_m: float = 1.25  # Desired following distance (m)
    follow_band_m: float = 0.25      # Deadband width around follow_distance_m (m) to prevent stutter
    target_distance_min_m: float = 1.00
    target_distance_max_m: float = 1.50

    target_box_height_px: int = 280     # Setpoint at 1.25 m
    # "Hold still" band around the setpoint (box smaller by <= far / bigger by <= near):
    # with target 280 px this is 252..345 px (~1.39 m .. ~1.01 m)
    hold_band_far_px: int = 28
    hold_band_near_px: int = 65

    # --- Proportional Bearing Steering & Curve Mixing ---
    steer_kp_deg: float = 4.0           # Steering gain (PWM per degree of predicted bearing); 6 weaves at speed
    steer_deadband_deg: float = 3.0     # Bearing deadband around center (deg)
    steer_lead_s: float = 0.15          # Lead time on bearing rate (s) to avoid overshoot
    k_curve: float = 0.90               # Max inner-track slowdown ratio in curve (0.90 -> inner down to 10%/0)
    pivot_threshold_deg: float = 13.0   # Pivot in place when stationary and |e_pred| > this (deg)
    pivot_stop_lead_s: float = 0.16     # Cut a pivot this long before the bearing is reached (camera + UART + coasting)
    pivot_max_s: float = 1.6            # Longest single pivot burst
    pivot_settle_s: float = 0.35        # Standstill after a burst until a fresh, sharp frame is processed
    turn_min_pwm: int = 255             # Breakaway PWM for 4WD in-place pivot (100% for JGY-370 + L298N)
    turn_max_pwm: int = 255             # Max PWM for 4WD in-place pivot
    ai_full_power_mode: bool = False    # True = always 100% PWM in AUTO (jerky, stops late); False = speed grows with distance
    steer_kp: float = 1.60              # Legacy compat (not persisted)
    steer_ki: float = 0.015             # Legacy compat (not persisted)
    steer_kd: float = 0.085             # Legacy compat (not persisted)
    steer_deadband_px: int = 18         # Legacy compat (not persisted)
    steer_max_pwm: int = 255            # Legacy compat (not persisted)

    # --- Linear Speed Controller (Proportional + Derivative on distance in meters) ---
    kp_lin: float = 1.00                # Normalized speed gain per meter error
    kd_lin: float = 0.35                # Normalized damping gain per (m/s) distance rate
    speed_kp: float = 1.50              # Legacy compat (not persisted)
    speed_ki: float = 0.020             # Legacy compat (not persisted)
    speed_kd: float = 0.140             # Legacy compat (not persisted)
    speed_max_forward_pwm: int = 255    # Maximum AI forward PWM (tunable live in Web UI)
    speed_max_reverse_pwm: int = 0      # Disable blind auto-reverse by default

    # Acceleration / deceleration limits on RPi side (PWM units per control tick @ 30Hz)
    soft_ramp_accel_step: float = 20.0
    soft_ramp_decel_step: float = 28.0
    # Short calm loss window (1.0 s): linear ramps smoothly to 0, steering stays still.
    target_lost_timeout_s: float = 1.0

    # --- Stepped Visual-Yaw LOOK Search & Optional Corner Pass ---
    corner_search_enabled: bool = False
    corner_wall_cm: int = 32            # Side wall threshold indicating cart is beside a corner wall
    corner_clear_cm: int = 65           # Side clearance threshold signaling open passage around corner
    corner_pass_max_s: float = 1.8      # Max straight-ahead time to clear corner wall before pivoting
    corner_pass_pwm: int = 200          # Forward PWM while passing wall corner (4WD load)
    search_step_deg: float = 20.0       # Angular step per LOOK turn pulse (deg)
    search_pause_s: float = 0.35        # Pause duration between LOOK steps for clean camera frame (s)
    search_max_deg: float = 360.0       # Total max yaw sweep before stopping with TARGET_LOST (deg)
    search_turn_rate_deg_s: float = 35.0  # Time-based yaw fallback when phaseCorrelate response is low
    search_quick_start_s: float = 0.35  # Wait before the search when the target was clearly walking out of the picture
    search_max_s: float = 30.0          # Whole search including pauses and a blocked side
    search_turn_budget_s: float = 14.0  # Total turning time per LOOK search, whatever the measured angle
    search_blocked_max_s: float = 3.0   # A search that an obstacle keeps blocked for this long is given up
    search_blocked_max_count: int = 3   # ... and so is one that is blocked again and again
    search_pivot_max_s: float = 3.8     # Legacy compat (not persisted)
    search_pivot_pwm: int = 255         # Legacy compat (not persisted)

    # --- Motor PWM & Calibration Limits ---
    max_pwm: int = 255
    min_effective_pwm: int = 38         # Dead zone: smaller commands are sent as 0 (joystick and ESP32)
    drive_min_pwm: int = 95             # Lowest PWM that AUTO uses to drive off (must move the loaded cart)
    motor_trim: float = 0.0             # -0.25..+0.25 balance left vs right gearbox friction
    invert_left_motor: bool = False     # Hardware polarity handled on ESP32 AFTER obstacle interlock
    invert_right_motor: bool = False    # Only enable here if ESP32 INVERT_* is false & wires swapped

    # --- UART Communication (RPi <-> ESP32) ---
    serial_port: str = "/dev/ttyUSB0"
    serial_baudrate: int = 115200
    serial_timeout_s: float = 0.05
    uart_tx_rate_hz: int = 25           # Send <CMD,L,R[,1]> every 40 ms (well inside 400ms watchdog)
    uart_rx_timeout_s: float = 0.60     # RPi-side stale ESP32 telemetry timeout
    command_max_age_s: float = 0.30     # Control loop silent for this long -> UART sends 0,0 instead of the last PWM
    allow_simulation: str = "auto"      # "auto" (off on Raspberry Pi) | "always" | "never"

    # --- Ultrasonic safety thresholds (D1 Front, D2 Rear, D3 Left, D4 Right) ---
    obstacle_stop_cm: int = 35          # Hard stop forward (D1 < 35) & reverse (D2 < 35)
    obstacle_slow_cm: int = 75          # Forward speed reduced proportionally between obstacle_stop_cm and this (35..75 cm)
    side_nudge_cm: int = 40             # Gentle steering assist away from side walls (D3/D4)

    # --- Web UI Server ---
    flask_host: str = "0.0.0.0"
    flask_port: int = 5000
    mjpeg_quality: int = 76

    # --- Persisted Tunables (settings.json) ---
    PERSISTED_SETTINGS: ClassVar[Dict[str, Tuple[float, float]]] = {
        # Group 1: AI & Ultrasonic Safety (5)
        "yolo_conf_threshold": (0.15, 0.85),
        "min_color_similarity": (0.10, 0.90),
        "obstacle_stop_cm": (10, 80),
        "obstacle_slow_cm": (40, 180),
        "side_nudge_cm": (15, 100),
        # Group 2: Corner Pass & Stepped LOOK Search
        "corner_wall_cm": (15, 80),
        "corner_clear_cm": (35, 150),
        "corner_pass_max_s": (0.4, 5.0),
        "corner_pass_pwm": (45, 255),
        "search_step_deg": (5.0, 45.0),
        "search_pause_s": (0.10, 1.50),
        "search_max_deg": (20.0, 360.0),
        "search_turn_rate_deg_s": (10.0, 120.0),
        # Group 3: Motors, Speed, Distance & Camera
        "camera_height_m": (0.05, 1.50),
        "camera_pitch_deg": (-30.0, 40.0),
        "camera_hfov_deg": (25.0, 120.0),
        "person_height_m": (1.40, 2.00),
        "follow_distance_m": (0.80, 2.50),
        "follow_band_m": (0.05, 0.50),
        "speed_max_forward_pwm": (60, 255),
        "min_effective_pwm": (15, 90),
        "drive_min_pwm": (40, 200),
        "motor_trim": (-0.25, 0.25),
        # Group 4: Linear Speed & Proportional Bearing Steering
        "kp_lin": (0.0, 10.0),
        "kd_lin": (0.0, 5.0),
        "steer_kp_deg": (0.5, 30.0),
        "steer_deadband_deg": (0.5, 15.0),
        "steer_lead_s": (0.0, 0.50),
        "k_curve": (0.10, 1.00),
        "pivot_threshold_deg": (4.0, 45.0),
        "turn_min_pwm": (50, 255),
        "turn_max_pwm": (80, 255),
    }

    PERSISTED_BOOL_SETTINGS: ClassVar[Tuple[str, ...]] = (
        "ai_full_power_mode",
        "corner_search_enabled",
        "invert_left_motor",
        "invert_right_motor",
        "camera_hflip",
        "camera_vflip",
    )

    @staticmethod
    def _settings_path(path: str) -> str:
        """Relative paths are resolved next to config.py (independent of the working dir)."""
        return path if os.path.isabs(path) else os.path.join(_BASE_DIR, path)

    @classmethod
    def default_settings_dict(cls) -> Dict[str, Any]:
        defaults = cls()
        return defaults.settings_dict()

    def settings_dict(self) -> Dict[str, Any]:
        res: Dict[str, Any] = {name: getattr(self, name) for name in self.PERSISTED_SETTINGS}
        for name in self.PERSISTED_BOOL_SETTINGS:
            res[name] = bool(getattr(self, name))
        return res

    def reset_to_defaults(self, path: str = SETTINGS_FILE, save: bool = True) -> bool:
        """Restores all persisted tunables to factory defaults."""
        defaults = type(self)()
        for name in self.PERSISTED_SETTINGS:
            setattr(self, name, getattr(defaults, name))
        for name in self.PERSISTED_BOOL_SETTINGS:
            setattr(self, name, bool(getattr(defaults, name)))
        if save:
            return self.save_to_json(path)
        return True

    @classmethod
    def validate_settings(cls, data: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """
        Returns (clean_values, errors). Unknown keys and None values are ignored;
        non-numeric, non-bool or out-of-range values are reported in `errors` and skipped.
        """
        clean: Dict[str, Any] = {}
        errors: List[str] = []
        normalized: Dict[str, Any] = dict(data)
        if "target_box_height_px" not in normalized and "target_box_height" in normalized:
            normalized["target_box_height_px"] = normalized["target_box_height"]

        field_types = {f.name: f.type for f in fields(cls)}

        for name, (lo, hi) in cls.PERSISTED_SETTINGS.items():
            raw = normalized.get(name)
            if raw is None:
                continue
            try:
                if isinstance(raw, bool):
                    raise ValueError("bool")
                if isinstance(raw, str):
                    raw = raw.strip().replace(",", ".")
                value = float(raw)
            except (TypeError, ValueError):
                errors.append(f"{name}: {raw!r} is not a number")
                continue
            if not math.isfinite(value) or not (lo <= value <= hi):
                errors.append(f"{name}: {raw!r} is outside {lo:g}..{hi:g}")
                continue
            is_int_field = (type(getattr(cls, name)) is int) or (field_types.get(name) is int)
            clean[name] = int(round(value)) if is_int_field else round(value, 4)

        for name in cls.PERSISTED_BOOL_SETTINGS:
            raw = normalized.get(name)
            if raw is None:
                continue
            if isinstance(raw, bool):
                clean[name] = raw
            elif isinstance(raw, str) and raw.strip().lower() in ("true", "false", "1", "0"):
                clean[name] = raw.strip().lower() in ("true", "1")
            elif isinstance(raw, (int, float)) and raw in (0, 1):
                clean[name] = bool(raw)
            else:
                errors.append(f"{name}: {raw!r} is not a boolean")

        return clean, errors

    def load_from_json(self, path: str = SETTINGS_FILE) -> bool:
        """
        Loads persisted tunables. Returns True if the file was read and applied. A file written by
        an older version of the program is migrated once; the original stays in `<file>.v<N>.bak`.
        """
        full_path = self._settings_path(path)
        try:
            with open(full_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except FileNotFoundError:
            return False
        except (OSError, ValueError) as exc:
            logger.warning("Cannot read %s (%s) - keeping default settings", full_path, exc)
            return False
        if not isinstance(data, dict):
            logger.warning("%s is not a JSON object - keeping default settings", full_path)
            return False

        try:
            version = int(data.get("settings_version", 1))
        except (TypeError, ValueError):
            version = 1
        migrate = version < SETTINGS_VERSION
        if migrate:
            defaults = type(self).default_settings_dict()
            reset = [k for v, keys in SETTINGS_RESETS.items() if v > version for k in keys]
            changed = {k: defaults[k] for k in reset if data.get(k) != defaults[k]}
            for key, value in changed.items():
                logger.warning("Settings v%d -> v%d: %s %r -> %r", version, SETTINGS_VERSION, key, data.get(key), value)
            try:
                shutil.copy2(full_path, f"{full_path}.v{version}.bak")
            except OSError as exc:
                logger.warning("Cannot back up %s (%s)", full_path, exc)
            data = {**data, **changed}

        clean, errors = self.validate_settings(data)
        for err in errors:
            logger.warning("Ignoring invalid value in %s - %s", full_path, err)
        for name, value in clean.items():
            setattr(self, name, value)
        logger.info("Loaded %d setting(s) from %s", len(clean), full_path)
        if migrate:
            self.save_to_json(path)
        return True

    def save_to_json(self, path: str = SETTINGS_FILE) -> bool:
        """Atomically writes persisted tunables (temp file + fsync + rename). Skips disk write if unchanged."""
        full_path = self._settings_path(path)
        current_data = {"settings_version": SETTINGS_VERSION, **self.settings_dict()}
        try:
            if os.path.exists(full_path):
                with open(full_path, "r", encoding="utf-8") as existing_fh:
                    if json.load(existing_fh) == current_data:
                        return True
        except Exception:
            pass
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                prefix=".settings_", suffix=".tmp", dir=os.path.dirname(full_path)
            )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(current_data, fh, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, full_path)
            return True
        except OSError as exc:
            logger.error("Cannot save settings to %s: %s", full_path, exc)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return False


CONFIG = CartConfig()
CONFIG.load_from_json(SETTINGS_FILE)
