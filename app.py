#!/usr/bin/env python3
"""
Target Tracking Assistant Cart: Raspberry Pi 4 control loop and Flask web UI (port 5000).
"""

import atexit
from collections import deque
import logging
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import cv2
from flask import Flask, Response, jsonify, render_template, request

from config import CONFIG, CartConfig
from pid_controller import DualPIDCartController
from uart_comm import UARTBridge
from vision_tracker import (
    CameraStream,
    DetectionResult,
    PersonTracker,
    VisualYawEstimator,
    compute_camera_focal_px,
    draw_hud_overlay,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Silence Werkzeug access logs (10-70 requests/s would wear the microSD card and cost CPU)
logging.getLogger("werkzeug").setLevel(logging.WARNING)
logger = logging.getLogger("RobotCartMaster")


class RingLogHandler(logging.Handler):
    """In-memory ring buffer of log lines for the web UI (nothing is written to the SD card)."""

    def __init__(self, maxlen: int = 120) -> None:
        super().__init__(level=logging.INFO)
        self._lock = threading.Lock()
        self._entries: deque = deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = {
                "ts": time.strftime("%H:%M:%S", time.localtime(record.created)),
                "level": record.levelname,
                "logger": record.name,
                "msg": record.getMessage(),
            }
            with self._lock:
                self._entries.append(entry)
        except Exception:
            pass

    def get_entries(self) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


ring_log_handler = RingLogHandler(maxlen=120)
logging.getLogger().addHandler(ring_log_handler)

app = Flask(__name__)

NET_SWITCH_HELPER = "/usr/local/sbin/cart-net-switch"


_net_confirm_lock = threading.Lock()
_net_confirm_pending = False


def _run_net_helper(*args: str, timeout_s: float) -> int:
    proc = subprocess.run(
        ["sudo", "-n", NET_SWITCH_HELPER, *args], capture_output=True, text=True, timeout=timeout_s
    )
    logger.info(
        "cart-net-switch %s finished (rc=%d): %s",
        " ".join(args),
        proc.returncode,
        (proc.stdout + " " + proc.stderr).strip(),
    )
    return proc.returncode


@app.before_request
def _confirm_network_switch():
    """
    After a Wi-Fi switch the previous network returns in 120 s. The first request from another
    device proves that the new network works, so it cancels the return.
    """
    global _net_confirm_pending
    if not _net_confirm_pending or request.remote_addr in ("127.0.0.1", "::1"):
        return None
    with _net_confirm_lock:
        if not _net_confirm_pending:
            return None
        _net_confirm_pending = False
    threading.Thread(
        target=lambda: _run_net_helper("--confirm", timeout_s=10.0), name="NetConfirm", daemon=True
    ).start()
    return None


@app.before_request
def _csrf_same_origin_guard():
    """Blocks cross-site browser POST/DELETE requests while permitting same-origin UI and local CLI tools."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("Origin")
        if origin:
            if urlparse(origin).netloc != request.host:
                return jsonify({"ok": False, "error": "Cross-origin request blocked"}), 403
        else:
            referer = request.headers.get("Referer")
            if referer and urlparse(referer).netloc != request.host:
                return jsonify({"ok": False, "error": "Cross-origin request blocked"}), 403
    return None


class RobotCartSupervisor:
    """
    Runs the 30 FPS loop: camera/YOLO tracking, operator scanner, PID control (AUTO),
    manual joystick/D-pad control, and the UART link to the ESP32.
    """

    def __init__(self) -> None:
        self.cfg = CONFIG
        self._lock = threading.Lock()

        # Operating mode: starts in STOP until the operator selects AUTO or MANUAL
        self.mode: str = "STOP"

        # Hardware & AI subsystems
        self.uart = UARTBridge(self.cfg)
        self.camera = CameraStream(self.cfg)
        self.pid = DualPIDCartController(self.cfg)
        self.tracker = PersonTracker(
            self.cfg, on_scan_calibrate=self._on_scan_125m_calibrate
        )
        self.yaw_estimator = VisualYawEstimator()
        self.tracker.set_operating_mode("STOP")
        self.tracker.set_stream_active(False)

        # Manual control state and obstacle hysteresis latches
        self._manual_left_pwm: int = 0
        self._manual_right_pwm: int = 0
        self._manual_last_cmd_time: float = 0.0
        self._manual_last_seq: int = -1
        self._manual_last_sid: Optional[str] = None
        self._manual_max_pwm: int = 178
        self._manual_front_blocked: bool = False
        self._manual_front_block_until: float = 0.0
        self._manual_rear_blocked: bool = False
        self._manual_rear_block_until: float = 0.0
        self._prev_manual_blocked: bool = False
        self._bypass_deadline: float = 0.0
        self._video_eco: bool = False

        # Interactive turn-threshold calibration (ramps in-place pivot PWM 80 -> 255)
        self._turn_cal_active: bool = False
        self._turn_cal_pwm: int = 80
        self._turn_cal_last_step_t: float = 0.0
        self._turn_cal_message: str = ""
        self._turn_cal_result_pwm: Optional[int] = None

        # Latest telemetry & lazy on-demand JPEG encoding state for MJPEG streaming
        self._latest_det = DetectionResult()
        self._left_pwm: int = 0
        self._right_pwm: int = 0
        self._pid_metrics: Dict[str, Any] = {}
        self._fps: float = 30.0
        self._latest_raw_frame = None
        self._latest_sensors_cm = (200, 200, 200, 200)
        self._frame_seq: int = 0
        self._encoded_seq: int = -1
        self._latest_jpeg: Optional[bytes] = None
        self._frame_cond = threading.Condition(self._lock)
        self._encode_lock = threading.Lock()
        self._stream_clients: int = 0

        self._running = False
        self._stopped = False
        self._thread: Optional[threading.Thread] = None
        self._last_logged_esp_state: str = ""
        self._last_logged_uv: bool = False
        self._last_logged_cam_fault: bool = False
        self._seen_link_losses: int = 0
        self._last_loop_error_log: float = 0.0
        self._esp_flash_lock = threading.Lock()
        self._esp_flashing: bool = False
        self._esp_flash_status: str = ""

    def _calibrate_pitch_from_feet(self, dist_m: float = 1.25) -> Tuple[bool, str, float]:
        bbox = self.tracker.get_last_raw_bbox()
        if bbox is None:
            return False, "Людина не виявлена в кадрі", float(self.cfg.camera_pitch_deg)
        _x1, _y1, _x2, y2 = bbox
        h = int(self.cfg.frame_height)
        w = int(self.cfg.frame_width)
        if y2 >= (h - 6):
            return (
                False,
                "Ноги не видно у кадрі (нижній край обрізано). Опустіть або нахиліть камеру вниз.",
                float(self.cfg.camera_pitch_deg),
            )
        dist_clamped = max(0.50, min(5.00, float(dist_m)))
        focal = compute_camera_focal_px(w, float(self.cfg.camera_hfov_deg))
        a_target = math.atan(float(self.cfg.camera_height_m) / dist_clamped)
        a_img = math.atan((float(y2) - h * 0.5) / max(1.0, focal))
        new_pitch = max(-30.0, min(40.0, round(math.degrees(a_img - a_target), 2)))
        with self._lock:
            self.pid.update_gains(camera_pitch_deg=new_pitch)
            self.cfg.save_to_json()
        return True, f"Нахил камери відкалібровано: {new_pitch:+.1f}° (на {dist_clamped:.2f} м)", new_pitch

    def _on_scan_125m_calibrate(self, _median_bh: int) -> None:
        ok, msg, _pitch = self._calibrate_pitch_from_feet(1.25)
        if ok:
            logger.info("Operator scan calibrated camera pitch: %s", msg)
        else:
            logger.warning("Operator scan pitch calibration skipped: %s", msg)

    def start(self) -> None:
        if self._running:
            return
        self._stopped = False
        self.uart.start()
        self._running = True
        self._thread = threading.Thread(
            target=self._control_loop, name="VisionControlLoop", daemon=True
        )
        self._thread.start()
        logger.info("RobotCartSupervisor started (Mode=%s)", self.mode)

    def stop(self) -> None:
        with self._lock:
            if self._stopped and not self._running:
                return
            self._stopped = True
            self._running = False
        self.uart.send_immediate_stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.tracker.stop()
        self.uart.stop()
        self.camera.release()
        logger.info("RobotCartSupervisor stopped cleanly.")

    def set_mode(self, new_mode: str) -> str:
        normalized = new_mode.strip().upper()
        if normalized in ("AUTO AI", "AUTO_AI", "AUTO"):
            normalized = "AUTO"
        elif normalized not in ("MANUAL", "STOP"):
            normalized = "STOP"
        if normalized != "STOP" and self._esp_flashing:
            logger.warning("Mode %s refused while the ESP32 is being flashed", normalized)
            normalized = "STOP"

        # The bench bypass switches both obstacle interlocks off: it never survives a switch to AUTO or STOP
        if normalized != "MANUAL" and self.uart.is_sensor_bypass():
            self.set_sensor_bypass(False)

        with self._lock:
            self.mode = normalized
            self._manual_left_pwm = 0
            self._manual_right_pwm = 0
            self._manual_last_seq = -1
            self._manual_front_blocked = False
            self._manual_front_block_until = 0.0
            self._manual_rear_blocked = False
            self._manual_rear_block_until = 0.0
            self._prev_manual_blocked = False
            self.pid.reset()
            if normalized == "STOP":
                self._left_pwm = 0
                self._right_pwm = 0
                self._turn_cal_active = False
                self.uart.send_immediate_stop()
            elif self._turn_cal_active:
                self._turn_cal_active = False

        logger.info("Switched operating mode to: %s", normalized)
        self.tracker.set_operating_mode(normalized)
        return normalized

    def start_turn_calibration(self) -> Dict[str, Any]:
        if self._esp_flashing:
            return {"ok": False, "error": "Триває перепрошивка ESP32"}
        self.set_sensor_bypass(False)
        with self._lock:
            self._turn_cal_active = True
            self._turn_cal_pwm = 80
            self._turn_cal_last_step_t = time.monotonic()
            self._turn_cal_result_pwm = None
            self._turn_cal_message = "Пошук порогу розвороту: колеса на підлозі..."
            self.mode = "MANUAL"
        logger.info("Turn threshold calibration started (80 -> 255, step +10 / 0.4s)")
        return {"ok": True, "turn_calibration": self._turn_calibration_snapshot()}

    def confirm_turn_calibration(self, pwm_override: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            pwm = int(pwm_override) if pwm_override is not None else int(self._turn_cal_pwm)
            pwm = max(50, min(240, pwm))
            self._turn_cal_active = False
            self._turn_cal_result_pwm = pwm
            self._turn_cal_message = f"Поріг розвороту збережено: turn_min_pwm = {pwm}"
            self._left_pwm = 0
            self._right_pwm = 0
            self.mode = "STOP"
            self.pid.update_gains(turn_min_pwm=pwm)
            saved = self.cfg.save_to_json()
            self.uart.send_immediate_stop()
        logger.info("Turn threshold calibration saved: turn_min_pwm=%d (saved=%s)", pwm, saved)
        return {
            "ok": True,
            "turn_min_pwm": pwm,
            "saved": saved,
            "message": f"Збережено turn_min_pwm = {pwm}",
            "settings": self.cfg.settings_dict(),
            "turn_calibration": self._turn_calibration_snapshot(),
        }

    def cancel_turn_calibration(self) -> Dict[str, Any]:
        with self._lock:
            self._turn_cal_active = False
            self._turn_cal_message = "Калібрування скасовано"
            self._left_pwm = 0
            self._right_pwm = 0
            self.mode = "STOP"
            self.uart.send_immediate_stop()
        return {"ok": True, "turn_calibration": self._turn_calibration_snapshot()}

    def _turn_calibration_snapshot(self) -> Dict[str, Any]:
        return {
            "active": self._turn_cal_active,
            "pwm": self._turn_cal_pwm,
            "result_pwm": self._turn_cal_result_pwm,
            "message": self._turn_cal_message,
        }

    def set_sensor_bypass(self, enabled: bool) -> bool:
        with self._lock:
            if enabled and self.mode == "AUTO":
                logger.warning("Sensor bypass refused in AUTO mode")
                enabled = False
            if enabled != self.uart.is_sensor_bypass():
                self.uart.set_sensor_bypass(enabled)
            active = bool(enabled)
            if active:
                self._bypass_deadline = time.monotonic() + 60.0
                self._manual_front_blocked = False
                self._manual_front_block_until = 0.0
                self._manual_rear_blocked = False
                self._manual_rear_block_until = 0.0
                self._prev_manual_blocked = False
            else:
                self._bypass_deadline = 0.0
        return active

    def get_bypass_remaining_s(self) -> float:
        if not self.uart.is_sensor_bypass():
            return 0.0
        with self._lock:
            if self._bypass_deadline <= 0.0:
                return 0.0
            return max(0.0, round(self._bypass_deadline - time.monotonic(), 1))

    def set_video_eco(self, eco: bool) -> bool:
        with self._lock:
            self._video_eco = bool(eco)
            self._encoded_seq = -1
            return self._video_eco

    def set_manual_vector(
        self,
        joy_x: float,
        joy_y: float,
        max_pwm: Optional[int] = None,
        seq: Optional[int] = None,
        sid: Optional[str] = None,
    ) -> bool:
        joy_x = max(-1.0, min(1.0, float(joy_x)))
        joy_y = max(-1.0, min(1.0, float(joy_y)))
        is_stop = joy_x == 0.0 and joy_y == 0.0

        with self._lock:
            if seq is not None:
                # Late packets are dropped, but only within one page session: after F5 or on a second
                # phone the counter starts from 1 again. A stop vector is never dropped.
                seq_int = int(seq)
                idle = (time.monotonic() - self._manual_last_cmd_time) > 1.0
                if sid != self._manual_last_sid or idle:
                    self._manual_last_sid = sid
                    self._manual_last_seq = -1
                if seq_int <= self._manual_last_seq and not is_stop:
                    return False
                self._manual_last_seq = max(self._manual_last_seq, seq_int)
            if max_pwm is not None:
                self._manual_max_pwm = max(60, min(255, int(max_pwm)))
            limit = self._manual_max_pwm

            linear = joy_y * limit
            angular = joy_x * (limit * 0.78)

            left_f = linear + angular
            right_f = linear - angular
            peak = max(abs(left_f), abs(right_f))
            if peak > limit:
                left_f = left_f * limit / peak
                right_f = right_f * limit / peak

            l_pwm = int(round(left_f))
            r_pwm = int(round(right_f))
            if abs(l_pwm) < self.cfg.min_effective_pwm:
                l_pwm = 0
            if abs(r_pwm) < self.cfg.min_effective_pwm:
                r_pwm = 0

            self._manual_left_pwm = l_pwm
            self._manual_right_pwm = r_pwm
            self._manual_last_cmd_time = time.monotonic()
            return True

    def get_jpeg_frame(self, last_seq: Optional[int] = None) -> Optional[bytes]:
        with self._frame_cond:
            if last_seq is not None and self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=0.20)
            elif self._latest_raw_frame is None:
                self._frame_cond.wait(timeout=0.20)

            if self._latest_raw_frame is None:
                return self._latest_jpeg

            if self._encoded_seq == self._frame_seq and self._latest_jpeg is not None:
                return self._latest_jpeg

            raw_frame = self._latest_raw_frame
            det = self._latest_det
            mode = self.mode
            l_pwm = self._left_pwm
            r_pwm = self._right_pwm
            sensors_cm = self._latest_sensors_cm
            fps = self._fps
            cam_src = self.camera.source_type
            reason = self.pid.status_reason
            seq = self._frame_seq
            video_eco = self._video_eco

        with self._encode_lock:
            with self._lock:
                if self._encoded_seq == seq and self._latest_jpeg is not None:
                    return self._latest_jpeg
            annotated = draw_hud_overlay(
                frame=raw_frame,
                det=det,
                mode=mode,
                left_pwm=l_pwm,
                right_pwm=r_pwm,
                sensors_cm=sensors_cm,
                fps=fps,
                camera_source=cam_src,
                status_reason=reason,
                cfg=self.cfg,
            )
            if video_eco:
                annotated = cv2.resize(annotated, (480, 360), interpolation=cv2.INTER_AREA)
                jpeg_q = 55
            else:
                jpeg_q = self.cfg.mjpeg_quality
            ok, enc = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q]
            )
            if not ok:
                return self._latest_jpeg
            jpeg_bytes = enc.tobytes()
            with self._lock:
                self._latest_jpeg = jpeg_bytes
                self._encoded_seq = seq
            return jpeg_bytes

    def _apply_motor_calibration(self, l_pwm: int, r_pwm: int) -> Tuple[int, int]:
        trim = float(getattr(self.cfg, "motor_trim", 0.0))
        l_cal = int(round(l_pwm * min(1.0, 1.0 - trim)))
        r_cal = int(round(r_pwm * min(1.0, 1.0 + trim)))
        if getattr(self.cfg, "invert_left_motor", False):
            l_cal = -l_cal
        if getattr(self.cfg, "invert_right_motor", False):
            r_cal = -r_cal
        l_cal = max(-self.cfg.max_pwm, min(self.cfg.max_pwm, l_cal))
        r_cal = max(-self.cfg.max_pwm, min(self.cfg.max_pwm, r_cal))
        return l_cal, r_cal

    def get_full_telemetry(self) -> Dict[str, object]:
        uart_data = self.uart.get_telemetry()
        cpu_temp_c, thermal_state, target_ai_fps = self.tracker.get_thermal_status()
        with self._lock:
            settings_snapshot = self.cfg.settings_dict()
            det = self._latest_det
            byp_active = bool(uart_data["sensor_bypass"])
            byp_rem = (
                max(0.0, round(self._bypass_deadline - time.monotonic(), 1))
                if (byp_active and self._bypass_deadline > 0.0)
                else 0.0
            )
            return {
                "mode": self.mode,
                "fps": round(self._fps, 1),
                "camera_source": self.camera.source_type,
                "sensor_bypass": byp_active,
                "sensor_bypass_remaining_s": byp_rem,
                "video_eco": self._video_eco,
                "thermal": {
                    "cpu_temp_c": cpu_temp_c,
                    "state": thermal_state,
                    "target_ai_fps": target_ai_fps,
                    "throttled_hex": self.tracker.throttled_hex,
                    "undervoltage": self.tracker.undervoltage_now,
                    "stream_clients": self._stream_clients,
                },
                "vision": {
                    "detected": det.detected,
                    "occluded": det.occluded,
                    "target_locked": det.target_locked,
                    "color_match": det.color_match,
                    "posture_state": det.posture_state,
                    "cx": det.cx,
                    "cy": det.cy,
                    "box_height": det.box_height,
                    "box_width": det.box_width,
                    "vx": det.vx,
                    "v_box_height": det.v_box_height,
                    "distance_m": det.distance_m,
                    "distance_source": det.distance_source,
                    "distance_confidence": det.distance_confidence,
                    "bearing_deg": det.bearing_deg,
                    "v_distance_mps": det.v_distance_mps,
                    "confidence": det.confidence,
                    "detector": det.detector_name,
                    "target_box_height": self.cfg.target_box_height_px,
                    "operator_id": det.operator_id,
                    "operator_name": det.operator_name,
                    "operator_thumb": det.operator_thumb,
                },
                "motors": {
                    "left_pwm": self._left_pwm,
                    "right_pwm": self._right_pwm,
                    "status_reason": self.pid.status_reason,
                    "pid": self._pid_metrics,
                },
                "sensors": {
                    "d1_front": uart_data["d1_front"],
                    "d2_rear": uart_data["d2_rear"],
                    "d3_left": uart_data["d3_left"],
                    "d4_right": uart_data["d4_right"],
                    # Legacy aliases
                    "d1_front_left": uart_data["d1_front"],
                    "d2_front_right": uart_data["d2_rear"],
                    "obstacle_stop_cm": self.cfg.obstacle_stop_cm,
                    "esp_state": uart_data["esp_state"],
                    "uart_connected": uart_data["connected"],
                    "simulation": uart_data["simulation"],
                    "rx_stale": uart_data["rx_stale"],
                    "sensor_bypass": uart_data["sensor_bypass"],
                    "port": uart_data["port"],
                    "last_tx": uart_data["last_tx"],
                    "tx_count": uart_data["tx_count"],
                    "rx_count": uart_data["rx_count"],
                    "fw_version": uart_data["fw_version"],
                    "esp_cfg_stop_cm": uart_data["esp_cfg_stop_cm"],
                    "cfg_synced": uart_data["cfg_synced"],
                    "cfg_sync_status": uart_data["cfg_sync_status"],
                },
                "diag": self._drive_diag_locked(),
                "settings": settings_snapshot,
                "pid_gains": settings_snapshot,
                "operators": {
                    "count": self.tracker.operator_db.count(),
                    "whitelist_only": self.tracker.operator_db.whitelist_only,
                    "scan": self.tracker.get_scan_status(),
                },
                "turn_calibration": self._turn_calibration_snapshot(),
                "demo": {
                    "is_demo_camera": self.camera.source_type == "DEMO_SIMULATOR",
                    "auto_motion": self.camera.demo_auto_motion,
                    "person_visible": self.camera.demo_person_visible,
                    "target_x_norm": round(self.camera.demo_target_x_norm, 2),
                    "target_dist_m": round(self.camera.demo_target_dist_m, 2),
                },
            }

    def _drive_diag_locked(self) -> Dict[str, object]:
        """What the follow logic saw, wanted and was allowed to do. Read it together with `sensors`."""
        det, pid = self._latest_det, self._pid_metrics
        info = self.tracker.get_result_info()
        distance = dict(det.distance_debug or {})
        sample_time = distance.pop("sample_time", None)
        sensor_age = self.uart.get_sensor_age_s()
        return {
            "monotonic_s": round(time.monotonic(), 3),
            "frame_seq": self._frame_seq,
            "ai_result_seq": info["result_seq"],
            "sensor_packet_seq": self.uart.get_stat_seq(),
            "sensor_age_s": None if sensor_age is None else round(sensor_age, 3),
            "detection_age_s": None if sample_time is None else round(time.monotonic() - sample_time, 3),
            "track_hits": det.track_hits,
            "distance": {
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in distance.items()},
                "accepted_source": det.distance_source,
                "used_m": pid.get("fused_distance_m"),
                "conflict": det.distance_conflict,
                "front_object": det.front_object,
            },
            "decision": {
                key: pid.get(key)
                for key in (
                    "base_reason", "limits", "asked_linear_pwm", "asked_angular_pwm", "allowed_left_pwm",
                    "allowed_right_pwm", "nav_state", "look_total_deg", "yaw_source",
                )
            },
            # The firmware does not send these; the commands above are not proof of motion
            "not_available": ["esp32_applied_pwm", "esp32_blocked_side", "raw_echo_us", "wheel_speed"],
        }

    def get_diagnostics(self) -> Dict[str, object]:
        uart_data = self.uart.get_telemetry()
        cpu_temp_c, thermal_state, target_ai_fps = self.tracker.get_thermal_status()
        with self._lock:
            det_name = self._latest_det.detector_name
            cam_src = self.camera.source_type
            mode = self.mode

        if cam_src == "DEMO_SIMULATOR":
            cam_status = "err" if not uart_data["simulation"] else "warn"
            cam_detail = "DEMO_SIMULATOR (реальна камера не знайдена)"
        else:
            cam_status = "ok"
            cam_detail = f"{cam_src} ({self.cfg.frame_width}x{self.cfg.frame_height})"

        ai_status = "ok" if "YOLOv8" in det_name else "warn"
        ai_detail = f"{det_name} (ліміт {target_ai_fps:.1f} Гц)"

        if uart_data["connected"]:
            uart_status = "ok"
            uart_detail = (
                f"{uart_data['port']} @ {self.cfg.serial_baudrate} "
                f"(TX:{uart_data['tx_count']} RX:{uart_data['rx_count']})"
            )
        elif uart_data["simulation"]:
            uart_status = "warn"
            uart_detail = f"SIM MODE ({self.cfg.serial_port} не підключено)"
        else:
            uart_status = "err"
            uart_detail = f"Помилка порту {uart_data['port']}"

        esp_state = str(uart_data["esp_state"])
        if uart_data["rx_stale"] or "TIMEOUT" in esp_state or "SENSOR_ERR" in esp_state:
            esp_status = "err"
        elif uart_data["simulation"] or "OBSTACLE" in esp_state or "BYPASS" in esp_state:
            esp_status = "warn"
        else:
            esp_status = "ok"
        esp_detail = (
            f"{esp_state} | П(D1):{uart_data['d1_front']} З(D2):{uart_data['d2_rear']} "
            f"Л(D3):{uart_data['d3_left']} Пр(D4):{uart_data['d4_right']} см"
        )

        uv = self.tracker.undervoltage_now
        th_hex = self.tracker.throttled_hex
        if uv:
            rpi_status = "err"
            rpi_detail = f"UNDERVOLTAGE (<4.63V)! CPU {cpu_temp_c:.1f}°C ({th_hex})"
        elif thermal_state not in ("NORMAL", "SLEEP_IDLE"):
            rpi_status = "warn"
            rpi_detail = f"CPU {cpu_temp_c:.1f}°C ({thermal_state}) | 5V OK ({th_hex})"
        else:
            rpi_status = "ok"
            rpi_detail = f"CPU {cpu_temp_c:.1f}°C ({thermal_state}) | 5V OK ({th_hex}) | Режим: {mode}"

        return {
            "stages": [
                {"id": "camera", "name": "1. Камера", "status": cam_status, "detail": cam_detail},
                {"id": "ai", "name": "2. ШІ-трекер", "status": ai_status, "detail": ai_detail},
                {"id": "uart", "name": "3. UART USB", "status": uart_status, "detail": uart_detail},
                {"id": "esp32", "name": "4. ESP32 + датчики", "status": esp_status, "detail": esp_detail},
                {"id": "rpi", "name": "5. RPi4 Живлення/CPU", "status": rpi_status, "detail": rpi_detail},
            ],
            "logs": ring_log_handler.get_entries(),
        }

    def _control_loop(self) -> None:
        target_period = 1.0 / float(self.cfg.target_fps)
        fps_filtered = float(self.cfg.target_fps)
        prev_loop_time = time.monotonic()

        while self._running:
            loop_start = time.monotonic()
            dt = max(0.001, loop_start - prev_loop_time)
            prev_loop_time = loop_start
            fps_filtered = 0.90 * fps_filtered + 0.10 * (1.0 / dt)

            try:
                self._control_tick(loop_start, fps_filtered)
            except Exception:
                self._on_control_error(loop_start)

            sleep_s = target_period - (time.monotonic() - loop_start)
            if sleep_s > 0.001:
                time.sleep(sleep_s)

    def _on_control_error(self, now: float) -> None:
        """Any failure inside a control tick stops the cart; the operator has to restart the mode."""
        self.uart.send_immediate_stop()
        if self.mode != "STOP" or (now - self._last_loop_error_log) >= 5.0:
            self._last_loop_error_log = now
            logger.exception("Control loop error - cart stopped")
        try:
            if self.mode != "STOP":
                self.set_mode("STOP")
            self.pid.status_reason = "CONTROL_LOOP_ERROR"
        except Exception:
            logger.exception("Could not switch to STOP after a control loop error")

    def _stop_on_link_loss(self) -> None:
        """A lost USB link ends AUTO/MANUAL: the cart must not drive off by itself on reconnect."""
        losses = self.uart.get_link_loss_count()
        if losses == self._seen_link_losses:
            return
        self._seen_link_losses = losses
        if self.mode != "STOP":
            logger.error("ESP32 link lost in %s mode - switching to STOP", self.mode)
            self.set_mode("STOP")

    def _control_tick(self, loop_start: float, fps_filtered: float) -> None:
        self._stop_on_link_loss()

        # Sensors: (D1 Front, D2 Rear, D3 Left, D4 Right)
        sensors_cm = self.uart.get_sensors_tuple()
        d1_front, d2_rear, _, _ = sensors_cm
        esp_state = str(self.uart.get_telemetry()["esp_state"])
        bypass = self.uart.is_sensor_bypass()
        if bypass:
            with self._lock:
                deadline = self._bypass_deadline
            if deadline > 0.0 and loop_start >= deadline:
                logger.warning("Bench sensor_bypass auto-reset after 60 s timeout.")
                self.set_sensor_bypass(False)
                bypass = False
            elif self.mode == "AUTO":
                self.set_sensor_bypass(False)
                bypass = False

        frame, demo_bbox = self.camera.read_frame()
        det = self.tracker.detect(
            frame,
            demo_bbox=demo_bbox,
            d1_front_cm=d1_front,
            sensor_bypass=bypass,
            us_seq=self.uart.get_stat_seq(),
        )

        urgent_stop_now = False
        with self._lock:
            current_mode = self.mode
            if self._turn_cal_active:
                yaw_deg, yaw_resp = self.yaw_estimator.update(frame, float(self.cfg.camera_hfov_deg))
                if yaw_resp >= 0.15 and abs(yaw_deg) >= 2.5 and self._turn_cal_pwm >= 80:
                    pwm_hit = max(50, min(240, int(self._turn_cal_pwm)))
                    self._turn_cal_active = False
                    self._turn_cal_result_pwm = pwm_hit
                    self._turn_cal_message = f"Авто-поріг знайдено: turn_min_pwm = {pwm_hit}"
                    self.pid.update_gains(turn_min_pwm=pwm_hit)
                    self.cfg.save_to_json()
                    self.mode = "STOP"
                    l_pwm = 0
                    r_pwm = 0
                    self.pid.status_reason = "TURN_CAL_AUTO_DONE"
                else:
                    if (loop_start - self._turn_cal_last_step_t) >= 0.40:
                        self._turn_cal_last_step_t = loop_start
                        self._turn_cal_pwm += 10
                        if self._turn_cal_pwm > 255:
                            self._turn_cal_pwm = 255
                            self._turn_cal_active = False
                            self._turn_cal_message = "Досягнуто 255 без руху — перевірте живлення та підлогу"
                            self.mode = "STOP"
                    if self._turn_cal_active:
                        l_pwm = self._turn_cal_pwm
                        r_pwm = -self._turn_cal_pwm
                        self.pid.status_reason = f"TURN_CAL ({self._turn_cal_pwm} PWM)"
                    else:
                        l_pwm = 0
                        r_pwm = 0
                        self.pid.status_reason = "TURN_CAL_DONE"
                metrics = {"error_x": 0.0, "error_h": 0.0, "linear_pwm": 0.0, "angular_pwm": float(l_pwm)}
            elif current_mode == "AUTO":
                if not self.uart.is_simulation_mode() and self.camera.source_type == "DEMO_SIMULATOR":
                    self.yaw_estimator.reset()
                    l_pwm = 0
                    r_pwm = 0
                    self.pid.status_reason = "CAMERA_FAULT_LOCKOUT"
                    metrics: Dict[str, Any] = {
                        "error_x": 0.0,
                        "error_h": 0.0,
                        "linear_pwm": 0.0,
                        "angular_pwm": 0.0,
                    }
                else:
                    if self.pid.needs_visual_yaw():
                        vis_yaw_deg, vis_yaw_resp = self.yaw_estimator.update(
                            frame, float(self.cfg.camera_hfov_deg)
                        )
                    else:
                        self.yaw_estimator.reset()
                        vis_yaw_deg, vis_yaw_resp = None, 0.0
                    l_pwm, r_pwm, metrics = self.pid.compute_auto_command(
                        detected=det.detected,
                        cx=det.cx,
                        cy=det.cy,
                        box_height=det.box_height,
                        box_width=det.box_width,
                        sensors_cm=sensors_cm,
                        vx=det.vx,
                        v_box_height=det.v_box_height,
                        posture_state=det.posture_state,
                        sensor_bypass=bypass,
                        distance_m=det.distance_m,
                        v_distance_mps=det.v_distance_mps,
                        distance_source=det.distance_source,
                        bearing_deg=det.bearing_deg,
                        distance_conflict=det.distance_conflict,
                        front_object=det.front_object,
                        track_hits=det.track_hits,
                        esp_state=esp_state,
                        visual_yaw_deg=vis_yaw_deg,
                        visual_yaw_response=vis_yaw_resp,
                    )
            elif current_mode == "MANUAL":
                if loop_start - self._manual_last_cmd_time > 0.60:
                    self._manual_left_pwm = 0
                    self._manual_right_pwm = 0
                l_pwm = self._manual_left_pwm
                r_pwm = self._manual_right_pwm

                # Front (D1) / rear (D2) protection in MANUAL mode:
                #   - Hard stop <= obstacle_stop_cm, released with 8 cm hysteresis + 0.35 s latch
                #     (avoids pulsing into soft-clothed legs when the reading jitters 32 <-> 38 cm)
                #   - Proportional slowdown between obstacle_stop_cm and obstacle_slow_cm (35..75 cm)
                #     so the cart does not hit an obstacle at full speed
                blocked_reason = ""
                slow_reason = ""
                if not bypass:
                    stop_cm = int(self.cfg.obstacle_stop_cm)
                    slow_cm = max(stop_cm + 5, int(self.cfg.obstacle_slow_cm))
                    release_cm = stop_cm + 8

                    if d1_front <= stop_cm:
                        self._manual_front_blocked = True
                        self._manual_front_block_until = loop_start + 0.35
                    elif (
                        self._manual_front_blocked
                        and d1_front >= release_cm
                        and loop_start >= self._manual_front_block_until
                    ):
                        self._manual_front_blocked = False

                    if d2_rear <= stop_cm:
                        self._manual_rear_blocked = True
                        self._manual_rear_block_until = loop_start + 0.35
                    elif (
                        self._manual_rear_blocked
                        and d2_rear >= release_cm
                        and loop_start >= self._manual_rear_block_until
                    ):
                        self._manual_rear_blocked = False

                    # Front hard clamp (always permits backing away with negative PWM)
                    if self._manual_front_blocked and (l_pwm > 0 or r_pwm > 0):
                        l_pwm = min(0, l_pwm)
                        r_pwm = min(0, r_pwm)
                        blocked_reason = f"MANUAL_BLOCKED_FRONT ({d1_front}cm)"
                    elif (
                        d1_front < slow_cm
                        and ((l_pwm > 0 and r_pwm >= 0) or (r_pwm > 0 and l_pwm >= 0))
                    ):
                        frac = max(0.0, (d1_front - stop_cm) / float(slow_cm - stop_cm))
                        scale = max(0.25, min(1.0, frac))
                        l_pwm = int(round(l_pwm * scale))
                        r_pwm = int(round(r_pwm * scale))
                        if 0 < l_pwm < self.cfg.min_effective_pwm:
                            l_pwm = 0
                        if 0 < r_pwm < self.cfg.min_effective_pwm:
                            r_pwm = 0
                        slow_reason = f"MANUAL_SLOW_FRONT ({d1_front}cm)"

                    # Rear hard clamp (always permits pulling forward with positive PWM)
                    if self._manual_rear_blocked and (l_pwm < 0 or r_pwm < 0):
                        l_pwm = max(0, l_pwm)
                        r_pwm = max(0, r_pwm)
                        blocked_reason = f"MANUAL_BLOCKED_REAR ({d2_rear}cm)"
                    elif (
                        d2_rear < slow_cm
                        and ((l_pwm < 0 and r_pwm <= 0) or (r_pwm < 0 and l_pwm <= 0))
                    ):
                        frac = max(0.0, (d2_rear - stop_cm) / float(slow_cm - stop_cm))
                        scale = max(0.25, min(1.0, frac))
                        l_pwm = int(round(l_pwm * scale))
                        r_pwm = int(round(r_pwm * scale))
                        if -self.cfg.min_effective_pwm < l_pwm < 0:
                            l_pwm = 0
                        if -self.cfg.min_effective_pwm < r_pwm < 0:
                            r_pwm = 0
                        if not slow_reason:
                            slow_reason = f"MANUAL_SLOW_REAR ({d2_rear}cm)"
                else:
                    self._manual_front_blocked = False
                    self._manual_rear_blocked = False

                is_blocked_now = bool(blocked_reason)
                if is_blocked_now and not self._prev_manual_blocked and l_pwm == 0 and r_pwm == 0:
                    urgent_stop_now = True
                self._prev_manual_blocked = is_blocked_now

                if blocked_reason:
                    self.pid.status_reason = blocked_reason
                elif slow_reason:
                    self.pid.status_reason = slow_reason
                elif l_pwm == 0 and r_pwm == 0:
                    self.pid.status_reason = "MANUAL_IDLE"
                else:
                    self.pid.status_reason = "MANUAL_BYPASS_DRIVING" if bypass else "MANUAL_DRIVING"
                metrics = {"error_x": 0.0, "error_h": 0.0, "linear_pwm": 0.0, "angular_pwm": 0.0}
            else:
                self._prev_manual_blocked = False
                l_pwm = 0
                r_pwm = 0
                self.pid.status_reason = "EMERGENCY_OR_USER_STOP"
                metrics = {"error_x": 0.0, "error_h": 0.0, "linear_pwm": 0.0, "angular_pwm": 0.0}

            self._latest_det = det
            self._left_pwm = l_pwm
            self._right_pwm = r_pwm
            self._pid_metrics = metrics
            self._fps = fps_filtered
            self._latest_raw_frame = frame
            self._latest_sensors_cm = sensors_cm
            self._frame_seq += 1
            self._frame_cond.notify_all()
            out_l, out_r = self._apply_motor_calibration(l_pwm, r_pwm)
            cam_fault_now = self.pid.status_reason == "CAMERA_FAULT_LOCKOUT"

            # Still under the lock: a STOP request that arrives now must not be overwritten by the
            # command computed a moment earlier for the previous mode.
            if urgent_stop_now:
                self.uart.send_immediate_stop()
            else:
                self.uart.set_motor_pwm(out_l, out_r)

        esp_state_now = str(self.uart.get_telemetry().get("esp_state", ""))
        if esp_state_now != self._last_logged_esp_state:
            if self._last_logged_esp_state:
                if any(k in esp_state_now for k in ("TIMEOUT", "SENSOR_ERR", "OBSTACLE", "ESTOP")):
                    logger.warning("ESP32 state changed: %s -> %s", self._last_logged_esp_state, esp_state_now)
                else:
                    logger.info("ESP32 state changed: %s -> %s", self._last_logged_esp_state, esp_state_now)
            self._last_logged_esp_state = esp_state_now

        uv_now = self.tracker.undervoltage_now
        if uv_now != self._last_logged_uv:
            if uv_now:
                logger.warning("RPi4 5V low voltage (<4.63V) reported (PWM throttling disabled).")
            else:
                logger.info("RPi4 5V power recovered (undervoltage cleared).")
            self._last_logged_uv = uv_now

        if cam_fault_now != self._last_logged_cam_fault:
            if cam_fault_now:
                logger.error("CAMERA_FAULT_LOCKOUT: AUTO blocked because real camera is unavailable.")
            self._last_logged_cam_fault = cam_fault_now


supervisor = RobotCartSupervisor()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/sw.js")
def pwa_service_worker():
    sw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "sw.js")
    with open(sw_path, "r", encoding="utf-8") as fh:
        content = fh.read()
    resp = Response(content, mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


def _list_wifi_profiles(active_con: str = "") -> List[Dict[str, Any]]:
    profiles: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["nmcli", "-t", "-f", "NAME,TYPE,AUTOCONNECT-PRIORITY", "con", "show"],
            text=True,
            timeout=2.0,
        ).strip()
        for line in out.splitlines():
            parts = line.rsplit(":", 2)
            if len(parts) == 3 and parts[1] == "802-11-wireless":
                name = parts[0]
                try:
                    prio = int(parts[2])
                except ValueError:
                    prio = 0
                profiles.append(
                    {
                        "name": name,
                        "priority": prio,
                        "active": name == active_con,
                        "is_ap": name == "cartap",
                    }
                )
        profiles.sort(key=lambda p: (-int(p["priority"]), str(p["name"])))
    except Exception:
        pass
    return profiles


@app.route("/api/network", methods=["GET"])
def api_network():
    hostname = socket.gethostname() or "cart"
    ips: List[str] = []
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2.0).strip()
        ips = [tok for tok in out.split() if tok and ":" not in tok]
    except Exception:
        pass

    active_con = ""
    mode = "other"
    try:
        nm = subprocess.check_output(
            ["nmcli", "-t", "-f", "NAME,TYPE,DEVICE", "con", "show", "--active"],
            text=True,
            timeout=2.0,
        ).strip()
        for line in nm.splitlines():
            parts = line.split(":")
            if len(parts) >= 3 and parts[1] == "802-11-wireless":
                active_con = parts[0]
                if active_con == "cartap" or "192.168.4.1" in ips:
                    mode = "ap"
                else:
                    mode = "wifi"
                break
    except Exception:
        if "192.168.4.1" in ips:
            mode = "ap"

    primary_ip = "192.168.4.1" if mode == "ap" else (ips[0] if ips else "192.168.4.1")
    primary_url = f"http://{primary_ip}/"
    profiles = _list_wifi_profiles(active_con)
    return jsonify(
        {
            "ok": True,
            "hostname": hostname,
            "mdns_url": f"http://{hostname}.local/",
            "ap_url": "http://192.168.4.1/",
            "ips": ips,
            "active_connection": active_con,
            "mode": mode,
            "primary_url": primary_url,
            "profiles": profiles,
            "can_switch": os.path.exists(NET_SWITCH_HELPER),
        }
    )


@app.route("/api/network/switch", methods=["POST"])
def api_network_switch():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    with supervisor._lock:
        if supervisor.mode != "STOP":
            return jsonify({"ok": False, "error": "Перемикання мережі дозволено лише в режимі STOP"}), 409

    profile = str(data.get("profile", "")).strip()
    if not profile or not re.fullmatch(r"[A-Za-z0-9._'][A-Za-z0-9._\-' ]{0,63}", profile):
        return jsonify({"ok": False, "error": "Некоректна назва Wi-Fi профілю"}), 400

    valid_names = {p["name"] for p in _list_wifi_profiles()}
    if valid_names and profile not in valid_names:
        return jsonify({"ok": False, "error": f"Профіль '{profile}' не знайдено в NetworkManager"}), 400

    if not os.path.exists(NET_SWITCH_HELPER):
        return jsonify(
            {
                "ok": False,
                "error": "Потрібно одноразово виконати sudo ./tools/setup_network.sh",
            }
        ), 503

    def _do_switch():
        global _net_confirm_pending
        time.sleep(0.8)
        try:
            if _run_net_helper(profile, timeout_s=70.0) == 0:
                with _net_confirm_lock:
                    _net_confirm_pending = True
        except Exception as exc:
            logger.error("Network switch to '%s' failed: %s", profile, exc)

    threading.Thread(target=_do_switch, name="NetSwitchThread", daemon=True).start()
    hint = (
        "Підключіться до Wi-Fi CART-AP і відкрийте http://192.168.4.1 протягом 2 хв, "
        "інакше повернеться попередня мережа"
        if profile == "cartap"
        else f"Перемикаємося на '{profile}'. Відкрийте сторінку візка в цій мережі протягом 2 хв, "
        "інакше повернеться попередня"
    )
    return jsonify({"ok": True, "profile": profile, "message": hint})


@app.route("/manifest.json")
def pwa_manifest():
    return jsonify(
        {
            "name": "Візок — Керування",
            "short_name": "Візок",
            "description": "Роботизований візок-помічник (Target Tracking Assistant Cart)",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0d1117",
            "theme_color": "#0d1117",
            "orientation": "any",
            "icons": [
                {
                    "src": "/static/icon.svg",
                    "sizes": "any",
                    "type": "image/svg+xml",
                    "purpose": "any maskable",
                }
            ],
        }
    )


def _check_admin_pin(data: Optional[Dict[str, Any]] = None):
    expected = os.environ.get("CART_ADMIN_PIN", "").strip()
    if not expected:
        return None
    supplied = (request.headers.get("X-Cart-Pin") or "").strip()
    if not supplied and isinstance(data, dict) and data.get("pin") is not None:
        supplied = str(data.get("pin")).strip()
    if supplied != expected:
        return jsonify({"ok": False, "pin_required": True, "error": "Потрібен правильний PIN-код"}), 403
    return None


def _mjpeg_generator(release_cb):
    last_seq = -1
    last_send = 0.0
    try:
        while True:
            jpeg = supervisor.get_jpeg_frame(last_seq=last_seq)
            with supervisor._lock:
                last_seq = supervisor._frame_seq
                min_interval = 0.100 if supervisor._video_eco else 0.050
            if jpeg is not None:
                now = time.monotonic()
                elapsed = now - last_send
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                last_send = time.monotonic()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            else:
                time.sleep(0.02)
    finally:
        release_cb()


@app.route("/video_feed")
def video_feed():
    with supervisor._lock:
        if supervisor._stream_clients >= 4:
            return Response("Too many active MJPEG stream clients (max 4)", status=503)
        supervisor._stream_clients += 1
        supervisor.tracker.set_stream_active(True)

    released = False

    def _release_stream_client() -> None:
        nonlocal released
        with supervisor._lock:
            if released:
                return
            released = True
            supervisor._stream_clients = max(0, supervisor._stream_clients - 1)
            supervisor.tracker.set_stream_active(supervisor._stream_clients > 0)

    resp = Response(
        _mjpeg_generator(_release_stream_client),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    resp.call_on_close(_release_stream_client)
    return resp


@app.route("/api/video_mode", methods=["POST"])
def api_video_mode():
    data = request.get_json(silent=True) or {}
    eco = supervisor.set_video_eco(bool(data.get("eco", False)))
    return jsonify({"ok": True, "video_eco": eco})


@app.route("/api/telemetry", methods=["GET"])
def api_telemetry():
    return jsonify(supervisor.get_full_telemetry())


@app.route("/api/logs", methods=["GET"])
def api_logs():
    return jsonify(supervisor.get_diagnostics())


@app.route("/api/logs/clear", methods=["POST"])
def api_logs_clear():
    ring_log_handler.clear()
    logger.info("Diagnostics log cleared by operator.")
    return jsonify({"ok": True})


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(silent=True) or {}
    requested = str(data.get("mode", "STOP"))
    if requested.strip().upper() != "STOP":  # STOP is always free, starting to move is not
        pin_err = _check_admin_pin(data)
        if pin_err is not None:
            return pin_err
    active_mode = supervisor.set_mode(requested)
    return jsonify({"ok": True, "mode": active_mode})


@app.route("/api/manual", methods=["POST"])
def api_manual():
    data = request.get_json(silent=True) or {}
    try:
        joy_x = float(data.get("x", 0.0))
        joy_y = float(data.get("y", 0.0))
        if not (math.isfinite(joy_x) and math.isfinite(joy_y)):
            raise ValueError("non-finite")
        raw_max_pwm = data.get("max_pwm")
        if raw_max_pwm is not None:
            max_pwm_f = float(raw_max_pwm)
            if not math.isfinite(max_pwm_f):
                raise ValueError("non-finite max_pwm")
            max_pwm = int(round(max_pwm_f))
        else:
            max_pwm = None
        raw_seq = data.get("seq")
        seq = int(raw_seq) if raw_seq is not None else None
        raw_sid = data.get("sid")
        sid = str(raw_sid)[:64] if raw_sid is not None else None
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid numeric manual vector"}), 400
    if joy_x != 0.0 or joy_y != 0.0:
        pin_err = _check_admin_pin(data)
        if pin_err is not None:
            return pin_err
    applied = supervisor.set_manual_vector(joy_x, joy_y, max_pwm, seq=seq, sid=sid)
    return jsonify({"ok": True, "dropped": not applied})


@app.route("/api/settings", methods=["POST"])
@app.route("/api/pid", methods=["POST"])
def api_settings():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    clean, errors = CartConfig.validate_settings(data)
    if errors and not clean:
        return jsonify({"ok": False, "errors": errors}), 400
    with supervisor._lock:
        supervisor.pid.update_gains(**clean)
        saved = supervisor.cfg.save_to_json()
    settings_now = supervisor.cfg.settings_dict()
    if any(k in clean for k in ("obstacle_stop_cm", "min_effective_pwm")):
        threading.Thread(
            target=supervisor.uart.sync_esp32_config,
            name="ESP32CfgSync",
            daemon=True,
        ).start()
    logger.info("Updated %d system setting(s) (saved=%s)", len(clean), saved)
    return jsonify(
        {
            "ok": True,
            "saved": saved,
            "updated_count": len(clean),
            "errors": errors,
            "settings": settings_now,
            "pid_gains": settings_now,
            "target_box_height_px": supervisor.cfg.target_box_height_px,
        }
    )


@app.route("/api/settings/reset", methods=["POST"])
def api_settings_reset():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    with supervisor._lock:
        saved = supervisor.cfg.reset_to_defaults(save=True)
        supervisor.pid.sync_from_config()
    settings_now = supervisor.cfg.settings_dict()
    threading.Thread(
        target=supervisor.uart.sync_esp32_config,
        name="ESP32CfgSync",
        daemon=True,
    ).start()
    logger.info("System settings reset to factory defaults (%d parameters).", len(settings_now))
    return jsonify({"ok": True, "saved": saved, "settings": settings_now, "pid_gains": settings_now})


@app.route("/api/sensor_bypass", methods=["POST"])
def api_sensor_bypass():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    want_bypass = bool(data.get("bypass", False))
    if want_bypass and supervisor.mode == "AUTO":
        return jsonify({"ok": False, "error": "Обхід датчиків недоступний в режимі АВТО"}), 409
    active = supervisor.set_sensor_bypass(want_bypass)
    return jsonify(
        {
            "ok": True,
            "sensor_bypass": active,
            "sensor_bypass_remaining_s": supervisor.get_bypass_remaining_s(),
        }
    )


@app.route("/api/uart/reconnect", methods=["POST"])
def api_uart_reconnect():
    connected = supervisor.uart.reconnect()
    return jsonify({"ok": True, "connected": connected, "port": supervisor.cfg.serial_port})


@app.route("/api/esp32/flash", methods=["GET", "POST"])
def api_esp32_flash():
    if request.method == "GET":
        return jsonify(
            {"ok": True, "flashing": supervisor._esp_flashing, "status": supervisor._esp_flash_status}
        )
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    with supervisor._lock:
        if supervisor.mode != "STOP":
            return jsonify({"ok": False, "error": "Перепрошивка дозволена лише в режимі STOP"}), 409
    if not supervisor._esp_flash_lock.acquire(blocking=False):
        return jsonify({"ok": False, "error": "Перепрошивка вже виконується"}), 409

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "flash_esp32.sh")
    if not os.path.exists(script_path):
        supervisor._esp_flash_lock.release()
        return jsonify({"ok": False, "error": "tools/flash_esp32.sh не знайдено"}), 404

    port = supervisor.cfg.serial_port

    supervisor._esp_flashing = True

    def _run_flash():
        supervisor._esp_flash_status = "Перепрошивка ESP32..."
        try:
            logger.info("Starting ESP32 firmware flash via %s (port=%s)", script_path, port)
            # The script must not stop robot-cart.service here: it runs inside that service. The app
            # releases the serial port itself instead.
            supervisor.uart.suspend()
            proc = subprocess.run(
                ["bash", script_path, port],
                capture_output=True,
                text=True,
                timeout=900,
                env={**os.environ, "CART_FLASH_FROM_APP": "1"},
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            if proc.returncode == 0:
                supervisor._esp_flash_status = out.splitlines()[-1] if out else "OK"
                logger.info("ESP32 flash finished: %s", supervisor._esp_flash_status)
            else:
                supervisor._esp_flash_status = f"Помилка ({proc.returncode}): {out[-300:]}"
                logger.error("ESP32 flash failed: %s", supervisor._esp_flash_status)
        except Exception as exc:
            supervisor._esp_flash_status = f"Помилка: {exc}"
            logger.error("ESP32 flash exception: %s", exc)
        finally:
            supervisor.uart.resume()
            supervisor._esp_flashing = False
            supervisor._esp_flash_lock.release()

    threading.Thread(target=_run_flash, name="ESP32FlashThread", daemon=True).start()
    return jsonify({"ok": True, "message": "Перепрошивка ESP32 запущена — дивіться журнал діагностики"})


@app.route("/api/system/poweroff", methods=["POST"])
def api_system_poweroff():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    with supervisor._lock:
        if supervisor.mode != "STOP":
            return jsonify({"ok": False, "error": "Вимкнення дозволено лише в режимі STOP"}), 409
    supervisor.uart.send_immediate_stop()
    try:
        proc = subprocess.run(
            ["sudo", "-n", "/usr/bin/systemctl", "poweroff"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0:
            return jsonify(
                {
                    "ok": False,
                    "error": "Потрібно одноразово виконати sudo ./tools/setup_sd_protect.sh",
                    "detail": (proc.stderr or proc.stdout).strip(),
                }
            ), 503
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Не вдалося вимкнути: {exc}"}), 503
    logger.warning("System poweroff triggered via Web UI.")
    return jsonify({"ok": True, "message": "Raspberry Pi вимикається... Зачекайте 15 с перед відключенням живлення."})


@app.route("/api/calibrate_distance", methods=["POST"])
def api_calibrate_distance():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    try:
        dist_m = float(data.get("distance_m", 1.25))
        if not math.isfinite(dist_m):
            raise ValueError("non-finite")
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Некоректна відстань калібрування"}), 400
    ok, msg, new_pitch = supervisor._calibrate_pitch_from_feet(dist_m)
    if not ok:
        return jsonify({"ok": False, "error": msg}), 400
    settings_now = supervisor.cfg.settings_dict()
    return jsonify(
        {
            "ok": True,
            "message": msg,
            "camera_pitch_deg": new_pitch,
            "distance_m": round(max(0.5, min(5.0, dist_m)), 2),
            "settings": settings_now,
            "pid_gains": settings_now,
        }
    )


@app.route("/api/calibrate_turn/start", methods=["POST"])
def api_calibrate_turn_start():
    pin_err = _check_admin_pin(request.get_json(silent=True))
    if pin_err is not None:
        return pin_err
    res = supervisor.start_turn_calibration()
    return jsonify(res), (200 if res.get("ok") else 409)


@app.route("/api/calibrate_turn/confirm", methods=["POST"])
def api_calibrate_turn_confirm():
    pin_err = _check_admin_pin(request.get_json(silent=True))
    if pin_err is not None:
        return pin_err
    return jsonify(supervisor.confirm_turn_calibration())


@app.route("/api/calibrate_turn/cancel", methods=["POST"])
def api_calibrate_turn_cancel():
    return jsonify(supervisor.cancel_turn_calibration())


@app.route("/api/target_lock", methods=["POST"])
def api_target_lock():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    want_lock = bool(data.get("lock", True))
    locked = supervisor.tracker.set_target_color_lock(want_lock)
    return jsonify({"ok": True, "target_locked": locked})


@app.route("/api/operators", methods=["GET"])
def api_operators_list():
    return jsonify(
        {
            "ok": True,
            "operators": supervisor.tracker.operator_db.list_public(),
            "whitelist_only": supervisor.tracker.operator_db.whitelist_only,
            "scan": supervisor.tracker.get_scan_status(),
        }
    )


@app.route("/api/operators/scan", methods=["POST"])
def api_operators_scan():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    name = str(data.get("name", "")).strip()
    try:
        duration_s = float(data.get("duration_s", 4.5))
        if not math.isfinite(duration_s):
            raise ValueError("non-finite duration_s")
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Некоректна тривалість сканування"}), 400
    calibrate_125m = bool(data.get("calibrate_125m", False))
    res = supervisor.tracker.start_operator_scan(
        name=name, duration_s=duration_s, calibrate_125m=calibrate_125m
    )
    status = 200 if res.get("ok") else 400
    return jsonify(res), status


@app.route("/api/operators/cancel", methods=["POST"])
def api_operators_cancel():
    supervisor.tracker.cancel_operator_scan()
    return jsonify({"ok": True, "scan": supervisor.tracker.get_scan_status()})


@app.route("/api/operators/<op_id>", methods=["DELETE"])
def api_operators_delete(op_id: str):
    pin_err = _check_admin_pin()
    if pin_err is not None:
        return pin_err
    removed = supervisor.tracker.operator_db.delete_operator(op_id)
    if not removed:
        return jsonify({"ok": False, "error": "Оператора не знайдено"}), 404
    logger.info("Deleted operator profile id=%s", op_id)
    return jsonify({"ok": True, "operators": supervisor.tracker.operator_db.list_public()})


@app.route("/api/operators/whitelist", methods=["POST"])
def api_operators_whitelist():
    data = request.get_json(silent=True) or {}
    pin_err = _check_admin_pin(data)
    if pin_err is not None:
        return pin_err
    enabled = bool(data.get("whitelist_only", False))
    active = supervisor.tracker.operator_db.set_whitelist_only(enabled)
    logger.info("Operator whitelist-only mode set to: %s", active)
    return jsonify({"ok": True, "whitelist_only": active})


@app.route("/api/demo", methods=["POST"])
def api_demo():
    data = request.get_json(silent=True) or {}
    try:
        if "auto_motion" in data:
            supervisor.camera.demo_auto_motion = bool(data["auto_motion"])
        if "person_visible" in data:
            supervisor.camera.demo_person_visible = bool(data["person_visible"])
        if "target_x_norm" in data:
            val_x = float(data["target_x_norm"])
            if not math.isfinite(val_x):
                raise ValueError("non-finite target_x_norm")
            supervisor.camera.demo_target_x_norm = max(0.05, min(0.95, val_x))
        if "target_dist_m" in data:
            val_d = float(data["target_dist_m"])
            if not math.isfinite(val_d):
                raise ValueError("non-finite target_dist_m")
            supervisor.camera.demo_target_dist_m = max(0.75, min(2.60, val_d))

        preset = data.get("sim_preset")
        if preset == "clear":
            supervisor.uart.set_simulated_distances(None, None, None, None)
        elif preset == "slowdown":
            supervisor.uart.set_simulated_distances(55, 160, 150, 150)
        elif preset == "side_left":
            supervisor.uart.set_simulated_distances(140, 145, 26, 150)
        elif preset == "side_right":
            supervisor.uart.set_simulated_distances(140, 145, 150, 26)
        elif preset == "rear_stop":
            supervisor.uart.set_simulated_distances(160, 22, 150, 150)
        elif preset == "stop":
            supervisor.uart.set_simulated_distances(24, 150, 150, 150)
        elif all(k in data for k in ("d1", "d2", "d3", "d4")):
            supervisor.uart.set_simulated_distances(
                int(data["d1"]), int(data["d2"]), int(data["d3"]), int(data["d4"])
            )
        elif "sim_obstacle" in data:
            if data["sim_obstacle"]:
                supervisor.uart.set_simulated_distances(24, 150, 150, 150)
            else:
                supervisor.uart.set_simulated_distances(None, None, None, None)
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True})


def _handle_shutdown_signal(signum: int, _frame: Any) -> None:
    logger.info("Received signal %d — stopping RobotCartSupervisor cleanly...", signum)
    supervisor.stop()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_shutdown_signal)
    supervisor.start()
    atexit.register(supervisor.stop)
    app.run(
        host=CONFIG.flask_host,
        port=CONFIG.flask_port,
        debug=False,
        threaded=True,
    )
