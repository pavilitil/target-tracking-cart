#!/usr/bin/env python3
"""
Test suites (run as a script; no hardware needed):
  1. PID control: FUSED_US fusion, front/rear stop, occlusion, crouch, TTC
  2. Corner pass and search pivot
  3. Alpha-beta filter, NCNN priority, OpenMP wait policy, SLEEP_IDLE/ECO_IDLE
  4. Operator scan, operators.json persistence, whitelist
  5. UART protocol, bypass flag, stale RX, fast STOP
  6. Settings persistence, validation, reset_to_defaults()
  7. MANUAL mode front/rear clamp, bench bypass, motor trim/inversion
  8. Flask UI, PWA manifest, REST endpoints
  9. follow-v2 geometry, curve steering, closed-loop stability, and LOOK search
 10. Fail-safe behaviour with a fake ESP32: loop crash/hang, bypass in AUTO, USB replug, reboot
 11. Follow loop on the geometry of the real cart (0.14 m, +20 deg, 36 deg) with lost echoes
 12. ESP32 firmware compiled for the PC (skipped without a C++ compiler)
 13-16. test_follow.py: obstacle protection, distance to the person, blocked turns and search,
        closed loop with false echoes and the telemetry of the decisions
"""

from collections import deque
import atexit
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

# Never touch the cart's own settings, operators, camera or PIN: set before the project imports
_TEST_DIR = tempfile.mkdtemp(prefix="cart_test_")
atexit.register(shutil.rmtree, _TEST_DIR, ignore_errors=True)
os.environ["CART_SETTINGS_FILE"] = os.path.join(_TEST_DIR, "settings.json")
os.environ["CART_OPERATORS_FILE"] = os.path.join(_TEST_DIR, "operators.json")
os.environ["CART_FORCE_DEMO_CAMERA"] = "1"
os.environ.pop("CART_ADMIN_PIN", None)

import cv2
import numpy as np

from config import CONFIG, CartConfig
from pid_controller import DualPIDCartController
import uart_comm
from uart_comm import UARTBridge
import test_follow
from vision_tracker import (
    AlphaBetaFilter1D,
    OperatorDatabase,
    PersonTracker,
    VisualYawEstimator,
    compute_camera_focal_px,
    estimate_distance,
    extract_dual_zone_hist,
)


def _make_person_frame(
    cx: int,
    cy: int,
    bw: int,
    bh: int,
    torso_bgr=(20, 40, 220),
    pants_bgr=(190, 80, 30),
):
    frame = np.full((480, 640, 3), 24, dtype=np.uint8)
    x1 = max(0, cx - bw // 2)
    x2 = min(639, cx + bw // 2)
    y1 = max(0, cy - bh // 2)
    y2 = min(479, cy + bh // 2)
    mid_y = y1 + int((y2 - y1) * 0.56)
    frame[y1:mid_y, x1:x2] = torso_bgr
    frame[mid_y:y2, x1:x2] = pants_bgr
    return frame, (x1, y1, x2, y2)


# Suite 1: PID, FUSED_US, front/rear stop, occlusion, crouch, TTC
def test_1_dual_pid_fused_us_and_360_safety():
    cfg = CartConfig()
    ctrl = DualPIDCartController(cfg)
    t0 = 100.0

    # 1a. Far person centered -> FUSED_US with front D1=180 cm -> drives forward (ramp > min_effective_pwm)
    for step in range(3):
        l, r, m = ctrl.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=180,
            sensors_cm=(180, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033
        )
    assert l > 0 and r > 0 and abs(l - r) <= 2, f"Expected straight forward: L={l}, R={r}"
    assert m["distance_source"] == "FUSED_US", f"Expected FUSED_US fusion, got {m}"

    # 1b. Hold band with FUSED_US (D1=125 cm, box_height=280) -> stays still
    ctrl.reset()
    l, r, m = ctrl.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=280,
        sensors_cm=(125, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0
    )
    assert l == 0 and r == 0 and "TARGET_DIST_OK" in ctrl.status_reason

    # 1c. Front obstacle (D1 < 35 cm) -> hard forward stop
    l, r, _ = ctrl.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=170,
        sensors_cm=(24, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + 0.1
    )
    assert l <= 0 and r <= 0 and "OBSTACLE_FRONT_STOP" in ctrl.status_reason

    # 1d. Rear obstacle (D2 < 35 cm) with reverse enabled -> blocks reverse
    cfg_rev = CartConfig(speed_max_reverse_pwm=120)
    ctrl_rev = DualPIDCartController(cfg_rev)
    for step in range(4):
        l, r, _ = ctrl_rev.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=400,
            sensors_cm=(250, 22, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.04
        )
    assert l >= 0 and r >= 0 and "OBSTACLE_REAR_STOP" in ctrl_rev.status_reason, (
        f"Rear obstacle must block reverse: L={l}, R={r}, reason={ctrl_rev.status_reason}"
    )

    # 1e. Visual TTC Looming Brake
    ctrl.reset()
    l, r, _ = ctrl.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=200,
        sensors_cm=(260, 200, 150, 150), vx=0.0, v_box_height=150.0, now=t0
    )
    assert l == 0 and r == 0 and ctrl.status_reason == "TTC_LOOMING_BRAKE"

    # 1f. Crouch Hold
    l, r, _ = ctrl.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=180,
        sensors_cm=(260, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + 0.1,
        posture_state="CROUCHED"
    )
    assert l == 0 and r == 0 and "POSTURE_HOLD" in ctrl.status_reason

    # 1g. Short calm loss window (< 1.0s): linear decays smoothly, steering stays 0
    ctrl_occ = DualPIDCartController(CartConfig(corner_search_enabled=False))
    for i in range(6):
        ctrl_occ.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=175,
            sensors_cm=(220, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + i * 0.033
        )
    l_hold, r_hold, m_hold = ctrl_occ.compute_auto_command(
        detected=False, cx=320, cy=240, box_height=0,
        sensors_cm=(220, 200, 150, 150), now=t0 + 0.50
    )
    assert l_hold > 0 and r_hold > 0 and m_hold["angular_pwm"] == 0.0 and "OCCLUSION_HOLD" in ctrl_occ.status_reason
    # 1h. FUSED_US guard: far wall behind close person (between legs) must NOT pull distance outward!
    ctrl_close = DualPIDCartController(CartConfig())
    l_cl, r_cl, m_cl = ctrl_close.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=410,
        sensors_cm=(175, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0
    )
    assert m_cl["distance_source"] == "CAMERA", f"Far US reading must not override close camera target: {m_cl}"
    assert l_cl <= 0 and r_cl <= 0, f"Cart must not accelerate forward into close person: L={l_cl}, R={r_cl}"
    # 1i. In-place pivot at the calibrated turn PWM
    ctrl_turn = DualPIDCartController(CartConfig())
    for step in range(20):
        l_t, r_t, m_t = ctrl_turn.compute_auto_command(
            detected=True, cx=540, cy=240, box_height=280,
            sensors_cm=(130, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=1.25, bearing_deg=20.0, distance_source="GROUND"
        )
    assert l_t == 255 and r_t == -255 and ctrl_turn.status_reason == "PIVOT_TO_TARGET", (
        f"Expected 100% 4WD right pivot: L={l_t}, R={r_t}, reason={ctrl_turn.status_reason}, m={m_t}"
    )

    # The burst ends by itself and is followed by a standstill, even with a frozen bearing
    reasons = []
    for step in range(20, 60):
        l_t, r_t, _ = ctrl_turn.compute_auto_command(
            detected=True, cx=540, cy=240, box_height=280,
            sensors_cm=(130, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=1.25, bearing_deg=20.0, distance_source="GROUND"
        )
        reasons.append((ctrl_turn.status_reason, l_t, r_t))
    assert ("PIVOT_SETTLE", 0, 0) in reasons, f"Pivot never paused: {reasons}"

    # Below the 13 deg threshold a standing cart does not twitch
    ctrl_small = DualPIDCartController(CartConfig())
    for step in range(20):
        l_s, r_s, _ = ctrl_small.compute_auto_command(
            detected=True, cx=430, cy=240, box_height=280,
            sensors_cm=(130, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=1.25, bearing_deg=11.0, distance_source="GROUND"
        )
        assert l_s == 0 and r_s == 0

    # Full-power option: outer track 100% (255), inner track slows down but does not reverse
    ctrl_curve = DualPIDCartController(CartConfig(ai_full_power_mode=True))
    for step in range(15):
        l_cv, r_cv, _ = ctrl_curve.compute_auto_command(
            detected=True, cx=520, cy=240, box_height=180,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=1.90, bearing_deg=18.0, distance_source="GROUND"
        )
    assert l_cv == 255 and 0 <= r_cv < l_cv, f"Outer must be 255 and inner >= 0: L={l_cv}, R={r_cv}"

    # Default: speed grows with distance and starts at drive_min_pwm
    assert CartConfig().ai_full_power_mode is False
    ctrl_mid = DualPIDCartController(CartConfig())
    for step in range(10):
        l_m, r_m, _ = ctrl_mid.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=230,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=1.60, v_distance_mps=0.0, distance_source="GROUND"
        )
    assert 95 <= l_m <= 160 and l_m == r_m, f"Expected proportional mid speed: L={l_m}, R={r_m}"

    ctrl_fwd = DualPIDCartController(CartConfig())
    for step in range(15):
        l_f, r_f, _ = ctrl_fwd.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=160,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=2.20, v_distance_mps=0.0, distance_source="GROUND"
        )
    assert l_f == r_f and l_f > l_m + 50, f"Expected fast forward drive at 2.20m: L={l_f}, R={r_f}"
    # The distance does not shrink (heavy cart, faster operator) -> more PWM is added
    for step in range(15, 75):
        l_b, r_b, _ = ctrl_fwd.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=160,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033,
            distance_m=2.20, v_distance_mps=0.0, distance_source="GROUND"
        )
    assert l_b == 255 and r_b == 255, f"Expected the drive boost to reach 255: L={l_b}, R={r_b}"
    print("[PASS] 1/16 PID, FUSED_US, front/rear stop, TTC, crouch, occlusion.")


# Suite 2: Stepped LOOK search (with optional PASS_CORNER) -> TARGET_LOST
def test_2_corridor_pass_corner_and_search_pivot():
    cfg = CartConfig(
        corner_search_enabled=True,
        corner_wall_cm=32,
        corner_clear_cm=65,
        corner_pass_max_s=1.8,
        corner_pass_pwm=85,
        search_step_deg=20.0,
        search_pause_s=0.35,
        search_max_deg=90.0,
        search_turn_rate_deg_s=40.0,
    )
    ctrl = DualPIDCartController(cfg)
    t = 200.0

    # Operator exits strictly near RIGHT edge (cx >= 580) AND moving outward (vx > 20)
    ctrl.compute_auto_command(
        detected=True, cx=595, cy=240, box_height=220,
        sensors_cm=(200, 200, 160, 25), vx=120.0, v_box_height=0.0, now=t
    )
    # After target_lost_timeout_s (1.0s) with wall still at 28 cm -> enters PASS_CORNER_RIGHT
    for step in range(6):
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=595, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 28), now=t + 1.05 + step * 0.05
        )
    assert "PASS_CORNER_RIGHT" in ctrl.status_reason, f"Expected PASS_CORNER_RIGHT, got {ctrl.status_reason}"
    assert l > 0 and r > 0 and m["nav_state"] == "PASS_CORNER"

    # Once right passage opens (>= 65 cm) -> transitions into stepped LOOK_TURN
    for step in range(10):
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=595, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 95), now=t + 1.45 + step * 0.04,
            visual_yaw_deg=1.0, visual_yaw_response=0.5,
        )
    assert "SEARCH_LOOK_RIGHT" in ctrl.status_reason, f"Expected SEARCH_LOOK_RIGHT, got {ctrl.status_reason}"
    assert l > 0 and r < 0 and m["nav_state"] == "LOOK_TURN", f"Expected right look turn: L={l}, R={r}"

    # Sweep past search_max_deg (90°) -> stops with TARGET_LOST
    cur_t = t + 2.0
    for _ in range(120):
        cur_t += 0.05
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=595, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 95), now=cur_t,
            visual_yaw_deg=3.0 if m["nav_state"] == "LOOK_TURN" else 0.0,
            visual_yaw_response=0.5,
        )
        if m["nav_state"] == "DONE":
            break
    assert l == 0 and r == 0 and ctrl.status_reason == "TARGET_LOST"

    # Stale exit_dir clears after target stays stably centered >= 0.5 s
    ctrl2 = DualPIDCartController(cfg)
    ctrl2.compute_auto_command(
        detected=True, cx=40, cy=240, box_height=240,
        sensors_cm=(200, 200, 160, 160), vx=-90.0, v_box_height=0.0, now=300.0
    )
    for step in range(4):
        ctrl2.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=240,
            sensors_cm=(200, 200, 160, 160), vx=0.0, v_box_height=0.0, now=300.5 + step * 0.3
        )
    for step in range(4):
        l_c, r_c, m_c = ctrl2.compute_auto_command(
            detected=False, cx=320, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 160), now=303.0 + step * 0.05
        )
        assert m_c["nav_state"] == "NONE" and m_c["angular_pwm"] == 0.0
    assert l_c == 0 and r_c == 0 and ctrl2.status_reason == "TARGET_LOST", (
        f"Stale exit_dir should have cleared: L={l_c}, R={r_c}, reason={ctrl2.status_reason}"
    )

    # Tight side wall (< 20 cm) blocks LOOK turn to prevent corner scraping
    ctrl3 = DualPIDCartController(cfg)
    ctrl3.compute_auto_command(
        detected=True, cx=600, cy=240, box_height=220,
        sensors_cm=(200, 200, 160, 100), vx=120.0, v_box_height=0.0, now=400.0
    )
    l_blk, r_blk, _ = ctrl3.compute_auto_command(
        detected=False, cx=600, cy=240, box_height=0,
        sensors_cm=(200, 200, 15, 100), now=401.2
    )
    assert l_blk == 0 and r_blk == 0 and "BLOCKED_SIDE" in ctrl3.status_reason
    print("[PASS] 2/16 PASS_CORNER -> stepped LOOK search -> TARGET_LOST.")


# Suite 3: Alpha-beta filter, NCNN priority, OpenMP, SLEEP_IDLE/ECO_IDLE
def test_3_alpha_beta_ncnn_and_thermal_sleep():
    assert os.environ.get("OMP_WAIT_POLICY") == "PASSIVE"
    assert os.environ.get("GOMP_SPINCOUNT") == "0"
    assert os.environ.get("OMP_NUM_THREADS") == "2"

    ab = AlphaBetaFilter1D(alpha=0.60, beta=0.20)
    ab.update(200.0, now=1.0)
    x1, v1 = ab.update(240.0, now=1.2)
    assert 200.0 < x1 <= 240.0 and v1 > 0.0
    x_pred, v_pred = ab.predict(now=1.35, decay_tau=0.45, max_horizon=0.30)
    assert x_pred > x1 and 0.0 < v_pred < v1

    with tempfile.TemporaryDirectory() as td:
        ncnn_dir = os.path.join(td, "models", "yolov8n_ncnn_model")
        os.makedirs(ncnn_dir, exist_ok=True)
        open(os.path.join(ncnn_dir, "model.ncnn.param"), "w").close()
        tracker = PersonTracker(
            CartConfig(preferred_detector="demo"),
            base_dir=td,
            operators_path=os.path.join(td, "operators.json"),
        )
        try:
            resolved, is_ncnn = tracker._resolve_yolo_model()
            assert is_ncnn is True and resolved == ncnn_dir

            # Thermal SLEEP_IDLE when STOP + no stream viewer
            tracker.set_operating_mode("STOP")
            tracker.set_stream_active(False)
            _, state, fps = tracker.get_thermal_status()
            assert state == "SLEEP_IDLE" and fps == 0.0, f"Expected SLEEP_IDLE, got {state}/{fps}"

            # Thermal ECO_IDLE (0.8 Hz) when STOP + viewer connected
            tracker.set_stream_active(True)
            _, state, fps = tracker.get_thermal_status()
            assert state == "ECO_IDLE" and abs(fps - 0.8) < 0.01
        finally:
            tracker.stop()
    print("[PASS] 3/16 OpenMP wait policy, alpha-beta filter, NCNN priority, SLEEP_IDLE/ECO_IDLE.")


# Suite 4: Operator scan, operators.json, whitelist
def test_4_operator_360_reid_scanner_and_whitelist():
    with tempfile.TemporaryDirectory() as td:
        ops_path = os.path.join(td, "operators.json")
        tracker = PersonTracker(
            CartConfig(preferred_detector="demo", min_color_similarity=0.35),
            base_dir=td,
            operators_path=ops_path,
        )
        try:
            owner_frame, owner_bbox = _make_person_frame(
                320, 240, 110, 260, torso_bgr=(15, 35, 225), pants_bgr=(200, 60, 25)
            )
            bystander_frame, bystander_bbox = _make_person_frame(
                320, 240, 110, 260, torso_bgr=(25, 210, 45), pants_bgr=(20, 180, 220)
            )

            # Start scan (short duration for deterministic test)
            res = tracker.start_operator_scan(name="Рома", duration_s=1.0, calibrate_125m=False)
            assert res["ok"] is True

            # Feed frames across scan duration
            for i in range(4):
                tracker.detect(owner_frame, demo_bbox=owner_bbox, now=time.monotonic())
                time.sleep(0.37)

            ops = tracker.operator_db.list_public()
            assert len(ops) == 1 and ops[0]["name"] == "Рома"
            assert ops[0]["views_count"] >= 2 and len(ops[0]["thumbnails"]) >= 1
            assert os.path.exists(ops_path)

            # Reload OperatorDatabase from disk -> verify persistence
            db_reloaded = OperatorDatabase(path=ops_path)
            assert db_reloaded.count() == 1
            pair_owner = extract_dual_zone_hist(owner_frame, owner_bbox)
            match_op, match_sim = db_reloaded.match_candidate(pair_owner)
            assert match_op is not None and match_op["name"] == "Рома" and match_sim > 0.85

            # Enable strict Whitelist -> owner accepted, bystander rejected
            tracker.operator_db.set_whitelist_only(True)
            det_owner = tracker.detect(owner_frame, demo_bbox=owner_bbox, now=time.monotonic())
            assert det_owner.detected is True and det_owner.operator_name == "Рома"

            det_other = tracker.detect(bystander_frame, demo_bbox=bystander_bbox, now=time.monotonic() + 2.0)
            assert det_other.detected is False, "Strict whitelist must reject non-matching bystander!"

            # Delete operator
            assert tracker.operator_db.delete_operator(ops[0]["id"]) is True
            assert tracker.operator_db.count() == 0
        finally:
            tracker.stop()
    print("[PASS] 4/16 Operator scan, operators.json persistence, whitelist.")


# Suite 5: UART protocol (<CMD,L,R[,1]>), STAT, fast STOP, stale RX
def test_5_uart_protocol_and_sensor_bypass():
    cfg = CartConfig(allow_simulation="always")
    bridge = UARTBridge(cfg)

    assert bridge.is_sensor_bypass() is False, "Sensor bypass MUST default to False!"
    assert bridge.format_cmd_frame(120, -80, False) == "<CMD,120,-80>"
    assert bridge.format_cmd_frame(120, -80, True) == "<CMD,120,-80,1>"

    bridge._parse_line("<STAT,112,84,160,175,OK>")
    d1, d2, d3, d4 = bridge.get_sensors_tuple()
    assert (d1, d2, d3, d4) == (112, 84, 160, 175)
    t = bridge.get_telemetry()
    assert t["d1_front"] == 112 and t["d2_rear"] == 84 and t["d3_left"] == 160 and t["d4_right"] == 175

    # ESP32 v2.0.0 <INFO> & <CFGACK> parsing
    bridge._parse_line("<INFO,FW=2.0.0,STOP=25,REL=32,MINPWM=40,WD=400>")
    t_info = bridge.get_telemetry()
    assert t_info["fw_version"] == "2.0.0" and t_info["esp_cfg_stop_cm"] == 25 and t_info["esp_cfg_wd_ms"] == 400
    bridge._cfg_ack_event.clear()
    bridge._parse_line("<CFGACK,15,22,38,6.0,10.0,45.0,400>")
    assert bridge._cfg_ack_event.is_set() is True
    assert bridge.get_telemetry()["esp_cfg_stop_cm"] == 15

    # Toggle bypass in simulation -> TX packet gets 4th flag ",1"
    bridge.set_sensor_bypass(True)
    bridge.set_motor_pwm(90, 90)
    bridge._update_simulation(time.monotonic())
    t_byp = bridge.get_telemetry()
    assert t_byp["last_tx"] == "<CMD,90,90,1>" and t_byp["esp_state"] == "SIM_BYPASS"

    # Immediate STOP triggers urgent TX event
    bridge._urgent_tx_event.clear()
    bridge.set_motor_pwm(0, 0)
    assert bridge._urgent_tx_event.is_set() is True

    # Stale RX detection in hardware mode -> failsafe (0, 0, 0, 0)
    bridge._connected = True
    bridge._simulation_mode = False
    bridge._connect_time = 10.0
    bridge._last_rx_time = 10.0
    assert bridge.is_rx_stale(now=11.0) is True
    assert bridge.get_sensors_tuple() == (0, 0, 0, 0)
    # Reconnect race guard: closing an old serial handle must NOT close a newly connected handle
    class _FakeSer:
        def __init__(self):
            self.closed = False
        def write(self, _data):
            pass
        def close(self):
            self.closed = True

    old_ser = _FakeSer()
    new_ser = _FakeSer()
    bridge._ser = new_ser
    bridge._connected = True
    bridge._simulation_mode = False
    bridge._close_serial(expected_ser=old_ser)
    assert bridge._ser is new_ser and bridge._connected is True and not new_ser.closed
    bridge._close_serial(expected_ser=new_ser)
    assert bridge._ser is None and bridge.is_simulation_mode() is True and new_ser.closed

    # Real-RPi fail-safe: allow_simulation="never" stays ESP_DISCONNECTED with zeroed sensors
    bridge_hw = UARTBridge(CartConfig(allow_simulation="never"))
    t_hw = bridge_hw.get_telemetry()
    assert t_hw["simulation"] is False and t_hw["esp_state"] == "ESP_DISCONNECTED"
    assert bridge_hw.get_sensors_tuple() == (0, 0, 0, 0)
    print("[PASS] 5/16 UART protocol (<CMD,L,R[,1]>), STAT, fast STOP, stale RX, ESP_DISCONNECTED.")


# Suite 6: Settings persistence, validation, reset_to_defaults()
def test_6_settings_persistence_and_reset():
    cfg = CartConfig()
    all_settings = cfg.settings_dict()
    assert len(all_settings) == 38, f"Expected 38 persisted settings, got {len(all_settings)}"

    clean, errors = CartConfig.validate_settings({
        "yolo_conf_threshold": "0,55",
        "corner_clear_cm": 72,
        "corner_search_enabled": False,
        "steer_kp_deg": 5.2,
        "obstacle_stop_cm": 9,  # invalid (below safety floor 10 cm)
    })
    assert clean["yolo_conf_threshold"] == 0.55
    assert clean["corner_clear_cm"] == 72
    assert clean["corner_search_enabled"] is False
    assert clean["steer_kp_deg"] == 5.2
    assert "obstacle_stop_cm" not in clean and len(errors) == 1
    clean_min, errs_min = CartConfig.validate_settings({"obstacle_stop_cm": 10})
    assert clean_min["obstacle_stop_cm"] == 10 and len(errs_min) == 0

    with tempfile.TemporaryDirectory() as td:
        spath = os.path.join(td, "settings.json")
        cfg.yolo_conf_threshold = 0.55
        cfg.corner_wall_cm = 28
        cfg.corner_clear_cm = 72
        cfg.corner_search_enabled = False
        cfg.invert_left_motor = True
        assert cfg.save_to_json(spath) is True

        cfg2 = CartConfig()
        assert cfg2.load_from_json(spath) is True
        assert cfg2.yolo_conf_threshold == 0.55
        assert cfg2.corner_wall_cm == 28
        assert cfg2.corner_clear_cm == 72
        assert cfg2.corner_search_enabled is False
        assert cfg2.invert_left_motor is True

        # Reset all settings back to defaults (invert_left/right_motor default False; ESP32 handles inversion)
        assert cfg2.reset_to_defaults(spath, save=True) is True
        assert cfg2.invert_left_motor is False and cfg2.invert_right_motor is False
        assert cfg2.settings_dict() == CartConfig.default_settings_dict()

        # A settings.json of the previous version (real values of the cart) is migrated exactly once
        old_file = os.path.join(td, "live.json")
        live = {
            **CartConfig.default_settings_dict(),
            "obstacle_stop_cm": 15, "obstacle_slow_cm": 40, "ai_full_power_mode": True,
            "pivot_threshold_deg": 8.0, "steer_deadband_deg": 1.0, "corner_search_enabled": True,
            "camera_height_m": 0.14, "camera_pitch_deg": 20.0, "camera_hfov_deg": 36.0,
            "follow_distance_m": 1.0, "motor_trim": 0.05, "turn_min_pwm": 230,
        }
        del live["drive_min_pwm"]
        with open(old_file, "w", encoding="utf-8") as fh:
            json.dump(live, fh)
        cfg3 = CartConfig()
        assert cfg3.load_from_json(old_file) is True
        assert (cfg3.obstacle_stop_cm, cfg3.obstacle_slow_cm) == (35, 75)
        assert cfg3.ai_full_power_mode is False and cfg3.corner_search_enabled is False
        assert cfg3.pivot_threshold_deg == 13.0 and cfg3.drive_min_pwm == 95
        assert (cfg3.camera_height_m, cfg3.camera_pitch_deg, cfg3.camera_hfov_deg) == (0.14, 20.0, 36.0)
        assert (cfg3.follow_distance_m, cfg3.motor_trim, cfg3.turn_min_pwm) == (1.0, 0.05, 230)
        with open(old_file + ".v1.bak", encoding="utf-8") as fh:
            assert json.load(fh) == live
        # Later choices of the user are left alone
        cfg3.obstacle_stop_cm = 25
        cfg3.save_to_json(old_file)
        cfg4 = CartConfig()
        cfg4.load_from_json(old_file)
        assert cfg4.obstacle_stop_cm == 25
        # Version 2 -> 3 only widens the search to the full circle, everything else stays
        v2 = {**cfg4.settings_dict(), "settings_version": 2, "search_max_deg": 90.0, "kp_lin": 1.7}
        with open(old_file, "w", encoding="utf-8") as fh:
            json.dump(v2, fh)
        cfg5 = CartConfig()
        assert cfg5.load_from_json(old_file) is True
        assert (cfg5.search_max_deg, cfg5.kp_lin, cfg5.obstacle_stop_cm) == (360.0, 1.7, 25)
        assert os.path.exists(old_file + ".v2.bak")
    print("[PASS] 6/16 Settings validation, JSON persistence, reset_to_defaults().")


# Suite 7: MANUAL front/rear clamp, bench bypass, calibration
def test_7_manual_360_clamp_bypass_and_motor_calibration():
    import app as cart_app

    sup = cart_app.supervisor
    # SAFETY: Never open physical /dev/ttyUSB0 or spin real wheels during unit tests!
    orig_try_connect = sup.uart._try_connect
    orig_allow_sim = sup.cfg.allow_simulation
    sup.cfg.allow_simulation = "always"
    sup.uart._close_serial()
    sup.uart._try_connect = lambda: False
    sup.start()
    orig = sup.cfg.settings_dict()
    try:
        # Motor trim & polarity inversion
        sup.pid.update_gains(motor_trim=0.20, invert_left_motor=True, invert_right_motor=False)
        cal_l, cal_r = sup._apply_motor_calibration(100, 100)
        assert cal_l == -80 and cal_r == 100
        # Explicit test thresholds so live settings.json cannot break assertions
        sup.pid.update_gains(
            obstacle_stop_cm=35,
            obstacle_slow_cm=75,
            min_effective_pwm=38,
            motor_trim=0.0,
            invert_left_motor=False,
            invert_right_motor=False,
        )

        sup.set_mode("MANUAL")
        sup.set_sensor_bypass(False)

        # Proportional front slowdown in 35..75 cm band (e.g. leg at 45 cm -> slows sharply, not full 200 PWM)
        sup.uart.set_simulated_distances(45, 160, 150, 150)
        sup.set_manual_vector(0.0, 1.0, max_pwm=200)
        time.sleep(0.18)
        t = sup.get_full_telemetry()
        assert 0 < t["motors"]["left_pwm"] <= 60 and 0 < t["motors"]["right_pwm"] <= 60, (
            f"Expected slowdown at 45cm, got {t['motors']}"
        )
        assert "SLOW_FRONT" in t["motors"]["status_reason"]

        # Exact threshold <= 35 cm -> hard front stop
        sup.uart.set_simulated_distances(35, 160, 150, 150)
        sup.set_manual_vector(0.0, 1.0, max_pwm=200)
        time.sleep(0.18)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] == 0 and t["motors"]["right_pwm"] == 0
        assert "BLOCKED_FRONT" in t["motors"]["status_reason"]

        # Anti-bounce hysteresis: noisy leg jitter 35 -> 39 cm (< 43 cm release) MUST stay blocked!
        sup.uart.set_simulated_distances(39, 160, 150, 150)
        sup.set_manual_vector(0.0, 1.0, max_pwm=200)
        time.sleep(0.15)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] == 0 and t["motors"]["right_pwm"] == 0
        assert "BLOCKED_FRONT" in t["motors"]["status_reason"]

        # Reversing away while front is latched MUST still work immediately
        sup.set_manual_vector(0.0, -1.0, max_pwm=180)
        time.sleep(0.15)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] < 0 and t["motors"]["right_pwm"] < 0

        # Clearing well beyond release threshold (>= 43 cm) after 0.35s latch releases forward drive
        sup.uart.set_simulated_distances(120, 160, 150, 150)
        time.sleep(0.40)
        sup.set_manual_vector(0.0, 1.0, max_pwm=180)
        time.sleep(0.15)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] == 180 and t["motors"]["right_pwm"] == 180, (
            f"Expected full 180 PWM (no undervoltage throttling), got {t['motors']}"
        )

        # Rear obstacle <= 35 cm -> blocks reverse
        sup.uart.set_simulated_distances(160, 20, 150, 150)
        sup.set_manual_vector(0.0, -1.0, max_pwm=180)
        time.sleep(0.18)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] >= 0 and t["motors"]["right_pwm"] >= 0
        assert "BLOCKED_REAR" in t["motors"]["status_reason"]

        # Enable bench sensor bypass -> clears latches and allows driving even with D1=20 cm
        sup.set_sensor_bypass(True)
        sup.uart.set_simulated_distances(20, 20, 150, 150)
        sup.set_manual_vector(0.0, 1.0, max_pwm=180)
        time.sleep(0.18)
        t = sup.get_full_telemetry()
        assert t["motors"]["left_pwm"] > 0 and t["motors"]["right_pwm"] > 0
        assert t["sensor_bypass"] is True

        sup.set_sensor_bypass(False)
        sup.uart.set_simulated_distances(None, None, None, None)
        sup.set_mode("STOP")
    finally:
        sup.pid.update_gains(**orig)
        sup.cfg.allow_simulation = orig_allow_sim
        sup.uart._try_connect = orig_try_connect
    print("[PASS] 7/16 MANUAL front/rear clamp, slowdown, hysteresis, bypass, calibration.")


# Suite 8: Flask UI, PWA manifest, REST endpoints
def test_8_flask_web_ui_pwa_and_all_api_endpoints():
    import app as cart_app

    sup = cart_app.supervisor
    orig_try_connect = sup.uart._try_connect
    orig_allow_sim = sup.cfg.allow_simulation
    sup.cfg.allow_simulation = "always"
    sup.uart._close_serial()
    sup.uart._try_connect = lambda: False
    sup.start()
    orig_settings = sup.cfg.settings_dict()
    orig_whitelist = sup.tracker.operator_db.whitelist_only
    client = cart_app.app.test_client()
    try:
        # 1. Main 3-tab UI HTML
        res = client.get("/")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        for marker in ("Пульт", "Датчики", "Система", "Огляд перешкод", "Скановані люди", "Тестовий режим", "Швидкі налаштування руху"):
            assert marker in html, f"Missing UI section: {marker}"

        # 2. PWA Manifest, Service Worker & Network info
        res = client.get("/manifest.json")
        assert res.status_code == 200
        m = res.get_json()
        assert m["display"] == "standalone" and "Візок" in m["name"]

        res_sw = client.get("/sw.js")
        assert res_sw.status_code == 200 and "cart-ui" in res_sw.get_data(as_text=True)

        res_net = client.get("/api/network")
        assert res_net.status_code == 200
        net = res_net.get_json()
        assert net["ok"] is True and "primary_url" in net and "mdns_url" in net and isinstance(net["profiles"], list)

        # 3. Telemetry & 5-stage diagnostics
        res = client.get("/api/telemetry")
        assert res.status_code == 200
        telem = res.get_json()
        assert len(telem["settings"]) == 38
        assert "d1_front" in telem["sensors"] and "d2_rear" in telem["sensors"]
        assert "distance_confidence" in telem["vision"] and "bearing_deg" in telem["vision"]
        assert "turn_calibration" in telem
        drive_diag = telem["diag"]
        assert {"monotonic_s", "frame_seq", "sensor_age_s", "detection_age_s", "track_hits"} <= set(drive_diag)
        assert "accepted_source" in drive_diag["distance"] and "limits" in drive_diag["decision"]
        assert "esp32_applied_pwm" in drive_diag["not_available"]

        res = client.get("/api/logs")
        assert res.status_code == 200
        diag = res.get_json()
        assert len(diag["stages"]) == 5 and "ESP32" in diag["stages"][3]["name"]

        # 4. Settings update & reset
        res = client.post("/api/settings", json={"corner_clear_cm": 70, "steer_kp_deg": 5.0})
        assert res.status_code == 200 and res.get_json()["settings"]["corner_clear_cm"] == 70

        res = client.post("/api/settings/reset")
        assert res.status_code == 200 and res.get_json()["settings"]["corner_clear_cm"] == 65

        # 5. Sensor bypass (with 60s countdown) & UART reconnect
        res = client.post("/api/sensor_bypass", json={"bypass": True})
        byp_json = res.get_json()
        assert res.status_code == 200 and byp_json["sensor_bypass"] is True and byp_json["sensor_bypass_remaining_s"] > 50
        res = client.post("/api/sensor_bypass", json={"bypass": False})
        assert res.status_code == 200 and res.get_json()["sensor_bypass"] is False

        res = client.post("/api/uart/reconnect")
        assert res.status_code == 200 and res.get_json()["ok"] is True

        # 5b. Eco video mode toggle
        assert client.post("/api/video_mode", json={"eco": True}).get_json()["video_eco"] is True
        assert client.post("/api/video_mode", json={"eco": False}).get_json()["video_eco"] is False

        # 6. Operators API (list, whitelist, scan cancel)
        res = client.get("/api/operators")
        assert res.status_code == 200 and "operators" in res.get_json()
        res = client.post("/api/operators/whitelist", json={"whitelist_only": True})
        assert res.status_code == 200 and res.get_json()["whitelist_only"] is True
        res = client.post("/api/operators/whitelist", json={"whitelist_only": False})
        assert res.status_code == 200 and res.get_json()["whitelist_only"] is False

        # 7. Mode switching, manual seq drop, Turn Calibration & Poweroff/NetSwitch STOP guards
        assert client.post("/api/mode", json={"mode": "MANUAL"}).get_json()["mode"] == "MANUAL"
        assert client.post("/api/system/poweroff").status_code == 409
        assert client.post("/api/network/switch", json={"profile": "cartap"}).status_code == 409
        r_seq1 = client.post("/api/manual", json={"x": 0.2, "y": 0.5, "max_pwm": 150, "seq": 10})
        assert r_seq1.status_code == 200 and r_seq1.get_json()["dropped"] is False
        def manual(**body):
            return client.post("/api/manual", json={"max_pwm": 150, **body}).get_json()["dropped"]

        assert manual(x=0.2, y=0.5, seq=5) is True, "A late packet must be dropped"
        assert manual(x=0.0, y=0.0, seq=5) is False, "A stop vector must never be dropped"
        assert manual(x=0.2, y=0.5, seq=9) is True, "A late stop must not reopen the counter"
        assert manual(x=0.2, y=0.5, seq=1, sid="page-2") is False, "Joystick dead after page reload"
        assert manual(x=0.2, y=0.5, seq=1, sid="page-2") is True
        assert client.post("/api/calibrate_turn/start").get_json()["turn_calibration"]["active"] is True
        assert client.post("/api/calibrate_turn/cancel").get_json()["turn_calibration"]["active"] is False
        assert client.post("/api/mode", json={"mode": "STOP"}).get_json()["mode"] == "STOP"
        assert client.post("/api/network/switch", json={"profile": ";rm -rf /"}).status_code == 400
        assert client.post("/api/network/switch", json={"profile": "--confirm"}).status_code == 400
        assert client.get("/api/esp32/flash").get_json()["flashing"] is False

        # 8. Validation, optional CART_ADMIN_PIN & CSRF protection checks
        assert client.post("/api/operators/scan", json={"name": "Test", "duration_s": "bad"}).status_code == 400
        assert client.post("/api/operators/scan", json={"name": "Test", "duration_s": float("nan")}).status_code == 400
        assert client.post("/api/mode", json={"mode": "MANUAL"}, headers={"Origin": "http://evil.example"}).status_code == 403
        orig_pin = os.environ.get("CART_ADMIN_PIN")
        try:
            os.environ["CART_ADMIN_PIN"] = "4321"
            assert client.post("/api/sensor_bypass", json={"bypass": True}).status_code == 403
            assert client.post("/api/sensor_bypass", json={"bypass": False}, headers={"X-Cart-Pin": "4321"}).status_code == 200
            # Everything that starts motion or changes who is followed needs the PIN, STOP never does
            for path, body in (
                ("/api/mode", {"mode": "AUTO"}),
                ("/api/mode", {"mode": "MANUAL"}),
                ("/api/manual", {"x": 0.0, "y": 1.0}),
                ("/api/calibrate_turn/start", {}),
                ("/api/calibrate_distance", {}),
                ("/api/target_lock", {"lock": True}),
                ("/api/operators/scan", {"name": "X"}),
                ("/api/operators/whitelist", {"whitelist_only": False}),
            ):
                assert client.post(path, json=body).status_code == 403, f"{path} {body} works without PIN"
            assert client.delete("/api/operators/none").status_code == 403
            assert client.post("/api/mode", json={"mode": "STOP"}).status_code == 200
            assert client.post("/api/manual", json={"x": 0.0, "y": 0.0}).status_code == 200
        finally:
            if orig_pin is None:
                os.environ.pop("CART_ADMIN_PIN", None)
            else:
                os.environ["CART_ADMIN_PIN"] = orig_pin

        # 9. Clear logs
        assert client.post("/api/logs/clear").get_json()["ok"] is True
    finally:
        sup.tracker.operator_db.set_whitelist_only(orig_whitelist)
        sup.pid.update_gains(**orig_settings)
        sup.cfg.allow_simulation = orig_allow_sim
        sup.cfg.save_to_json()
        sup.stop()
        sup.uart._try_connect = orig_try_connect
    print("[PASS] 8/16 Flask UI, PWA manifest, REST endpoints.")


def test_9_follow_v2_geometry_steering_and_look_search():
    # (a) Geometric distance hierarchy & CLIPPED_NEAR non-blocking
    gcfg = CartConfig(
        camera_height_m=0.19,
        camera_pitch_deg=0.0,
        camera_hfov_deg=53.5,
        person_height_m=1.75,
        frame_width=640,
        frame_height=480,
    )
    f = compute_camera_focal_px(gcfg.frame_width, gcfg.camera_hfov_deg)
    for d in (1.0, 1.25, 1.5, 2.0):
        y2 = int(round(gcfg.frame_height * 0.5 + f * math.tan(math.atan(gcfg.camera_height_m / d))))
        y1 = max(0, int(round(y2 - f * gcfg.person_height_m / d)))
        bw = max(20, int(round(f * 0.45 / d)))
        bbox = (320 - bw // 2, y1, 320 + bw // 2, y2)

        d_est, src, conf = estimate_distance(bbox, d1_front_cm=None, bearing_rad=0.0, cfg=gcfg)
        assert src == "GROUND" and conf >= 0.75, f"Expected GROUND at {d}m, got {src}/{conf}"
        assert abs(d_est - d) / d < 0.10, f"GROUND error >10% at {d}m: got {d_est}"

        d_fus, src_fus, conf_fus = estimate_distance(
            bbox, d1_front_cm=int(round(d * 100)), bearing_rad=0.0, cfg=gcfg
        )
        assert src_fus == "US+GROUND" and conf_fus >= 0.90
        assert abs(d_fus - d) / d < 0.10, f"US+GROUND error >10% at {d}m: got {d_fus}"

        # Wall behind legs (+1.2 m) must be rejected by the 0.6 m guard
        d_wall, src_wall, _ = estimate_distance(
            bbox, d1_front_cm=int(round((d + 1.2) * 100)), bearing_rad=0.0, cfg=gcfg
        )
        assert src_wall == "GROUND" and abs(d_wall - d) / d < 0.10, (
            f"Far US wall leaked into estimate at {d}m: {d_wall} ({src_wall})"
        )

    # CLIPPED_NEAR must NOT block movement
    ctrl_clip = DualPIDCartController(gcfg)
    for i in range(6):
        l_c, r_c, _ = ctrl_clip.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=460,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0,
            now=10.0 + i * 0.033, posture_state="CLIPPED_NEAR",
            distance_m=1.65, distance_source="GROUND"
        )
    assert l_c > 0 and r_c > 0 and "POSTURE_HOLD" not in ctrl_clip.status_reason

    # (b) Curve steering: inner track never reverses while moving forward
    for bearing in (5.0, 12.0, 25.0):
        ctrl_pos = DualPIDCartController(gcfg)
        ctrl_neg = DualPIDCartController(gcfg)
        for i in range(15):
            lp, rp, _ = ctrl_pos.compute_auto_command(
                detected=True, cx=320 + int(bearing * 8), cy=240, box_height=180,
                sensors_cm=(220, 200, 150, 150), vx=0.0, v_box_height=0.0,
                now=20.0 + i * 0.033, distance_m=1.90, bearing_deg=bearing, distance_source="GROUND"
            )
            ln, rn, _ = ctrl_neg.compute_auto_command(
                detected=True, cx=320 - int(bearing * 8), cy=240, box_height=180,
                sensors_cm=(220, 200, 150, 150), vx=0.0, v_box_height=0.0,
                now=20.0 + i * 0.033, distance_m=1.90, bearing_deg=-bearing, distance_source="GROUND"
            )
        assert lp > rp >= 0, f"Curve +bearing {bearing}: L={lp}, R={rp}"
        assert rn > ln >= 0, f"Curve -bearing {-bearing}: L={ln}, R={rn}"

    # (c) Closed-loop steering sim: AI 12 Hz, 80 ms latency, UART 25 Hz, ESP32 slew (accel=6, decel=10 @ 100 Hz)
    sim_cfg = CartConfig(camera_hfov_deg=53.5)
    sim_ctrl = DualPIDCartController(sim_cfg)
    target_bearing_deg = math.degrees(math.atan(0.4 / 1.25))  # ~17.74°
    heading_deg = 0.0
    dt_esp = 0.01
    ai_period = 1.0 / 12.0
    uart_period = 0.04
    latency_q: deque = deque()
    cmd_l, cmd_r = 0.0, 0.0
    uart_l, uart_r = 0.0, 0.0
    esp_l, esp_r = 0.0, 0.0
    last_ai = -1.0
    last_uart = -1.0
    prev_err_sign = 1
    zero_crossings = 0
    k_yaw_deg_s_per_pwm_diff = 0.14  # ~60°/s at full 440 PWM diff

    def _esp_slew(cur: float, tgt: float) -> float:
        is_decel = abs(tgt) < abs(cur) or tgt * cur < 0.0
        step = 10.0 if is_decel else 6.0
        diff = tgt - cur
        if abs(diff) <= step:
            return tgt
        return cur + step if diff > 0 else cur - step

    for tick in range(300):  # 3.0 s
        t = tick * dt_esp
        err_deg = target_bearing_deg - heading_deg
        if t - last_ai >= ai_period - 1e-9:
            last_ai = t
            cx_sim = int(round(320.0 + f * math.tan(math.radians(err_deg))))
            # Pass measured bearing through 80 ms latency queue
            latency_q.append((t + 0.08, cx_sim, err_deg))
        while latency_q and latency_q[0][0] <= t + 1e-9:
            _, cx_delayed, err_delayed = latency_q.popleft()
            l_out, r_out, _ = sim_ctrl.compute_auto_command(
                detected=True, cx=cx_delayed, cy=240, box_height=200,
                sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0,
                now=t, distance_m=1.80, bearing_deg=err_delayed, distance_source="GROUND",
            )
            cmd_l, cmd_r = float(l_out), float(r_out)
        if t - last_uart >= uart_period - 1e-9:
            last_uart = t
            uart_l, uart_r = cmd_l, cmd_r
        esp_l = _esp_slew(esp_l, uart_l)
        esp_r = _esp_slew(esp_r, uart_r)
        omega_deg_s = (esp_l - esp_r) * k_yaw_deg_s_per_pwm_diff
        heading_deg += omega_deg_s * dt_esp
        new_err = target_bearing_deg - heading_deg
        if abs(new_err) > 0.5:
            sign = 1 if new_err > 0 else -1
            if sign != prev_err_sign:
                zero_crossings += 1
                prev_err_sign = sign

    final_err = target_bearing_deg - heading_deg
    assert abs(final_err) <= 3.5, f"Closed-loop steering did not converge: final_err={final_err:.2f}°"
    assert zero_crossings <= 1, f"Closed-loop steering oscillated: zero_crossings={zero_crossings}"

    # (d) Stepped LOOK search (20° step, 0.35s pause, <=90° total) + VisualYawEstimator synthetic shift
    lcfg = CartConfig(
        corner_search_enabled=False,
        target_lost_timeout_s=1.0,
        search_step_deg=20.0,
        search_pause_s=0.35,
        search_max_deg=90.0,
    )
    lctrl = DualPIDCartController(lcfg)
    lctrl.compute_auto_command(
        detected=True, cx=600, cy=240, box_height=220,
        sensors_cm=(200, 200, 150, 150), vx=80.0, v_box_height=0.0,
        now=500.0, distance_m=1.40, bearing_deg=20.0, distance_source="GROUND"
    )
    saw_pause = False
    max_look_deg = 0.0
    stopped_ok = False
    for i in range(180):
        t = 501.05 + i * 0.05
        dy = 2.0 if lctrl._nav_state == "LOOK_TURN" else 0.0
        l_lk, r_lk, m_lk = lctrl.compute_auto_command(
            detected=False, cx=600, cy=240, box_height=0,
            sensors_cm=(200, 200, 150, 150), now=t,
            visual_yaw_deg=dy, visual_yaw_response=0.6
        )
        max_look_deg = max(max_look_deg, m_lk["look_total_deg"])
        if m_lk["nav_state"] == "LOOK_PAUSE":
            saw_pause = True
        if m_lk["nav_state"] == "DONE":
            # Allow soft-stop slew ramp to settle down to 0
            for j in range(1, 8):
                l_lk, r_lk, m_lk = lctrl.compute_auto_command(
                    detected=False, cx=600, cy=240, box_height=0,
                    sensors_cm=(200, 200, 150, 150), now=t + j * 0.05
                )
            stopped_ok = (l_lk == 0 and r_lk == 0 and lctrl.status_reason == "TARGET_LOST")
            break
    assert saw_pause, "Expected at least one LOOK_PAUSE between 20° steps"
    assert max_look_deg <= 92.0, f"LOOK search exceeded 90° budget: {max_look_deg}°"
    assert stopped_ok, "LOOK search did not stop cleanly with TARGET_LOST and L=0, R=0"

    # VisualYawEstimator synthetic horizontal shift (-16 px on 640x480 -> -4 px on 160x120)
    rng = np.random.default_rng(42)
    base_gray = rng.integers(0, 255, size=(480, 640), dtype=np.uint8)
    base_gray = cv2.GaussianBlur(base_gray, (7, 7), 1.5)
    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
    shifted_bgr = np.roll(base_bgr, -16, axis=1)
    est = VisualYawEstimator(160, 120)
    est.update(base_bgr, hfov_deg=53.5)
    measured_deg, resp = est.update(shifted_bgr, hfov_deg=53.5)
    f_160 = compute_camera_focal_px(160, 53.5)
    expected_deg = -math.degrees(math.atan(-4.0 / f_160))
    assert resp > 0.3 and measured_deg > 0.0, f"Bad phaseCorrelate response: deg={measured_deg}, resp={resp}"
    assert abs(measured_deg - expected_deg) / expected_deg <= 0.15, (
        f"VisualYawEstimator error >15%: got {measured_deg:.3f}°, expected {expected_deg:.3f}°"
    )
    print(
        f"[PASS] 9/16 follow-v2 geometry, curve steering, closed-loop ({final_err:+.2f}°, {zero_crossings}x), "
        f"LOOK ({max_look_deg:.0f}°), VisualYaw ({measured_deg:.2f}° vs {expected_deg:.2f}°)."
    )


class FakeEsp32:
    """Serial port with a minimal ESP32 v2 behind it. Records everything the RPi sends."""

    path = os.path.join(_TEST_DIR, "ttyFAKE")
    plugged = False
    received: list = []
    line_state_at_open: tuple = ()
    thresholds = (35, 42, 38, 400)

    def __init__(self, *_args, **_kwargs) -> None:
        self.port = None
        self.baudrate = self.timeout = self.write_timeout = None
        self.dtr = self.rts = True
        self._rx = b""

    @classmethod
    def info(cls) -> bytes:
        return "<INFO,FW=2.0.1,STOP={},REL={},MINPWM={},WD={}>\n".format(*cls.thresholds).encode()

    def open(self) -> None:
        # Real ports (/dev/ttyUSB0 of a running cart) are never opened by the tests
        if self.port != self.path or not type(self).plugged:
            raise OSError("no such device")
        type(self).line_state_at_open = (self.dtr, self.rts)

    def reset_input_buffer(self) -> None:
        self._rx = b""

    def write(self, data: bytes) -> int:
        if not type(self).plugged:
            raise OSError("device disconnected")
        frame = data.decode().strip()
        type(self).received.append((time.monotonic(), frame))
        if frame.startswith("<CFG,"):
            v = [int(x) for x in frame[5:-1].split(",")]
            type(self).thresholds = (v[0], v[1], v[2], v[6])
            self._rx += ("<CFGACK," + ",".join(map(str, v)) + ">\n").encode()
        elif frame.startswith("<GETINFO"):
            self._rx += self.info()
        elif frame.startswith("<CMD"):
            self._rx += b"<STAT,200,200,200,200,OK>\n"
        return len(data)

    @property
    def in_waiting(self) -> int:
        if not type(self).plugged:
            raise OSError("device disconnected")
        return len(self._rx)

    def read(self, n: int) -> bytes:
        data, self._rx = self._rx[:n], self._rx[n:]
        return data

    def close(self) -> None:
        pass


uart_comm.serial.Serial = FakeEsp32


def _wait(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _last_cmd() -> str:
    return next((f for _, f in reversed(FakeEsp32.received) if f.startswith("<CMD")), "")


def test_10_fail_safe_with_fake_esp32():
    import app

    open(FakeEsp32.path, "w").close()
    FakeEsp32.plugged = True
    cfg = app.CONFIG
    saved = (cfg.serial_port, cfg.allow_simulation)
    cfg.serial_port, cfg.allow_simulation = FakeEsp32.path, "never"
    sup = app.RobotCartSupervisor()
    try:
        sup.start()
        uart = sup.uart

        # Connection: no reset of the board, thresholds are sent and confirmed
        assert _wait(lambda: uart.get_telemetry()["cfg_sync_status"] == "SYNCED"), uart.get_telemetry()
        assert FakeEsp32.line_state_at_open == (False, False), "DTR/RTS would reset the ESP32 on connect"
        assert FakeEsp32.thresholds == (cfg.obstacle_stop_cm, cfg.obstacle_stop_cm + 7, cfg.min_effective_pwm, 400)

        # ESP32 reboot: it is back on its own thresholds and gets ours again
        FakeEsp32.thresholds = (20, 27, 38, 400)
        uart._parse_line(FakeEsp32.info().decode().strip())
        assert _wait(lambda: FakeEsp32.thresholds[0] == cfg.obstacle_stop_cm), "No config after ESP32 reboot"
        # An answer with other numbers does not count as confirmed
        uart._cfg_synced = False
        uart._parse_line("<CFGACK,10,17,38,6,39,45,400>")
        assert uart._cfg_synced is False
        assert _wait(lambda: uart.sync_esp32_config())

        def drive():
            sup.set_manual_vector(0.0, 1.0, max_pwm=150)
            return _last_cmd() not in ("", "<CMD,0,0>")

        # The control loop crashes: the cart stops and stays stopped
        sup.set_mode("MANUAL")
        assert _wait(drive), "Fake cart does not drive"
        real_read = sup.camera.read_frame
        sup.camera.read_frame = lambda: 1 / 0
        assert _wait(lambda: sup.mode == "STOP" and _last_cmd() == "<CMD,0,0>", 1.0)
        assert sup.pid.status_reason == "CONTROL_LOOP_ERROR"
        sup.camera.read_frame = real_read
        time.sleep(0.15)
        assert sup._thread.is_alive() and sup.mode == "STOP"

        # The control loop hangs: the last command expires by itself
        sup.set_mode("MANUAL")
        assert _wait(drive)
        sup.camera.read_frame = lambda: (time.sleep(1.2), real_read())[1]
        assert _wait(lambda: _last_cmd() == "<CMD,0,0>", 1.0), "A hung control loop keeps the motors on"
        sup.camera.read_frame = real_read
        time.sleep(1.3)

        # USB unplugged and plugged back: no motion without a new command of the operator
        sup.set_mode("MANUAL")
        assert _wait(drive)
        FakeEsp32.plugged = False
        assert _wait(lambda: sup.mode == "STOP", 1.5), "USB loss must end MANUAL"
        assert uart.get_sensors_tuple() == (0, 0, 0, 0) and uart.is_simulation_mode() is False
        FakeEsp32.received.clear()
        FakeEsp32.plugged = True
        assert _wait(lambda: len(FakeEsp32.received) > 5, 5.0), "No automatic reconnect"
        assert all(f == "<CMD,0,0>" for _, f in FakeEsp32.received if f.startswith("<CMD"))

        # Sensor bypass is a bench feature: never in AUTO, off after STOP
        sup.set_mode("MANUAL")
        assert sup.set_sensor_bypass(True) is True
        sup.set_mode("STOP")
        assert uart.is_sensor_bypass() is False
        assert sup.set_sensor_bypass(True) is True
        sup.set_mode("AUTO")
        assert uart.is_sensor_bypass() is False
        assert sup.set_sensor_bypass(True) is False and uart.is_sensor_bypass() is False
        uart.set_sensor_bypass(True)
        assert _wait(lambda: not uart.is_sensor_bypass(), 0.5), "Bypass survives in AUTO"

        sup.set_mode("MANUAL")
        assert sup.set_sensor_bypass(True) is True and 55.0 < sup.get_bypass_remaining_s() <= 60.0
        sup._bypass_deadline = time.monotonic() + 0.1
        assert _wait(lambda: not uart.is_sensor_bypass(), 1.0), "Bypass does not end by itself"
        sup.set_mode("AUTO")

        # Real ESP32 without a real camera: AUTO must not chase the demo figure
        assert _wait(lambda: sup.pid.status_reason == "CAMERA_FAULT_LOCKOUT", 1.0)
        assert _last_cmd() == "<CMD,0,0>"

        # The port can be released for flashing and taken back
        sup.set_mode("STOP")
        uart.suspend()
        time.sleep(0.1)
        assert uart.reconnect() is False
        assert uart.resume() is True
    finally:
        sup.stop()
        FakeEsp32.plugged = False
        cfg.serial_port, cfg.allow_simulation = saved
    print("[PASS] 10/16 Fail-safe: loop crash/hang, USB replug, ESP32 reboot, bypass in AUTO, flashing.")


def test_11_follow_on_real_cart_geometry():
    from tools.follow_sim import CART_LEVEL, CART_NOW, FollowSim, LOST_PATHS, search_success, simulate

    for camera in (CART_NOW, CART_LEVEL):
        for missed in (0.05, 0.30):
            for seed in (1, 2):
                case = f"pitch {camera['camera_pitch_deg']}, lost echoes {missed:.0%}, seed {seed}"
                r = simulate("stand", camera, missed_echo=missed, seed=seed)
                assert r["starts"] == 0, f"Cart twitches in front of a standing person ({case}): {r}"
                assert r["min_distance"] > 0.95, f"Cart creeps towards a standing person ({case}): {r}"
                r = simulate("walk", camera, missed_echo=missed, seed=seed)
                assert r["min_distance"] > 0.85 and r["max_distance"] < 1.9, f"Bad following ({case}): {r}"
                assert r["starts"] <= 6, f"Jerky following ({case}): {r}"
                r = simulate("side", camera, missed_echo=missed, seed=seed)
                assert r["reversals"] <= 1 and abs(r["end_bearing"]) < 13, f"Oscillates after a side step ({case}): {r}"
        r = simulate("leave", camera, seed=3)
        assert abs(r["end_bearing"]) < 13 and r["end_distance"] < 1.6, f"Person who walked out was not found: {r}"
    # Lost operator: a quick exit, a feint to the other side and a walk around the cart
    for name in LOST_PATHS:
        found, total = search_success(name, CART_NOW, runs=4)
        assert found == total, f"Lost person ({name}) found only {found} of {total} times"
    # The detector loses someone who stands still, slightly off centre: wait, do not spin next to them
    for offset in (-0.10, 0.0, 0.10):
        sim = FollowSim(CART_NOW, seed=4)
        sim.blind = (4.0, 9.0)
        log = sim.run(12.0, lambda t: (1.1, offset))
        sim.close()
        turned = sum(abs(row["yaw_rate"]) * 0.01 for row in log)
        assert turned < 15.0, f"Cart spins ({turned:.0f} deg) although the person stood still at {offset} m"
    # A search that is blocked at the side ends for good, it does not start turning minutes later
    ctrl = DualPIDCartController(CartConfig(corner_search_enabled=False))
    ctrl.compute_auto_command(
        detected=True, cx=610, cy=240, box_height=280, sensors_cm=(200, 200, 150, 150), vx=150.0,
        v_box_height=0.0, now=3000.0, distance_m=1.3, bearing_deg=16.0, distance_source="GROUND",
    )
    for step in range(1, 1200):
        side = 15 if step < 1000 else 150
        l_pwm, r_pwm, _ = ctrl.compute_auto_command(
            detected=False, cx=0, cy=0, box_height=0, sensors_cm=(200, 200, side, 150), now=3000.0 + step / 30.0,
        )
        assert l_pwm == 0 and r_pwm == 0, f"Turned at {step / 30.0:.1f} s of a blocked search"
    assert ctrl.status_reason == "TARGET_LOST"
    # Lighter and heavier turning than assumed
    for breakaway, efficiency in ((140, 0.9), (235, 0.4)):
        r = simulate("side", CART_NOW, seed=5, pivot_breakaway_pwm=breakaway, pivot_efficiency=efficiency)
        assert r["reversals"] <= 1 and abs(r["end_bearing"]) < 13, f"Pivot {breakaway}/{efficiency}: {r}"
    # Wheels that cannot turn the cart: short attempts with long breaks instead of a stalled motor
    ctrl = DualPIDCartController(CartConfig(corner_search_enabled=False))
    powered = 0
    for step in range(600):
        l_pwm, r_pwm, _ = ctrl.compute_auto_command(
            detected=True, cx=540, cy=240, box_height=280, sensors_cm=(130, 200, 150, 150),
            vx=0.0, v_box_height=0.0, now=2000.0 + step / 30.0, distance_m=1.25, bearing_deg=20.0,
            distance_source="GROUND", visual_yaw_deg=0.0, visual_yaw_response=0.5,
        )
        powered += int(l_pwm != 0 or r_pwm != 0)
    assert 0 < powered < 330, f"Stalled pivot is powered {powered / 6:.0f}% of the time"
    print("[PASS] 11/16 Follow loop at 0.14 m / +20 deg / 36 deg: standing, walking, side step, search.")


def test_12_esp32_firmware_on_pc() -> bool:
    root = os.path.dirname(os.path.abspath(__file__))
    host = os.path.join(root, "esp32_firmware", "host_test")
    custom = os.environ.get("CART_CXX")
    if custom:
        compiler = custom.split("|")
    else:
        found = shutil.which("g++") or shutil.which("clang++")
        if not found:
            print("[SKIP] 12/16 ESP32 firmware on the PC: no g++/clang++ (sudo apt install g++).")
            return False
        compiler = [found]
    exe = os.path.join(_TEST_DIR, "fw_test.exe")
    subprocess.run(
        [*compiler, "-std=c++17", "-O1", "-w", "-I", host, os.path.join(host, "test_firmware.cpp"), "-o", exe],
        check=True,
        timeout=300,
    )
    result = subprocess.run([exe], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, "Firmware test failed:\n" + result.stdout[-3000:]
    print("[PASS] 12/16 ESP32 firmware on the PC: interlocks, watchdog, bypass, CFG, lost echoes.")
    return True


SUITES = [
    test_1_dual_pid_fused_us_and_360_safety,
    test_2_corridor_pass_corner_and_search_pivot,
    test_3_alpha_beta_ncnn_and_thermal_sleep,
    test_4_operator_360_reid_scanner_and_whitelist,
    test_5_uart_protocol_and_sensor_bypass,
    test_6_settings_persistence_and_reset,
    test_7_manual_360_clamp_bypass_and_motor_calibration,
    test_8_flask_web_ui_pwa_and_all_api_endpoints,
    test_9_follow_v2_geometry_steering_and_look_search,
    test_10_fail_safe_with_fake_esp32,
    test_11_follow_on_real_cart_geometry,
    test_12_esp32_firmware_on_pc,
    *(test_follow.SUITES[n] for n in sorted(test_follow.SUITES)),
]


if __name__ == "__main__":
    # A robot-cart.service may be running: no NCNN model next to it, no real serial port
    CONFIG.preferred_detector = "demo"
    # `test_system.py 5 10` runs only these suites
    chosen = [int(a) for a in sys.argv[1:]] or list(range(1, len(SUITES) + 1))
    skipped = sum(SUITES[n - 1]() is False for n in chosen)
    count = f"{len(chosen) - skipped} TEST SUITES" + (f" ({skipped} skipped)" if skipped else "")
    print(f"\n{'ALL ' if len(chosen) == len(SUITES) and not skipped else ''}{count} PASSED SUCCESSFULLY!")
