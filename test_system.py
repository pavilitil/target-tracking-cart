#!/usr/bin/env python3
"""
8-Suite Automated Verification for Target Tracking Assistant Cart (RPi4 Master):
  1. Dual PID, FUSED_US Sensor Fusion, 360° Front/Rear Safety, Occlusion, Crouch & TTC
  2. Corridor Navigation: PASS_CORNER & SEARCH_PIVOT 180°
  3. Alpha-Beta 1D Filter, NCNN Priority, OpenMP Passive Wait & SLEEP_IDLE/ECO_IDLE
  4. 360° Dual-Zone HSV Re-ID Scanner, operators.json Persistence & Whitelist
  5. UART Protocol (<CMD,L,R> & <CMD,L,R,1> Bypass, <STAT,...>, RX Stale & Fast STOP)
  6. 31-Parameter JSON Persistence, Validation & reset_to_defaults()
  7. Strict MANUAL 360° Front/Rear Clamp, Bench Sensor Bypass & Motor Trim/Inversion
  8. Flask Web UI, PWA Manifest & All REST API Endpoints
"""

import json
import os
import tempfile
import time
import numpy as np

from config import CartConfig
from pid_controller import DualPIDCartController
from uart_comm import UARTBridge
from vision_tracker import AlphaBetaFilter1D, OperatorDatabase, PersonTracker, extract_dual_zone_hist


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


# ---------------------------------------------------------------------------
# SUITE 1: Dual PID, FUSED_US, 360° Front/Rear Safety, Occlusion, Crouch, TTC
# ---------------------------------------------------------------------------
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

    # 1c. 360° Front obstacle (D1 < 35 cm) -> hard forward stop
    l, r, _ = ctrl.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=170,
        sensors_cm=(24, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + 0.1
    )
    assert l <= 0 and r <= 0 and "OBSTACLE_FRONT_STOP" in ctrl.status_reason

    # 1d. 360° Rear obstacle (D2 < 35 cm) with reverse enabled -> blocks reverse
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

    # 1g. Short occlusion hold (< 0.4s)
    ctrl_occ = DualPIDCartController(CartConfig(corner_search_enabled=False))
    for i in range(6):
        ctrl_occ.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=175,
            sensors_cm=(220, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + i * 0.033
        )
    l_hold, r_hold, _ = ctrl_occ.compute_auto_command(
        detected=False, cx=320, cy=240, box_height=0,
        sensors_cm=(220, 200, 150, 150), now=t0 + 0.30
    )
    assert l_hold > 0 and r_hold > 0 and "OCCLUSION_HOLD" in ctrl_occ.status_reason
    # 1h. FUSED_US guard: far wall behind close person (between legs) must NOT pull distance outward!
    ctrl_close = DualPIDCartController(CartConfig())
    l_cl, r_cl, m_cl = ctrl_close.compute_auto_command(
        detected=True, cx=320, cy=240, box_height=410,
        sensors_cm=(175, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0
    )
    assert m_cl["distance_source"] == "CAMERA", f"Far US reading must not override close camera target: {m_cl}"
    assert l_cl <= 0 and r_cl <= 0, f"Cart must not accelerate forward into close person: L={l_cl}, R={r_cl}"
    # 1i. 4WD 100% AI turning torque & full-power forward drive
    ctrl_turn = DualPIDCartController(CartConfig())
    for step in range(12):
        l_t, r_t, _ = ctrl_turn.compute_auto_command(
            detected=True, cx=480, cy=240, box_height=280,
            sensors_cm=(130, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033
        )
    assert l_t == 255 and r_t == -255, f"Expected full 100% 4WD tank turn right: L={l_t}, R={r_t}"

    ctrl_fwd = DualPIDCartController(CartConfig())
    for step in range(15):
        l_f, r_f, _ = ctrl_fwd.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=160,
            sensors_cm=(210, 200, 150, 150), vx=0.0, v_box_height=0.0, now=t0 + step * 0.033
        )
    assert l_f == 255 and r_f == 255, f"Expected full 100% AI forward drive: L={l_f}, R={r_f}"
    print("[PASS] 1/8 Dual PID, FUSED_US, 360° Front+Rear safety, TTC, Crouch & Occlusion verified.")


# ---------------------------------------------------------------------------
# SUITE 2: Corridor Navigation — PASS_CORNER & SEARCH_PIVOT 180°
# ---------------------------------------------------------------------------
def test_2_corridor_pass_corner_and_search_pivot():
    cfg = CartConfig(
        corner_search_enabled=True,
        corner_wall_cm=32,
        corner_clear_cm=65,
        corner_pass_max_s=1.8,
        corner_pass_pwm=85,
        search_pivot_max_s=3.8,
        search_pivot_pwm=95,
    )
    ctrl = DualPIDCartController(cfg)
    t = 200.0

    # Operator exits to the RIGHT while a right-side wall is at 25 cm (< 32 cm)
    ctrl.compute_auto_command(
        detected=True, cx=560, cy=240, box_height=220,
        sensors_cm=(200, 200, 160, 25), vx=120.0, v_box_height=0.0, now=t
    )
    # After target_lost_timeout_s (0.40s) with wall still at 28 cm -> must enter PASS_CORNER_RIGHT
    for step in range(6):
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=560, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 28), now=t + 0.45 + step * 0.05
        )
    assert "PASS_CORNER_RIGHT" in ctrl.status_reason, f"Expected PASS_CORNER_RIGHT, got {ctrl.status_reason}"
    assert l > 0 and r > 0 and m["nav_state"] == "PASS_CORNER"

    # Once right passage opens (>= 65 cm, e.g., 95 cm) -> transitions into SEARCH_PIVOT_RIGHT (tank turn right)
    for step in range(10):
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=560, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 95), now=t + 0.85 + step * 0.05
        )
    assert "SEARCH_PIVOT_RIGHT" in ctrl.status_reason, f"Expected SEARCH_PIVOT_RIGHT, got {ctrl.status_reason}"
    assert l > 0 and r < 0 and m["nav_state"] == "SEARCH_PIVOT", f"Expected right tank pivot: L={l}, R={r}"

    # After search_pivot_max_s (3.8s) without finding person -> stops safely
    for step in range(12):
        l, r, m = ctrl.compute_auto_command(
            detected=False, cx=560, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 95), now=t + 5.2 + step * 0.05
        )
    assert l == 0 and r == 0 and ctrl.status_reason == "TARGET_LOST_SOFT_STOP"
    # Stale exit_dir clears after target stays stably centered >= 1.0 s (no surprise pivot in open room)
    ctrl2 = DualPIDCartController(cfg)
    ctrl2.compute_auto_command(
        detected=True, cx=120, cy=240, box_height=240,
        sensors_cm=(200, 200, 160, 160), vx=-90.0, v_box_height=0.0, now=300.0
    )
    for step in range(4):
        ctrl2.compute_auto_command(
            detected=True, cx=320, cy=240, box_height=240,
            sensors_cm=(200, 200, 160, 160), vx=0.0, v_box_height=0.0, now=300.5 + step * 0.4
        )
    for step in range(4):
        l_c, r_c, m_c = ctrl2.compute_auto_command(
            detected=False, cx=320, cy=240, box_height=0,
            sensors_cm=(200, 200, 160, 160), now=303.0 + step * 0.05
        )
        assert m_c["nav_state"] == "NONE" and m_c["angular_pwm"] == 0.0
    assert l_c == 0 and r_c == 0 and ctrl2.status_reason == "TARGET_LOST_SOFT_STOP", (
        f"Stale exit_dir should have cleared after staying centered: L={l_c}, R={r_c}, m={m_c}"
    )

    # Tight side wall (< 20 cm) blocks tank pivot to prevent corner scraping
    ctrl3 = DualPIDCartController(cfg)
    ctrl3.compute_auto_command(
        detected=True, cx=560, cy=240, box_height=220,
        sensors_cm=(200, 200, 160, 100), vx=120.0, v_box_height=0.0, now=400.0
    )
    l_blk, r_blk, _ = ctrl3.compute_auto_command(
        detected=False, cx=560, cy=240, box_height=0,
        sensors_cm=(200, 200, 15, 100), now=400.6
    )
    assert l_blk == 0 and r_blk == 0 and "BLOCKED_SIDE" in ctrl3.status_reason
    print("[PASS] 2/8 Corridor navigation (PASS_CORNER -> SEARCH_PIVOT 180° -> safe stop) verified.")


# ---------------------------------------------------------------------------
# SUITE 3: Alpha-Beta 1D Filter, NCNN Priority, OpenMP & SLEEP_IDLE/ECO_IDLE
# ---------------------------------------------------------------------------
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
    print("[PASS] 3/8 OpenMP anti-overheat, Alpha-Beta filter, NCNN priority & SLEEP_IDLE/ECO_IDLE verified.")


# ---------------------------------------------------------------------------
# SUITE 4: 360° Dual-Zone HSV Re-ID Scanner, operators.json & Whitelist
# ---------------------------------------------------------------------------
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

            # Start 360° scan (short duration for deterministic test)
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

            # Reload OperatorDatabase from disk -> verify atomic persistence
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

            # Delete operator cleanly
            assert tracker.operator_db.delete_operator(ops[0]["id"]) is True
            assert tracker.operator_db.count() == 0
        finally:
            tracker.stop()
    print("[PASS] 4/8 360° Dual-Zone HSV Re-ID scanner, operators.json persistence & Whitelist verified.")


# ---------------------------------------------------------------------------
# SUITE 5: UART Protocol (<CMD,L,R[,1]>), 360° STAT, Fast STOP & RX Stale
# ---------------------------------------------------------------------------
def test_5_uart_protocol_and_sensor_bypass():
    cfg = CartConfig()
    bridge = UARTBridge(cfg)

    assert bridge.is_sensor_bypass() is False, "Sensor bypass MUST default to False!"
    assert bridge.format_cmd_frame(120, -80, False) == "<CMD,120,-80>"
    assert bridge.format_cmd_frame(120, -80, True) == "<CMD,120,-80,1>"

    bridge._parse_line("<STAT,112,84,160,175,OK>")
    d1, d2, d3, d4 = bridge.get_sensors_tuple()
    assert (d1, d2, d3, d4) == (112, 84, 160, 175)
    t = bridge.get_telemetry()
    assert t["d1_front"] == 112 and t["d2_rear"] == 84 and t["d3_left"] == 160 and t["d4_right"] == 175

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
    print("[PASS] 5/8 UART protocol (<CMD,L,R[,1]>), 360° STAT, Fast STOP & RX stale fail-safe verified.")


# ---------------------------------------------------------------------------
# SUITE 6: 31-Parameter JSON Persistence, Validation & reset_to_defaults()
# ---------------------------------------------------------------------------
def test_6_31_settings_persistence_and_reset():
    cfg = CartConfig()
    all_settings = cfg.settings_dict()
    assert len(all_settings) == 31, f"Expected exactly 31 persisted settings, got {len(all_settings)}"

    clean, errors = CartConfig.validate_settings({
        "yolo_conf_threshold": "0,55",
        "corner_clear_cm": 72,
        "corner_search_enabled": False,
        "steer_kp": 0.65,
        "obstacle_stop_cm": 999,  # invalid (out of 15..80)
    })
    assert clean["yolo_conf_threshold"] == 0.55
    assert clean["corner_clear_cm"] == 72
    assert clean["corner_search_enabled"] is False
    assert clean["steer_kp"] == 0.65
    assert "obstacle_stop_cm" not in clean and len(errors) == 1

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

        # Reset all 31 settings back to defaults (invert_left/right_motor default False; ESP32 handles inversion)
        assert cfg2.reset_to_defaults(spath, save=True) is True
        assert cfg2.invert_left_motor is False and cfg2.invert_right_motor is False
        assert cfg2.settings_dict() == CartConfig.default_settings_dict()
    print("[PASS] 6/8 All 31 settings validation, atomic JSON persistence & reset_to_defaults() verified.")


# ---------------------------------------------------------------------------
# SUITE 7: Strict MANUAL 360° Front/Rear Clamp, Bench Bypass & Calibration
# ---------------------------------------------------------------------------
def test_7_manual_360_clamp_bypass_and_motor_calibration():
    import app as cart_app

    sup = cart_app.supervisor
    # SAFETY: Never open physical /dev/ttyUSB0 or spin real wheels during unit tests!
    orig_try_connect = sup.uart._try_connect
    sup.uart._close_serial()
    sup.uart._try_connect = lambda: False
    sup.start()
    try:
        # Motor trim & polarity inversion
        orig = sup.cfg.settings_dict()
        sup.pid.update_gains(motor_trim=0.20, invert_left_motor=True, invert_right_motor=False)
        cal_l, cal_r = sup._apply_motor_calibration(100, 100)
        assert cal_l == -80 and cal_r == 100
        sup.pid.update_gains(**orig)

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
        sup.uart._try_connect = orig_try_connect
    print("[PASS] 7/8 Strict MANUAL 360° Front/Rear clamp, slowdown, hysteresis, bypass & calibration verified.")


# ---------------------------------------------------------------------------
# SUITE 8: Flask Web UI, PWA Manifest & All REST API Endpoints
# ---------------------------------------------------------------------------
def test_8_flask_web_ui_pwa_and_all_api_endpoints():
    import app as cart_app

    sup = cart_app.supervisor
    orig_try_connect = sup.uart._try_connect
    sup.uart._close_serial()
    sup.uart._try_connect = lambda: False
    sup.start()
    orig_settings = sup.cfg.settings_dict()
    client = cart_app.app.test_client()
    try:
        # 1. Main 3-tab UI HTML
        res = client.get("/")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        for marker in ("Пульт", "Датчики", "Система", "Огляд перешкод", "Скановані люди", "Тестовий режим", "Швидкі налаштування руху"):
            assert marker in html, f"Missing UI section: {marker}"

        # 2. PWA Manifest
        res = client.get("/manifest.json")
        assert res.status_code == 200
        m = res.get_json()
        assert m["display"] == "standalone" and "Візок" in m["name"]

        # 3. Telemetry & 5-stage 360° Diagnostics
        res = client.get("/api/telemetry")
        assert res.status_code == 200
        telem = res.get_json()
        assert len(telem["settings"]) == 31
        assert "d1_front" in telem["sensors"] and "d2_rear" in telem["sensors"]

        res = client.get("/api/logs")
        assert res.status_code == 200
        diag = res.get_json()
        assert len(diag["stages"]) == 5 and "360°" in diag["stages"][3]["name"]

        # 4. Settings update (all 31) & reset
        res = client.post("/api/settings", json={"corner_clear_cm": 70, "steer_kp": 0.52})
        assert res.status_code == 200 and res.get_json()["settings"]["corner_clear_cm"] == 70

        res = client.post("/api/settings/reset")
        assert res.status_code == 200 and res.get_json()["settings"]["corner_clear_cm"] == 65

        # 5. Sensor bypass & UART reconnect
        res = client.post("/api/sensor_bypass", json={"bypass": True})
        assert res.status_code == 200 and res.get_json()["sensor_bypass"] is True
        res = client.post("/api/sensor_bypass", json={"bypass": False})
        assert res.status_code == 200 and res.get_json()["sensor_bypass"] is False

        res = client.post("/api/uart/reconnect")
        assert res.status_code == 200 and res.get_json()["ok"] is True

        # 6. Operators API (list, whitelist, scan cancel)
        res = client.get("/api/operators")
        assert res.status_code == 200 and "operators" in res.get_json()
        res = client.post("/api/operators/whitelist", json={"whitelist_only": True})
        assert res.status_code == 200 and res.get_json()["whitelist_only"] is True
        res = client.post("/api/operators/whitelist", json={"whitelist_only": False})
        assert res.status_code == 200 and res.get_json()["whitelist_only"] is False

        # 7. Mode switching & Calibration
        assert client.post("/api/mode", json={"mode": "MANUAL"}).get_json()["mode"] == "MANUAL"
        assert client.post("/api/manual", json={"x": 0.2, "y": 0.5, "max_pwm": 150}).status_code == 200
        assert client.post("/api/mode", json={"mode": "STOP"}).get_json()["mode"] == "STOP"

        # 8. Validation & CSRF protection checks
        assert client.post("/api/operators/scan", json={"name": "Test", "duration_s": "bad"}).status_code == 400
        assert client.post("/api/operators/scan", json={"name": "Test", "duration_s": float("nan")}).status_code == 400
        assert client.post("/api/mode", json={"mode": "MANUAL"}, headers={"Origin": "http://evil.example"}).status_code == 403

        # 9. Clean logs clear
        assert client.post("/api/logs/clear").get_json()["ok"] is True
    finally:
        sup.pid.update_gains(**orig_settings)
        sup.cfg.save_to_json()
        sup.stop()
        sup.uart._try_connect = orig_try_connect
    print("[PASS] 8/8 Flask 3-tab Web UI, PWA manifest & all REST API endpoints verified.")


if __name__ == "__main__":
    test_1_dual_pid_fused_us_and_360_safety()
    test_2_corridor_pass_corner_and_search_pivot()
    test_3_alpha_beta_ncnn_and_thermal_sleep()
    test_4_operator_360_reid_scanner_and_whitelist()
    test_5_uart_protocol_and_sensor_bypass()
    test_6_31_settings_persistence_and_reset()
    test_7_manual_360_clamp_bypass_and_motor_calibration()
    test_8_flask_web_ui_pwa_and_all_api_endpoints()
    print("\nALL 8 TEST SUITES PASSED SUCCESSFULLY!")
