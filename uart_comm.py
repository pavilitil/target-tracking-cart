"""
UART link between the Raspberry Pi 4 and the ESP32.
Protocol:
  - TX to ESP32:   <CMD,L_PWM,R_PWM>\n or <CMD,L_PWM,R_PWM,1>\n (bench sensor bypass)
  - RX from ESP32: <STAT,D1,D2,D3,D4,STATE>\n
    where D1=Front, D2=Rear, D3=Left, D4=Right (all HC-SR04, cm)
A STOP is sent immediately (not on the next TX tick). If the ESP32 is not connected, the
bridge reconnects periodically and runs a simulation mode meanwhile.
"""

import logging
import math
import os
import re
import threading
import time
from typing import Dict, Optional, Tuple
import serial
from config import CartConfig, CONFIG

logger = logging.getLogger("UARTBridge")


def is_raspberry_pi() -> bool:
    """Returns True when running on physical Raspberry Pi hardware."""
    try:
        with open("/proc/device-tree/model", "rb") as fh:
            model = fh.read().decode("utf-8", errors="ignore")
        return "raspberry pi" in model.lower()
    except Exception:
        return False


class UARTBridge:
    STAT_PATTERN = re.compile(
        r"<STAT,(\d+),(\d+),(\d+),(\d+),([A-Z0-9_]+)>"
    )
    INFO_PATTERN = re.compile(
        r"<INFO,FW=([^,>]+),STOP=(\d+),REL=(\d+),MINPWM=(\d+),WD=(\d+)>"
    )
    CFGACK_PATTERN = re.compile(
        r"<CFGACK,(\d+),(\d+),(\d+),([0-9.]+),([0-9.]+),([0-9.]+),(\d+)>"
    )

    def __init__(self, config: CartConfig = CONFIG) -> None:
        self.cfg = config
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._serial_write_lock = threading.Lock()
        self._ser: Optional[serial.Serial] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._urgent_tx_event = threading.Event()

        # Command state (sensor bypass always starts off)
        self._cmd_left_pwm: int = 0
        self._cmd_right_pwm: int = 0
        self._sensor_bypass: bool = False
        self._last_tx_frame: str = "<CMD,0,0>"

        # Telemetry from ESP32 (or simulator): D1 Front, D2 Rear, D3 Left, D4 Right
        sim_ok = self._simulation_allowed()
        self._d1_front: int = 145 if sim_ok else 0
        self._d2_rear: int = 150 if sim_ok else 0
        self._d3_left: int = 180 if sim_ok else 0
        self._d4_right: int = 185 if sim_ok else 0
        self._esp_state: str = "SIM_OK" if sim_ok else "ESP_DISCONNECTED"
        self._connected: bool = False
        self._simulation_mode: bool = sim_ok
        self._sim_obstacle_override: Optional[Tuple[int, int, int, int]] = None
        self._last_rx_time: float = 0.0
        self._connect_time: float = 0.0
        self._tx_count: int = 0
        self._rx_count: int = 0

        # ESP32 v2.0.0 runtime config & INFO sync state
        self._fw_version: Optional[str] = None
        self._esp_cfg_stop_cm: Optional[int] = None
        self._esp_cfg_rel_cm: Optional[int] = None
        self._esp_cfg_min_pwm: Optional[int] = None
        self._esp_cfg_wd_ms: Optional[int] = None
        self._cfg_synced: bool = False
        self._cfg_sync_status: str = "SIM" if sim_ok else "DISCONNECTED"
        self._cfg_ack_event = threading.Event()
        self._needs_cfg_sync: bool = False

    def _simulation_allowed(self) -> bool:
        mode = str(getattr(self.cfg, "allow_simulation", "auto")).strip().lower()
        if mode == "always":
            return True
        if mode == "never":
            return False
        return not is_raspberry_pi()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._try_connect()
        self._thread = threading.Thread(
            target=self._io_loop, name="UARTBridgeThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self.set_motor_pwm(0, 0)
        self._urgent_tx_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._close_serial()

    @staticmethod
    def format_cmd_frame(left_pwm: int, right_pwm: int, sensor_bypass: bool = False) -> str:
        if sensor_bypass:
            return f"<CMD,{int(left_pwm)},{int(right_pwm)},1>"
        return f"<CMD,{int(left_pwm)},{int(right_pwm)}>"

    def set_sensor_bypass(self, enabled: bool) -> bool:
        with self._lock:
            self._sensor_bypass = bool(enabled)
            self._urgent_tx_event.set()
        logger.warning("UART bench sensor bypass set to: %s", self._sensor_bypass)
        return self._sensor_bypass

    def is_sensor_bypass(self) -> bool:
        with self._lock:
            return self._sensor_bypass

    def set_motor_pwm(self, left_pwm: int, right_pwm: int) -> None:
        l_clamped = max(-self.cfg.max_pwm, min(self.cfg.max_pwm, int(left_pwm)))
        r_clamped = max(-self.cfg.max_pwm, min(self.cfg.max_pwm, int(right_pwm)))
        urgent_stop = False
        with self._lock:
            was_moving = (self._cmd_left_pwm != 0) or (self._cmd_right_pwm != 0)
            self._cmd_left_pwm = l_clamped
            self._cmd_right_pwm = r_clamped
            if was_moving and l_clamped == 0 and r_clamped == 0:
                urgent_stop = True
        if urgent_stop:
            self._urgent_tx_event.set()

    def send_immediate_stop(self) -> None:
        """Sends <CMD,0,0> to the ESP32 immediately (< 10 ms)."""
        with self._lock:
            self._cmd_left_pwm = 0
            self._cmd_right_pwm = 0
            ser = self._ser
            bypass = self._sensor_bypass
        frame = self.format_cmd_frame(0, 0, bypass)
        if ser is not None:
            try:
                with self._serial_write_lock:
                    ser.write((frame + "\n").encode("ascii"))
                with self._lock:
                    self._last_tx_frame = frame
                    self._tx_count += 1
            except Exception:
                pass
        self._urgent_tx_event.set()

    def is_simulation_mode(self) -> bool:
        with self._lock:
            return self._simulation_mode

    def reconnect(self) -> bool:
        """Closes the port and tries to connect to the ESP32 right away."""
        with self._conn_lock:
            self._close_serial()
            ok = self._try_connect()
        logger.info("Manual ESP32 UART reconnect result: connected=%s", ok)
        return ok

    def set_simulated_distances(
        self, d1: Optional[int], d2: Optional[int], d3: Optional[int], d4: Optional[int]
    ) -> None:
        """Overrides simulated distances (cm) for testing obstacle avoidance; any None clears the override."""
        with self._lock:
            if d1 is None or d2 is None or d3 is None or d4 is None:
                self._sim_obstacle_override = None
            else:
                self._sim_obstacle_override = (
                    max(5, min(400, int(d1))),
                    max(5, min(400, int(d2))),
                    max(5, min(400, int(d3))),
                    max(5, min(400, int(d4))),
                )

    def is_rx_stale(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.monotonic()
        with self._lock:
            if not self._connected or self._simulation_mode:
                return False
            ref_time = max(self._connect_time, self._last_rx_time)
            if ref_time <= 0.0:
                return False
            return (now - ref_time) > self.cfg.uart_rx_timeout_s

    def get_telemetry(self) -> Dict[str, object]:
        rx_stale = self.is_rx_stale()
        with self._lock:
            disconnected_hw = (not self._connected) and (not self._simulation_mode)
            if disconnected_hw:
                esp_state = "ESP_DISCONNECTED"
            elif rx_stale:
                esp_state = "ESP_RX_TIMEOUT"
            else:
                esp_state = self._esp_state
            zero_sensors = rx_stale or disconnected_hw
            d1 = 0 if zero_sensors else self._d1_front
            d2 = 0 if zero_sensors else self._d2_rear
            d3 = 0 if zero_sensors else self._d3_left
            d4 = 0 if zero_sensors else self._d4_right
            return {
                "connected": self._connected,
                "simulation": self._simulation_mode,
                "rx_stale": rx_stale,
                "sensor_bypass": self._sensor_bypass,
                "port": self.cfg.serial_port,
                "baudrate": self.cfg.serial_baudrate,
                # Current keys
                "d1_front": d1,
                "d2_rear": d2,
                "d3_left": d3,
                "d4_right": d4,
                # Legacy aliases kept for compatibility
                "d1_front_left": d1,
                "d2_front_right": d2,
                "esp_state": esp_state,
                "left_pwm": self._cmd_left_pwm,
                "right_pwm": self._cmd_right_pwm,
                "last_tx": self._last_tx_frame,
                "tx_count": self._tx_count,
                "rx_count": self._rx_count,
                "fw_version": self._fw_version,
                "esp_cfg_stop_cm": self._esp_cfg_stop_cm,
                "esp_cfg_rel_cm": self._esp_cfg_rel_cm,
                "esp_cfg_min_pwm": self._esp_cfg_min_pwm,
                "esp_cfg_wd_ms": self._esp_cfg_wd_ms,
                "cfg_synced": self._cfg_synced,
                "cfg_sync_status": (
                    "SIM"
                    if self._simulation_mode
                    else ("DISCONNECTED" if disconnected_hw else self._cfg_sync_status)
                ),
            }

    def request_info(self) -> bool:
        """Sends <GETINFO> to ESP32 to query firmware version and active thresholds."""
        with self._lock:
            ser = self._ser
        if ser is None:
            return False
        try:
            with self._serial_write_lock:
                ser.write(b"<GETINFO>\n")
            return True
        except Exception:
            return False

    def sync_esp32_config(
        self,
        cfg: Optional[CartConfig] = None,
        retries: int = 3,
        timeout_s: float = 0.30,
    ) -> bool:
        """
        Sends <CFG,stop,rel,min_pwm,accel,decel,estop,wd_ms> to ESP32 v2.x and waits for
        <CFGACK,...> up to `retries` times. Safe no-op in simulation mode.
        """
        target_cfg = cfg if cfg is not None else self.cfg
        with self._lock:
            if self._simulation_mode or not self._connected or self._ser is None:
                self._cfg_sync_status = "SIM" if self._simulation_mode else "PENDING"
                self._cfg_synced = False
                return False
            self._cfg_sync_status = "PENDING"
            ser = self._ser

        stop_cm = max(10, min(80, int(target_cfg.obstacle_stop_cm)))
        rel_cm = max(stop_cm + 3, min(120, stop_cm + 7))
        min_pwm = max(0, min(120, int(target_cfg.min_effective_pwm)))
        accel = max(1, min(60, int(round(float(target_cfg.soft_ramp_accel_step) * 0.3))))
        decel = max(1, min(60, int(round(float(target_cfg.soft_ramp_decel_step) * 0.35))))
        estop = 45
        wd_ms = 400
        frame = f"<CFG,{stop_cm},{rel_cm},{min_pwm},{accel},{decel},{estop},{wd_ms}>\n"

        for _ in range(max(1, int(retries))):
            self._cfg_ack_event.clear()
            try:
                with self._serial_write_lock:
                    ser.write(frame.encode("ascii"))
                with self._lock:
                    self._last_tx_frame = frame.strip()
                    self._tx_count += 1
            except Exception:
                break
            if self._cfg_ack_event.wait(timeout=timeout_s):
                with self._lock:
                    self._cfg_synced = True
                    self._cfg_sync_status = "SYNCED"
                logger.info("ESP32 config synced: %s", frame.strip())
                return True

        with self._lock:
            self._cfg_synced = False
            self._cfg_sync_status = "UNSUPPORTED" if self._fw_version is None else "FAILED"
        logger.warning("ESP32 config sync not acknowledged (%s)", self._cfg_sync_status)
        return False

    def get_sensors_tuple(self) -> Tuple[int, int, int, int]:
        """Returns (d1_front, d2_rear, d3_left, d4_right) in centimeters."""
        if self.is_rx_stale():
            with self._lock:
                self._esp_state = "ESP_RX_TIMEOUT"
            return (0, 0, 0, 0)
        with self._lock:
            if not self._connected and not self._simulation_mode:
                return (0, 0, 0, 0)
            return (self._d1_front, self._d2_rear, self._d3_left, self._d4_right)

    def _try_connect(self) -> bool:
        candidate_ports = [self.cfg.serial_port, "/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0"]
        seen = set()
        for port in candidate_ports:
            if port in seen:
                continue
            seen.add(port)
            if not os.path.exists(port):
                continue
            try:
                ser = serial.Serial()
                ser.port = port
                ser.baudrate = self.cfg.serial_baudrate
                ser.timeout = self.cfg.serial_timeout_s
                ser.write_timeout = self.cfg.serial_timeout_s
                ser.dtr = False
                ser.rts = False
                ser.open()
                ser.reset_input_buffer()
                with self._lock:
                    self._ser = ser
                    self.cfg.serial_port = port
                    self._connected = True
                    self._simulation_mode = False
                    self._connect_time = time.monotonic()
                    self._esp_state = "OK"
                    self._fw_version = None
                    self._cfg_synced = False
                    self._cfg_sync_status = "PENDING"
                    self._needs_cfg_sync = True
                logger.info(
                    "Connected to ESP32 Slave on %s @ %d baud (no-reset DTR/RTS=False)",
                    port,
                    self.cfg.serial_baudrate,
                )
                return True
            except Exception as exc:
                logger.debug("Serial port %s unavailable: %s", port, exc)

        sim_ok = self._simulation_allowed()
        with self._lock:
            self._connected = False
            self._simulation_mode = sim_ok
            if sim_ok:
                if not self._esp_state.startswith("SIM"):
                    self._esp_state = "SIM_OK"
            else:
                self._esp_state = "ESP_DISCONNECTED"
                self._d1_front = 0
                self._d2_rear = 0
                self._d3_left = 0
                self._d4_right = 0
                self._cfg_synced = False
                self._cfg_sync_status = "DISCONNECTED"
        return False

    def _close_serial(self, expected_ser: Optional[serial.Serial] = None) -> None:
        sim_ok = self._simulation_allowed()
        with self._lock:
            if expected_ser is not None and self._ser is not expected_ser:
                return
            ser = self._ser
            self._ser = None
            self._connected = False
            self._simulation_mode = sim_ok
            if not sim_ok:
                self._esp_state = "ESP_DISCONNECTED"
                self._d1_front = 0
                self._d2_rear = 0
                self._d3_left = 0
                self._d4_right = 0
                self._cfg_synced = False
                self._cfg_sync_status = "DISCONNECTED"
        if ser is not None:
            try:
                with self._serial_write_lock:
                    ser.write(b"<CMD,0,0>\n")
                ser.close()
            except Exception:
                pass

    def _parse_line(self, line: str) -> None:
        info_match = self.INFO_PATTERN.search(line)
        if info_match:
            with self._lock:
                self._fw_version = info_match.group(1).strip()
                self._esp_cfg_stop_cm = int(info_match.group(2))
                self._esp_cfg_rel_cm = int(info_match.group(3))
                self._esp_cfg_min_pwm = int(info_match.group(4))
                self._esp_cfg_wd_ms = int(info_match.group(5))
                self._last_rx_time = time.monotonic()
                self._rx_count += 1
            return

        cfg_match = self.CFGACK_PATTERN.search(line)
        if cfg_match:
            with self._lock:
                self._esp_cfg_stop_cm = int(cfg_match.group(1))
                self._esp_cfg_rel_cm = int(cfg_match.group(2))
                self._esp_cfg_min_pwm = int(cfg_match.group(3))
                self._esp_cfg_wd_ms = int(cfg_match.group(7))
                self._cfg_synced = True
                self._cfg_sync_status = "SYNCED"
                self._last_rx_time = time.monotonic()
                self._rx_count += 1
            self._cfg_ack_event.set()
            return

        if line.startswith("<STAT,") and line.endswith(">"):
            parts = line[6:-1].split(",")
            if len(parts) == 5 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit() and parts[3].isdigit():
                with self._lock:
                    self._d1_front = int(parts[0])
                    self._d2_rear = int(parts[1])
                    self._d3_left = int(parts[2])
                    self._d4_right = int(parts[3])
                    self._esp_state = parts[4]
                    self._last_rx_time = time.monotonic()
                    self._rx_count += 1
                return
        match = self.STAT_PATTERN.search(line)
        if not match:
            return
        d1 = int(match.group(1))
        d2 = int(match.group(2))
        d3 = int(match.group(3))
        d4 = int(match.group(4))
        state = match.group(5)
        with self._lock:
            self._d1_front = d1
            self._d2_rear = d2
            self._d3_left = d3
            self._d4_right = d4
            self._esp_state = state
            self._last_rx_time = time.monotonic()
            self._rx_count += 1

    def _update_simulation(self, now: float) -> None:
        with self._lock:
            l_pwm = self._cmd_left_pwm
            r_pwm = self._cmd_right_pwm
            bypass = self._sensor_bypass
            frame = self.format_cmd_frame(l_pwm, r_pwm, bypass)
            self._last_tx_frame = frame
            self._tx_count += 1

            if self._sim_obstacle_override is not None:
                d1, d2, d3, d4 = self._sim_obstacle_override
            else:
                d1 = int(135 + 15 * math.sin(now * 0.7))
                d2 = int(140 + 15 * math.cos(now * 0.65))
                d3 = int(165 + 12 * math.sin(now * 0.4))
                d4 = int(170 + 12 * math.cos(now * 0.45))

            self._d1_front = d1
            self._d2_rear = d2
            self._d3_left = d3
            self._d4_right = d4

            if bypass:
                self._esp_state = "SIM_BYPASS"
            elif min(d1, d2) <= self.cfg.obstacle_stop_cm:
                self._esp_state = "SIM_OBSTACLE"
            elif l_pwm == 0 and r_pwm == 0:
                self._esp_state = "SIM_STOP"
            else:
                self._esp_state = "SIM_OK"

    def _io_loop(self) -> None:
        tx_period = 1.0 / float(self.cfg.uart_tx_rate_hz)
        last_tx = 0.0
        last_reconnect_attempt = 0.0
        rx_partial = ""

        while self._running:
            now = time.monotonic()
            urgent = self._urgent_tx_event.is_set()
            if urgent:
                self._urgent_tx_event.clear()

            with self._lock:
                is_conn = self._connected
                is_sim = self._simulation_mode

            if not is_conn:
                if now - last_reconnect_attempt >= 2.5:
                    last_reconnect_attempt = now
                    with self._conn_lock:
                        connected_now = self._try_connect()
                    if connected_now:
                        rx_partial = ""
                        continue

                if is_sim:
                    if urgent or (now - last_tx >= tx_period):
                        last_tx = now
                        self._update_simulation(now)
                    self._urgent_tx_event.wait(timeout=0.015)
                else:
                    self._urgent_tx_event.wait(timeout=0.05)
                continue

            # Hardware UART mode
            with self._lock:
                do_sync = self._needs_cfg_sync
                if do_sync:
                    self._needs_cfg_sync = False
            if do_sync:
                threading.Thread(
                    target=lambda: (self.request_info(), self.sync_esp32_config()),
                    name="ESP32CfgSync",
                    daemon=True,
                ).start()

            ser_in_use = None
            try:
                if urgent or (now - last_tx >= tx_period):
                    last_tx = now
                    with self._lock:
                        l_pwm = self._cmd_left_pwm
                        r_pwm = self._cmd_right_pwm
                        bypass = self._sensor_bypass
                        ser = self._ser
                    ser_in_use = ser
                    frame = self.format_cmd_frame(l_pwm, r_pwm, bypass)
                    if ser is not None:
                        with self._serial_write_lock:
                            ser.write((frame + "\n").encode("ascii"))
                        with self._lock:
                            self._last_tx_frame = frame
                            self._tx_count += 1

                with self._lock:
                    ser = self._ser
                ser_in_use = ser
                if ser is not None and ser.in_waiting > 0:
                    chunk = ser.read(ser.in_waiting).decode("ascii", errors="ignore")
                    rx_partial += chunk
                    while "\n" in rx_partial:
                        line, rx_partial = rx_partial.split("\n", 1)
                        self._parse_line(line.strip())
                    if len(rx_partial) > 256:
                        rx_partial = ""
                else:
                    self._urgent_tx_event.wait(timeout=0.005)

            except Exception as exc:
                logger.warning("UART link lost (%s) — closing serial port", exc)
                self._close_serial(expected_ser=ser_in_use)
                rx_partial = ""
