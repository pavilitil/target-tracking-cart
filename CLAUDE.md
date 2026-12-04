# CLAUDE.md — Target Tracking Assistant Cart (RPi4 Master + ESP32 Slave)

## Project Overview
Two-loop autonomous target-tracking assistant cart (follows a registered operator at 1.0–1.5 m, carries 5–10 kg, avoids 360° obstacles < 35 cm).
- **Master:** Raspberry Pi 4 (Debian 64-bit, Python 3.13, ARM Cortex-A72) + CSI camera Waveshare OV5647 (`60.6°` FOV, `640x480 @ 30 FPS`), `YOLOv8n-NCNN` + `OMP_WAIT_POLICY=PASSIVE` + `GOMP_SPINCOUNT=0`.
- **Slave:** ESP32 DevKit V1 (30-pin) connected via USB UART (`/dev/ttyUSB0 @ 115200 baud`), driving 2× L298N (2 kHz PWM, 4× JGY-370 12V 160 RPM 4WD worm gear motors) and reading 4× 360° ultrasonic sensors (D1 Front US-025A, D2 Rear HC-SR04, D3 Left HC-SR04, D4 Right HC-SR04).

## Token-Saving Rules for Agent
- **NEVER read or search inside `venv/`, `models/`, or `__pycache__/`.**
- Run Python commands ONLY via `./venv/bin/python` (created with `--system-site-packages` for `picamera2`).
- Run verification tests after changes with: `./venv/bin/python test_system.py`

## File Map (Read only what you edit)
- `config.py` — `CartConfig` dataclass (31 persisted settings in `settings.json`, `reset_to_defaults()`, `operators.json` path).
- `vision_tracker.py` — `CameraStream` (`Picamera2` -> `OpenCV` -> `DEMO_SIMULATOR`), `OperatorDatabase` (360° Dual-Zone HSV Re-ID + Whitelist), `PersonTracker` (`YOLOv8n-NCNN` + `SLEEP_IDLE`/`ECO_IDLE`), `draw_hud_overlay()`.
- `pid_controller.py` — `PIDController` and `DualPIDCartController` (Angular/Linear PID, `FUSED_US` sensor fusion, `PASS_CORNER`, `SEARCH_PIVOT 180°`, 360° front/rear safety, TTC brake).
- `uart_comm.py` — `UARTBridge` (`<CMD,L,R[,1]>\n` TX @ 25 Hz + fast `<10 ms` STOP, `<STAT,D1,D2,D3,D4,STATE>\n` RX, `reconnect()`, bench bypass).
- `app.py` — `RobotCartSupervisor` (30 FPS control loop) + Flask server (`:5000`, PWA `/manifest.json`, `/video_feed`, `/api/telemetry`, `/api/settings`, `/api/settings/reset`, `/api/operators/*`, `/api/sensor_bypass`, `/api/uart/reconnect`, `/api/logs`).
- `templates/index.html`, `static/app.js`, `static/style.css`, `static/icon.svg` — 3-Tab Dark Web UI + PWA («Пульт / Датчики / Система», analog joystick + D-Pad + WASD, 360° radar, 360° operator scanner, 31 live parameters, 5-stage diagnostics).
- `esp32_firmware/esp32_slave/esp32_slave.ino` — ESP32 C++ firmware (2 kHz L298N PWM, 4WD, 360° D1 front + D2 rear interlock, `<CMD,L,R,1>` bench bypass, `400 ms` watchdog).
- `robot-cart.service` — `systemd` unit template for auto-start on boot.
- `test_system.py` — 8-suite automated verification suite.
- `RPI4_DATASHEET_RULES.md` — Mandatory Raspberry Pi 4 Model B Datasheet (Release 1.1) hardware, GPIO, USB current (1.1A), and thermal rules.
