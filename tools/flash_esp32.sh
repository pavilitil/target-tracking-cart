#!/usr/bin/env bash
set -euo pipefail

# Compile and flash the ESP32 slave firmware directly from Raspberry Pi 4.
# The sketch is compiled first; robot-cart.service is stopped only for the upload itself. When the
# web app runs this script (CART_FLASH_FROM_APP=1), the app has already released the port and the
# service must stay up: stopping it would kill this script too.
# Usage: ./tools/flash_esp32.sh [PORT] [FQBN]
#   PORT defaults to /dev/ttyUSB0
#   FQBN defaults to esp32:esp32:esp32

export PATH="$HOME/.local/bin:$PATH"
PORT="${1:-/dev/ttyUSB0}"
FQBN="${2:-esp32:esp32:esp32}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SKETCH_DIR="$REPO_DIR/esp32_firmware/esp32_slave"
VENV_PY="$REPO_DIR/venv/bin/python"

if ! command -v arduino-cli >/dev/null 2>&1; then
  echo "ERROR: arduino-cli not found in PATH or \$HOME/.local/bin" >&2
  echo "Fallback: compile .bin on a laptop and flash with esptool at 0x10000." >&2
  exit 1
fi

if [[ ! -e "$PORT" ]]; then
  echo "ERROR: Serial port $PORT not found" >&2
  exit 1
fi

echo "Compiling $SKETCH_DIR for $FQBN..."
arduino-cli compile --fqbn "$FQBN" "$SKETCH_DIR"

SERVICE_WAS_ACTIVE=0
if [[ "${CART_FLASH_FROM_APP:-0}" == "1" ]]; then
  echo "Started by the web app: robot-cart.service stays up."
elif command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet robot-cart.service; then
  SERVICE_WAS_ACTIVE=1
  echo "Stopping robot-cart.service..."
  sudo systemctl stop robot-cart.service
fi

restart_service() {
  if [[ "$SERVICE_WAS_ACTIVE" -eq 1 ]]; then
    echo "Restarting robot-cart.service..."
    sudo systemctl start robot-cart.service || true
  fi
}
trap restart_service EXIT

echo "Uploading to $PORT..."
arduino-cli upload -p "$PORT" --fqbn "$FQBN" "$SKETCH_DIR"

echo "Verifying <INFO> response (up to 5 s)..."
if [[ -x "$VENV_PY" ]]; then
  INFO_OUT="$("$VENV_PY" - "$PORT" <<'PY'
import re, sys, time, serial
port = sys.argv[1]
ser = serial.Serial()
ser.port = port
ser.baudrate = 115200
ser.timeout = 0.2
ser.dtr = False
ser.rts = False
ser.open()
try:
    deadline = time.monotonic() + 5.0
    asked = False
    buf = ""
    while time.monotonic() < deadline:
        if not asked and (deadline - time.monotonic()) <= 3.5:
            ser.write(b"<GETINFO>\n")
            asked = True
        chunk = ser.read(256).decode("ascii", errors="ignore")
        if chunk:
            buf += chunk
            m = re.search(r"<INFO,FW=([^,>]+),([^>]+)>", buf)
            if m:
                print(f"OK v{m.group(1)} ({m.group(2)})")
                sys.exit(0)
    print("ERROR: no <INFO> received within 5 s")
    sys.exit(2)
finally:
    ser.close()
PY
)"
  echo "$INFO_OUT"
  [[ "$INFO_OUT" == OK* ]] || exit 2
else
  echo "WARNING: venv python not found; skipping <INFO> check."
fi
