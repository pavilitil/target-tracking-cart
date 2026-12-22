#!/usr/bin/env bash
set -euo pipefail

# SD card protection — Level 1 (safe without read-only overlay FS):
#   1. Narrow sudoers rule allowing only `systemctl poweroff` from the Web UI
#   2. Hardware shutdown button: dtoverlay=gpio-shutdown (GPIO3 <-> GND)
#   3. RAM-only systemd journal (Storage=volatile) to eliminate SD write wear
#   4. Sync robot-cart.service (with TimeoutStopSec=10)
#
# Run as root on Raspberry Pi:
#   sudo ./tools/setup_sd_protect.sh

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_USER="${SUDO_USER:-pi}"

# 1. Narrow sudoers rule (poweroff ONLY)
SUDOERS_TMP="$(mktemp)"
cat > "$SUDOERS_TMP" <<EOF
# Allow Target Tracking Cart Web UI to cleanly power off Raspberry Pi
${TARGET_USER} ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff
EOF
chmod 0440 "$SUDOERS_TMP"
visudo -cf "$SUDOERS_TMP"
install -m 0440 "$SUDOERS_TMP" /etc/sudoers.d/robot-cart-poweroff
rm -f "$SUDOERS_TMP"
echo "[OK] Installed /etc/sudoers.d/robot-cart-poweroff for user '${TARGET_USER}'."

# 2. Hardware shutdown button on GPIO3 <-> GND (active low, internal pull-up)
BOOT_CFG="/boot/firmware/config.txt"
if [[ -f "$BOOT_CFG" ]]; then
  if grep -qE '^\s*dtoverlay=gpio-shutdown' "$BOOT_CFG"; then
    echo "[OK] dtoverlay=gpio-shutdown already present in $BOOT_CFG."
  else
    if grep -qE '^\[all\]' "$BOOT_CFG"; then
      sed -i '/^\[all\]/a dtoverlay=gpio-shutdown' "$BOOT_CFG"
    else
      printf '\n[all]\ndtoverlay=gpio-shutdown\n' >> "$BOOT_CFG"
    fi
    echo "[OK] Added dtoverlay=gpio-shutdown to $BOOT_CFG (reboot required to activate GPIO3 button)."
  fi
else
  echo "[WARN] $BOOT_CFG not found; skipping gpio-shutdown overlay."
fi

# 3. Volatile journald (RAM logs only, protects microSD from write wear)
JCFG="/etc/systemd/journald.conf"
if [[ -f "$JCFG" ]]; then
  if grep -qE '^\s*#?\s*Storage=' "$JCFG"; then
    sed -i -E 's/^\s*#?\s*Storage=.*/Storage=volatile/' "$JCFG"
  else
    printf '\nStorage=volatile\n' >> "$JCFG"
  fi
  systemctl restart systemd-journald
  echo "[OK] Set Storage=volatile in $JCFG and restarted systemd-journald."
fi

# 4. Sync systemd service unit (includes TimeoutStopSec=10)
if [[ -f "$REPO_DIR/robot-cart.service" ]]; then
  install -m 0644 "$REPO_DIR/robot-cart.service" /etc/systemd/system/robot-cart.service
  systemctl daemon-reload
  echo "[OK] Synced /etc/systemd/system/robot-cart.service and reloaded systemd."
fi

echo ""
echo "=== SD Protection Level 1 complete ==="
echo "Level 2 (read-only overlay FS via raspi-config) is NOT enabled automatically."
