#!/usr/bin/env bash
set -euo pipefail

# SD card protection — Level 1 (safe without read-only overlay FS):
#   1. Narrow sudoers rule allowing only `systemctl poweroff` from the Web UI
#   2. Hardware shutdown button: dtoverlay=gpio-shutdown (GPIO3 <-> GND)
#   3. Small persistent systemd journal, flushed every 15 min: little SD wear, and the log of the
#      last run survives a reboot (needed to find out why the cart stopped)
#   4. Sync robot-cart.service; CART_ADMIN_PIN moves to /etc/default/robot-cart and survives updates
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

# 3. Compact persistent journal
JDIR="/etc/systemd/journald.conf.d"
mkdir -p "$JDIR" /var/log/journal
cat > "$JDIR/robot-cart.conf" <<'EOF'
[Journal]
Storage=persistent
SystemMaxUse=32M
SyncIntervalSec=15min
EOF
systemctl restart systemd-journald
echo "[OK] Journal: persistent, at most 32 MB, written every 15 min ($JDIR/robot-cart.conf)."

# 4. Sync systemd service unit, keeping the PIN set earlier in the unit or in a drop-in
UNIT="/etc/systemd/system/robot-cart.service"
ENV_FILE="/etc/default/robot-cart"
if [[ -f "$REPO_DIR/robot-cart.service" ]]; then
  if ! grep -qs '^CART_ADMIN_PIN=' "$ENV_FILE"; then
    OLD_PIN="$(cat "$UNIT" "$UNIT.d/"*.conf 2>/dev/null \
      | sed -nE 's/^Environment="?CART_ADMIN_PIN=([^"[:space:]]+)"?.*/\1/p' | tail -n 1 || true)"
    if [[ -n "$OLD_PIN" ]]; then
      (umask 077; printf 'CART_ADMIN_PIN=%s\n' "$OLD_PIN" >> "$ENV_FILE")
      echo "[OK] Moved CART_ADMIN_PIN to $ENV_FILE."
    fi
  fi
  [[ -f "$UNIT" ]] && cp -a "$UNIT" "$UNIT.bak"
  install -m 0644 "$REPO_DIR/robot-cart.service" "$UNIT"
  systemctl daemon-reload
  echo "[OK] Synced $UNIT and reloaded systemd (takes effect after: sudo systemctl restart robot-cart)."
fi

echo ""
echo "=== SD Protection Level 1 complete ==="
echo "Level 2 (read-only overlay FS via raspi-config) is NOT enabled automatically."
