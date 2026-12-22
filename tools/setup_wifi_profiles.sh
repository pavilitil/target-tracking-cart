#!/usr/bin/env bash
set -euo pipefail

# Configure multiple Wi-Fi profiles in NetworkManager with mobile hotspots prioritized
# ABOVE stationary Wi-Fi (priority 50) and fallback AP `cartap` (priority 10).
#
# Does NOT switch the active connection so your SSH session stays alive.
#
# Usage:
#   cp tools/wifi_profiles.conf.example tools/wifi_profiles.conf
#   chmod 600 tools/wifi_profiles.conf   # edit with your real SSIDs & passwords
#   sudo ./tools/setup_wifi_profiles.sh

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Run with sudo: sudo $0 [config_file]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF_FILE="${1:-$SCRIPT_DIR/wifi_profiles.conf}"
STATIONARY_PRIO="${STATIONARY_WIFI_PRIORITY:-50}"
AP_PRIO="${CART_AP_PRIORITY:-80}"
AP_CON="cartap"

if [[ ! -f "$CONF_FILE" ]]; then
  echo "ERROR: Config file not found: $CONF_FILE" >&2
  echo "Copy $SCRIPT_DIR/wifi_profiles.conf.example to $CONF_FILE and fill in your Wi-Fi credentials." >&2
  exit 1
fi

# Collect profile names managed by the config file so we don't lower them as stationary Wi-Fi
declare -A MANAGED_CONS=()
while IFS='|' read -r prio con_name ssid psk; do
  [[ -z "${prio// }" || "${prio:0:1}" == "#" ]] && continue
  MANAGED_CONS["$con_name"]=1
done < "$CONF_FILE"

# Lower existing stationary Wi-Fi profiles to priority 50 (below mobile hotspots 110..130)
while IFS=: read -r cname ctype; do
  [[ "$ctype" != "802-11-wireless" ]] && continue
  [[ "$cname" == "$AP_CON" ]] && continue
  [[ -n "${MANAGED_CONS[$cname]+x}" ]] && continue
  echo "Setting stationary Wi-Fi '$cname' priority to ${STATIONARY_PRIO}..."
  nmcli con modify "$cname" connection.autoconnect yes connection.autoconnect-priority "$STATIONARY_PRIO"
done < <(nmcli -t -f NAME,TYPE con show)

# Ensure CART-AP stays above stationary Wi-Fi (default 80) and below mobile hotspots (110..130)
if nmcli -t -f NAME con show | grep -Fxq "$AP_CON"; then
  echo "Setting '$AP_CON' priority to ${AP_PRIO}..."
  nmcli con modify "$AP_CON" connection.autoconnect yes connection.autoconnect-priority "$AP_PRIO"
fi

# Add or update each mobile hotspot profile WITHOUT activating it
while IFS='|' read -r prio con_name ssid psk; do
  [[ -z "${prio// }" || "${prio:0:1}" == "#" ]] && continue
  if [[ "${#psk}" -lt 8 ]]; then
    echo "ERROR: Password for '$ssid' ($con_name) must be at least 8 characters." >&2
    exit 1
  fi
  if nmcli -t -f NAME con show | grep -Fxq "$con_name"; then
    echo "Updating Wi-Fi profile '$con_name' (SSID='$ssid', priority=${prio})..."
    nmcli con modify "$con_name" \
      802-11-wireless.ssid "$ssid" \
      wifi-sec.key-mgmt wpa-psk \
      wifi-sec.psk "$psk" \
      connection.autoconnect yes \
      connection.autoconnect-priority "$prio"
  else
    echo "Adding Wi-Fi profile '$con_name' (SSID='$ssid', priority=${prio})..."
    nmcli con add \
      type wifi \
      ifname wlan0 \
      con-name "$con_name" \
      autoconnect yes \
      ssid "$ssid" -- \
      wifi-sec.key-mgmt wpa-psk \
      wifi-sec.psk "$psk" \
      connection.autoconnect-priority "$prio"
  fi
done < "$CONF_FILE"

echo ""
echo "=== Wi-Fi autoconnect priorities (higher = preferred) ==="
nmcli -t -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY con show | grep ':802-11-wireless:' | sort -t: -k4 -rn
