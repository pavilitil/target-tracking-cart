#!/usr/bin/env bash
set -euo pipefail

# Configure offline Wi-Fi AP fallback (CART-AP @ 192.168.4.1), mDNS hostname `cart`,
# and persistent port 80 -> 5000 redirect via nftables.
#
# Run as root on the Raspberry Pi:
#   sudo ./tools/setup_network.sh
# Optional env vars (NEVER commit passwords to git!):
#   CART_AP_PASSWORD="..."  (min 8 chars; prompted interactively if unset)
#   HOME_WIFI_CON="..."     (auto-detected from active wlan0 connection if unset)
#   AP_SSID="CART-AP"

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi

AP_SSID="${AP_SSID:-CART-AP}"
AP_CON="cartap"
AP_IP="192.168.4.1/24"
AP_PRIO="${CART_AP_PRIORITY:-80}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-pi}"

AP_PASS="${CART_AP_PASSWORD:-}"
if [[ -z "$AP_PASS" ]]; then
  read -rsp "Введіть WPA2-пароль для точки доступу ${AP_SSID} (мін. 8 символів): " AP_PASS
  echo ""
fi
if [[ "${#AP_PASS}" -lt 8 ]]; then
  echo "ERROR: Пароль Wi-Fi має містити щонайменше 8 символів." >&2
  exit 1
fi

HOME_CON="${HOME_WIFI_CON:-}"
if [[ -z "$HOME_CON" ]]; then
  HOME_CON="$(nmcli -t -f NAME,TYPE,DEVICE con show --active | awk -F: '$2=="802-11-wireless" && $3=="wlan0" {print $1; exit}')"
fi

HOME_PRIO=0
if [[ -n "$HOME_CON" && "$HOME_CON" != "$AP_CON" ]]; then
  HOME_PRIO="$(nmcli -g connection.autoconnect-priority con show "$HOME_CON" 2>/dev/null || echo 0)"
fi
if [[ "$HOME_PRIO" =~ ^[0-9]+$ && "$HOME_PRIO" -gt 100 ]]; then
  echo "Active profile '$HOME_CON' is a mobile hotspot (priority ${HOME_PRIO}) - leaving it as is."
elif [[ -n "$HOME_CON" && "$HOME_CON" != "$AP_CON" ]]; then
  echo "Setting stationary Wi-Fi profile '$HOME_CON' autoconnect-priority to 50 (below mobile hotspots)..."
  nmcli con modify "$HOME_CON" connection.autoconnect yes connection.autoconnect-priority 50
else
  echo "WARNING: Active home Wi-Fi profile on wlan0 not detected; skipping priority 50."
fi

if ! nmcli -t -f NAME con show | grep -Fxq "$AP_CON"; then
  echo "Creating AP profile '$AP_CON'..."
  nmcli con add type wifi ifname wlan0 con-name "$AP_CON" autoconnect yes ssid "$AP_SSID"
fi

# Modified in place: deleting an active AP profile would drop everyone who is connected through it
echo "Configuring '$AP_CON' (SSID=${AP_SSID}, ${AP_IP}, priority ${AP_PRIO}) — NOT activating now..."
nmcli con modify "$AP_CON" \
  802-11-wireless.ssid "$AP_SSID" \
  802-11-wireless.mode ap \
  802-11-wireless.band bg \
  802-11-wireless.channel 6 \
  wifi-sec.key-mgmt wpa-psk \
  wifi-sec.psk "$AP_PASS" \
  ipv4.method shared \
  ipv4.addresses "$AP_IP" \
  connection.autoconnect-priority "$AP_PRIO"

if [[ -f "$SCRIPT_DIR/cart-net-switch" ]]; then
  echo "Installing /usr/local/sbin/cart-net-switch + narrow sudoers rule for Web UI switching..."
  install -m 0755 -o root -g root "$SCRIPT_DIR/cart-net-switch" /usr/local/sbin/cart-net-switch
  SUDOERS_TMP="$(mktemp)"
  cat > "$SUDOERS_TMP" <<EOF
# Allow Target Tracking Cart Web UI to switch between saved Wi-Fi / CART-AP profiles
${TARGET_USER} ALL=(root) NOPASSWD: /usr/local/sbin/cart-net-switch *
EOF
  chmod 0440 "$SUDOERS_TMP"
  visudo -cf "$SUDOERS_TMP"
  install -m 0440 "$SUDOERS_TMP" /etc/sudoers.d/robot-cart-net-switch
  rm -f "$SUDOERS_TMP"
fi

echo "Setting hostname to 'cart', enabling avahi-daemon (cart.local), and adding AP DNS entry..."
hostnamectl set-hostname cart
if grep -qE '^127\.0\.1\.1\s' /etc/hosts; then
  sed -i -E 's/^127\.0\.1\.1\s.*/127.0.1.1\tcart/' /etc/hosts
else
  printf '127.0.1.1\tcart\n' >> /etc/hosts
fi
systemctl enable --now avahi-daemon

# Ensure `http://cart.local` and `http://cart` resolve via regular DNS in CART-AP mode too
# (works even on older Android devices without mDNS)
mkdir -p /etc/NetworkManager/dnsmasq-shared.d
cat > /etc/NetworkManager/dnsmasq-shared.d/cart.conf <<'DNS'
address=/cart.local/192.168.4.1
address=/cart/192.168.4.1
DNS

echo "Configuring persistent port 80 -> 5000 redirect..."
NFT_TMP="$(mktemp)"
cat > "$NFT_TMP" <<'NFT'
#!/usr/sbin/nft -f
# Only this table is replaced: rules of NetworkManager, Tailscale, Docker etc. stay untouched
table ip cart_nat
delete table ip cart_nat

table ip cart_nat {
    chain prerouting {
        type nat hook prerouting priority dstnat; policy accept;
        tcp dport 80 redirect to :5000
    }
    chain output {
        type nat hook output priority -100; policy accept;
        fib daddr type local tcp dport 80 redirect to :5000
    }
}
NFT
nft -c -f "$NFT_TMP"
mkdir -p /etc/nftables.d
NFT_CART="/etc/nftables.d/robot-cart.nft"
install -m 0644 "$NFT_TMP" "$NFT_CART"
rm -f "$NFT_TMP"
if [[ ! -f /etc/nftables.conf ]] || grep -q 'cart_nat' /etc/nftables.conf; then
  # Missing, or written by an older version of this script
  [[ -f /etc/nftables.conf ]] && cp -a /etc/nftables.conf /etc/nftables.conf.cart.bak
  printf '#!/usr/sbin/nft -f\ninclude "%s"\n' "$NFT_CART" > /etc/nftables.conf
elif ! grep -qF "$NFT_CART" /etc/nftables.conf; then
  printf '\ninclude "%s"\n' "$NFT_CART" >> /etc/nftables.conf
fi
nft -f "$NFT_CART"
systemctl enable nftables

echo ""
echo "=== DONE ==="
echo "AP profile '$AP_CON' ready (SSID: ${AP_SSID}, IP: 192.168.4.1, priority ${AP_PRIO}) — NOT activated so SSH stays up."
echo "Web UI URLs: http://192.168.4.1 (in AP mode) or http://cart.local (mDNS)."
if [[ -n "$HOME_CON" ]]; then
  echo "To switch back to home Wi-Fi after testing AP: sudo nmcli con up \"$HOME_CON\""
fi
