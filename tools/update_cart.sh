#!/usr/bin/env bash
# Bring the Raspberry Pi to the current version: code, settings, ESP32 firmware, service restart.
# Works from any older checkout (also one with the history from before the rewrite of 22.12.2026):
#
#   cd ~/target-tracking-cart && git fetch origin fix/follow-v2-safety
#   git show FETCH_HEAD:tools/update_cart.sh > /tmp/update_cart.sh && bash /tmp/update_cart.sh
#
# Nothing is lost: the old commit stays in the branch backup/pi-<time>, uncommitted edits go to
# `git stash`, the old settings.json to settings.json.v1.bak. No sudo password is needed as long as
# robot-cart.service runs as the current user. Safe to run again after an interruption.
set -euo pipefail

BRANCH="${CART_BRANCH:-fix/follow-v2-safety}"
URL="${CART_URL:-http://127.0.0.1:5000}"
SERVICE="robot-cart.service"
FLASH_TIMEOUT_S=900

say()  { printf '\n==> %s\n' "$*"; }
warn() { printf 'УВАГА: %s\n' "$*" >&2; }
die()  { printf 'ПОМИЛКА: %s\n' "$*" >&2; exit 1; }

find_repo() {
  if [[ -n "${CART_DIR:-}" ]]; then echo "$CART_DIR"
  elif git rev-parse --show-toplevel >/dev/null 2>&1 && [[ -f "$(git rev-parse --show-toplevel)/uart_comm.py" ]]; then
    git rev-parse --show-toplevel
  else echo "$HOME/target-tracking-cart"; fi
}

has_service() { command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "$SERVICE"; }
main_pid()    { systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0; }

# api METHOD PATH [JSON] [dotted.key]: prints the answer, or one value of it; fails when unreachable
api() {
  CART_PIN="${PIN:-}" "$PY" -c '
import json, os, sys, urllib.error, urllib.request
method, url, body, key = sys.argv[1:5]
req = urllib.request.Request(url, data=body.encode() if body else None, method=method,
                             headers={"Content-Type": "application/json", "X-Cart-Pin": os.environ["CART_PIN"]})
try:
    text = urllib.request.urlopen(req, timeout=6).read().decode()
except urllib.error.HTTPError as exc:
    text = exc.read().decode(errors="replace")
    if not key:
        print(text)
    sys.exit(1)
except Exception as exc:
    sys.exit(2)
data = json.loads(text)
for part in filter(None, key.split(".")):
    data = data[part]
print(data)
' "$1" "$URL$2" "${3:-}" "${4:-}"
}

restart_service() {
  local old_pid new_pid
  old_pid="$(main_pid)"
  if sudo -n systemctl restart "$SERVICE" 2>/dev/null; then
    :
  elif [[ "$old_pid" -gt 1 && "$(ps -o user= -p "$old_pid" | tr -d ' ')" == "$(id -un)" ]] \
      && systemctl show -p Restart --value "$SERVICE" | grep -Eq '^(on-failure|always|on-abort|on-abnormal)$'; then
    # No password for sudo: end our own process with a signal that systemd treats as a failure, and
    # it starts the service again. The wheels are already at 0 (STOP above, ESP32 watchdog 400 ms).
    kill -KILL "$old_pid"
  else
    die "потрібен пароль. Виконайте: sudo systemctl restart $SERVICE — і запустіть цей скрипт ще раз."
  fi
  for _ in $(seq 1 60); do
    sleep 2
    new_pid="$(main_pid)"
    if [[ "$new_pid" -gt 1 && "$new_pid" != "$old_pid" ]] && api GET /api/telemetry "" mode >/dev/null 2>&1; then
      return 0
    fi
  done
  die "сервіс не відповідає за 120 с. Дивіться: journalctl -u $SERVICE -n 50"
}

flash_firmware() {
  local want="$1" status answer
  answer="$(api POST /api/esp32/flash '{}' || true)"
  if [[ "$answer" != *"'ok': True"* ]]; then
    warn "прошивка не запустилась: ${answer:-немає відповіді}"
    return 1
  fi
  echo "Компіляція на Малині триває кілька хвилин..."
  for _ in $(seq 1 $((FLASH_TIMEOUT_S / 5))); do
    sleep 5
    [[ "$(api GET /api/esp32/flash "" flashing 2>/dev/null || echo True)" == "False" ]] && break
  done
  status="$(api GET /api/esp32/flash "" status 2>/dev/null || true)"
  echo "ESP32: $status"
  for _ in $(seq 1 10); do
    [[ "$(api GET /api/telemetry "" sensors.fw_version 2>/dev/null || true)" == "$want" ]] && return 0
    sleep 1
  done
  return 1
}

main() {
  local repo old_head old_ref stashed=0 ts target pid want have moved subject
  repo="$(find_repo)"
  cd "$repo" || die "не знайдено репозиторій $repo"
  PY="$repo/venv/bin/python"
  [[ -x "$PY" ]] || die "немає $PY — спершу запустіть ./run.sh"
  ts="$(date +%Y%m%d-%H%M%S)"

  PIN="${CART_ADMIN_PIN:-}"
  if has_service; then
    pid="$(main_pid)"
    if [[ -z "$PIN" && -r "/proc/$pid/environ" ]]; then
      PIN="$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^CART_ADMIN_PIN=//p')"
    fi
    say "Зупиняю візок"
    api POST /api/mode '{"mode": "STOP"}' >/dev/null || warn "веб-сервер не відповів на STOP"
  fi

  say "Завантажую $BRANCH"
  git fetch origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
  target="origin/$BRANCH"
  old_head="$(git rev-parse HEAD)"
  old_ref="$(git symbolic-ref -q --short HEAD || true)"

  local rollback="$old_head"
  if [[ "$old_head" != "$(git rev-parse "$target")" ]]; then
    git branch "backup/pi-$ts" "$old_head"
    rollback="backup/pi-$ts"
  else
    rollback="$(git for-each-ref --sort=-committerdate --count=1 --format='%(refname:short)' 'refs/heads/backup/pi-*')"
    echo "Старий стан збережено в гілці backup/pi-$ts"
  fi
  if git show-ref --verify --quiet "refs/heads/$BRANCH" \
      && ! git merge-base --is-ancestor "refs/heads/$BRANCH" "$target"; then
    git branch "backup/pi-$ts-$(basename "$BRANCH")" "refs/heads/$BRANCH"
  fi
  local known
  known="$(git log --format=%s "$target")"
  while IFS= read -r subject; do
    [[ -z "$subject" ]] || grep -qxF -- "$subject" <<<"$known" || echo "Лише на Малині (є в backup/pi-$ts): $subject"
  done < <(git log --format=%s "$target..$old_head")

  if ! git diff --quiet HEAD; then
    git -c user.name=pi -c user.email=pi@localhost stash push -m "update_cart $ts" >/dev/null
    stashed=1
    warn "незакомічені зміни сховано: git stash list → update_cart $ts"
  fi
  while IFS= read -r moved; do
    if git cat-file -e "$target:$moved" 2>/dev/null; then
      mkdir -p "$HOME/cart-backup-$ts/$(dirname "$moved")"
      mv -- "$moved" "$HOME/cart-backup-$ts/$moved"
      warn "$moved заважав оновленню, перенесено в ~/cart-backup-$ts/"
    fi
  done < <(git -c core.quotePath=false ls-files --others --exclude-standard)

  git checkout -q -B "$BRANCH" "$target"
  echo "Код: $(git log -1 --format='%h %s')"

  say "Тести (камеру, порт ESP32, settings.json і operators.json не чіпають)"
  local test_log="$HOME/cart-update-$ts.log"
  if ! "$PY" test_system.py >"$test_log" 2>&1 && ! "$PY" test_system.py >"$test_log" 2>&1; then
    tail -n 25 "$test_log"
    if [[ -n "$old_ref" ]]; then git checkout -q -B "$old_ref" "$old_head"; else git checkout -q --detach "$old_head"; fi
    [[ "$stashed" -eq 0 ]] || git stash pop -q
    die "тести не пройшли, повернуто попередній код. Сервіс не перезапускався. Повний журнал: $test_log"
  fi
  grep -E '^\[(PASS|SKIP)\]' "$test_log"
  rm -f "$test_log"

  say "Налаштування"
  "$PY" -c 'import config; print("settings.json: версія", config.SETTINGS_VERSION, "| стоп", config.CONFIG.obstacle_stop_cm, "см")'

  if ! has_service; then
    warn "$SERVICE не запущено. Прошийте ESP32: ./tools/flash_esp32.sh, потім запустіть ./run.sh"
    return 0
  fi

  say "Перезапускаю сервіс"
  restart_service

  say "Прошивка ESP32"
  want="$(sed -nE 's/.*FW_VERSION += "([^"]+)".*/\1/p' esp32_firmware/esp32_slave/esp32_slave.ino)"
  sleep 3
  have="$(api GET /api/telemetry "" sensors.fw_version 2>/dev/null || true)"
  if [[ "$(api GET /api/telemetry "" sensors.uart_connected)" != "True" ]]; then
    warn "ESP32 не підключено по USB. Підключіть і запустіть скрипт ще раз."
  elif [[ "$have" == "$want" ]]; then
    echo "Уже v$want"
  else
    echo "На платі v${have:-невідома}, потрібна v$want"
    flash_firmware "$want" || warn "ESP32 не прошито. Візок працює зі старою прошивкою, але стоп перед перешкодою слабший. Повторіть: ./tools/flash_esp32.sh"
  fi

  sleep 2
  say "Підсумок"
  echo "Код:        $(git log -1 --format='%h %s')"
  echo "ESP32:      v$(api GET /api/telemetry "" sensors.fw_version) (потрібна v$want), пороги: $(api GET /api/telemetry "" sensors.cfg_sync_status)"
  local camera
  camera="$(api GET /api/telemetry "" camera_source)"
  echo "Камера:     $camera"
  [[ "$camera" != DEMO* ]] || warn "камеру не знайдено, АВТО не поїде. Перевірте шлейф: rpicam-hello --list-cameras"
  echo "Стоп:       $(api GET /api/telemetry "" sensors.obstacle_stop_cm) см, режим: $(api GET /api/telemetry "" mode)"
  [[ -z "$rollback" ]] || echo "Відкат:     git checkout $rollback && cp settings.json.v1.bak settings.json (якщо файл є), потім перезапуск сервісу"
}

main "$@"
