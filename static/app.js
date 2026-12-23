/* Cart web UI: tabs, manual drive, settings, telemetry polling */

let activeTab = "control";
let currentMode = "STOP";
let manualStyle = "joystick";
let manualMaxPwm = 178;
let videoPaused = false;
let videoEco = false;
let videoReconnectTimer = null;
let audioEnabled = false;
let audioCtx = null;
let targetLocked = false;
let sensorBypass = false;
let sensorBypassRemS = 0;
let settingsHydrated = false;
let lastAlertState = "";
let lastOperatorListSig = "";
let diagLogsText = "";
let telemetryInFlight = false;
let telemetryFailCount = 0;
let wasScanActive = false;
let currentCalibK = 350.0;
let quickTuneTimer = null;
let quickTunePending = {};
// New for every page load: lets the cart tell a reloaded page from a late packet of the old one
const manualSid = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
let manualSeq = 0;
let manualPinPrompted = false;
let manualInFlight = false;
let manualAbortCtrl = null;

// Keyboard & Manual vector state
const pressedKeys = new Set();
let dpadVector = { x: 0, y: 0, active: false };
let joyVector = { x: 0, y: 0, active: false };
let manualSendTimer = null;

// Audio alerts
function unlockAudioContext() {
  if (!audioCtx) {
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (AudioCtor) audioCtx = new AudioCtor();
  }
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playBeep(freq = 640, dur = 0.12) {
  if (!audioEnabled) return;
  try {
    const ctx = unlockAudioContext();
    if (!ctx) return;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + dur);
  } catch (_) {}
}

function toggleAudioAlarm() {
  audioEnabled = !audioEnabled;
  const btn = document.getElementById("btn-audio-toggle");
  if (btn) btn.classList.toggle("active", audioEnabled);
  if (audioEnabled) {
    unlockAudioContext();
    playBeep(880, 0.08);
  }
}

// Tabs and video pause
function switchTab(tabName) {
  activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-view").forEach((v) => {
    v.classList.toggle("active", v.id === `tab-${tabName}`);
  });
  if (tabName === "system") {
    fetchOperators();
    fetchDiagnostics();
    fetchNetworkInfo();
  }
}

function toggleVideoStream() {
  videoPaused = !videoPaused;
  applyVideoStreamState();
}

async function toggleVideoEco() {
  try {
    const res = await apiPost("/api/video_mode", { eco: !videoEco });
    if (res.ok) {
      videoEco = Boolean(res.video_eco);
      const btn = document.getElementById("btn-video-eco");
      if (btn) btn.classList.toggle("active", videoEco);
      showSettingsToast(videoEco ? "Економний відеопотік: 480×360, 10 FPS" : "Стандартний відеопотік: 640×480");
    }
  } catch (_) {}
}

function initVideoAutoReconnect() {
  const img = document.getElementById("video-stream");
  if (!img) return;
  img.addEventListener("error", () => {
    if (videoPaused || document.hidden) return;
    if (videoReconnectTimer) clearTimeout(videoReconnectTimer);
    videoReconnectTimer = setTimeout(() => {
      if (!videoPaused && !document.hidden) {
        img.setAttribute("src", "/video_feed?t=" + Date.now());
      }
    }, 1000);
  });
}

function applyVideoStreamState() {
  const img = document.getElementById("video-stream");
  const mask = document.getElementById("video-paused-mask");
  const btn = document.getElementById("btn-video-toggle");
  const shouldPause = videoPaused || document.hidden;
  if (img) {
    if (shouldPause) {
      img.removeAttribute("src");
    } else if (!img.getAttribute("src")) {
      img.setAttribute("src", "/video_feed?t=" + Date.now());
    }
  }
  if (mask) mask.classList.toggle("hidden", !videoPaused);
  if (btn) btn.classList.toggle("active", !videoPaused);
}

document.addEventListener("visibilitychange", () => {
  applyVideoStreamState();
  if (document.hidden) {
    resetAllManualInputs();
  } else {
    pollTelemetry();
  }
});

window.addEventListener("blur", resetAllManualInputs);

// API helpers (supports optional CART_ADMIN_PIN via X-Cart-Pin header)
function apiHeaders() {
  const headers = { "Content-Type": "application/json" };
  const savedPin = sessionStorage.getItem("cart_admin_pin");
  if (savedPin) headers["X-Cart-Pin"] = savedPin;
  return headers;
}

function askAdminPin() {
  const entered = prompt("Введіть PIN-код адміністратора (CART_ADMIN_PIN):");
  if (entered === null || entered.trim() === "") return false;
  sessionStorage.setItem("cart_admin_pin", entered.trim());
  return true;
}

async function apiPost(url, payload = {}, _retried = false, method = "POST") {
  const res = await fetch(url, {
    method,
    headers: apiHeaders(),
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (res.status === 403 && data && data.pin_required && !_retried) {
    if (askAdminPin()) return apiPost(url, payload, true, method);
  }
  return data;
}

async function setMode(mode) {
  unlockAudioContext();
  resetAllManualInputs(false);
  try {
    const data = await apiPost("/api/mode", { mode });
    if (data.ok) {
      currentMode = data.mode;
      renderModeUI(currentMode);
    } else if (data.error) {
      showSettingsToast(data.error);
    }
  } catch (err) {
    console.error("Mode switch error:", err);
  }
}

function renderModeUI(mode) {
  const bAuto = document.getElementById("btn-mode-auto");
  const bMan = document.getElementById("btn-mode-manual");
  const bStop = document.getElementById("btn-mode-stop");
  bAuto.className = "mode-btn" + (mode === "AUTO" ? " active-auto" : "");
  bMan.className = "mode-btn" + (mode === "MANUAL" ? " active-manual" : "");
  bStop.className = "mode-btn" + (mode === "STOP" ? " active-stop" : "");

  document.getElementById("panel-auto").classList.toggle("hidden", mode !== "AUTO");
  document.getElementById("panel-manual").classList.toggle("hidden", mode !== "MANUAL");
  document.getElementById("panel-stop").classList.toggle("hidden", mode !== "STOP");
  document.getElementById("hud-stop-stamp").classList.toggle("hidden", mode !== "STOP");
}

function setPowerLimit(pwm) {
  manualMaxPwm = pwm;
  document.querySelectorAll(".limit-group .seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.limit) === pwm);
  });
}

function setManualStyle(style) {
  manualStyle = style;
  document.getElementById("btn-style-joy").classList.toggle("active", style === "joystick");
  document.getElementById("btn-style-dpad").classList.toggle("active", style === "dpad");
  document.getElementById("manual-joystick-wrap").classList.toggle("hidden", style !== "joystick");
  document.getElementById("manual-dpad-wrap").classList.toggle("hidden", style !== "dpad");
}

// Manual drive: joystick, d-pad, WASD
function computeManualVector() {
  if (joyVector.active) return { x: joyVector.x, y: joyVector.y };
  if (dpadVector.active) return { x: dpadVector.x, y: dpadVector.y };
  let x = 0;
  let y = 0;
  if (pressedKeys.has("KeyW") || pressedKeys.has("ArrowUp")) y += 1;
  if (pressedKeys.has("KeyS") || pressedKeys.has("ArrowDown")) y -= 1;
  if (pressedKeys.has("KeyD") || pressedKeys.has("ArrowRight")) x += 0.85;
  if (pressedKeys.has("KeyA") || pressedKeys.has("ArrowLeft")) x -= 0.85;
  return { x, y };
}

function postManualFrame(x, y, force = false) {
  if (manualInFlight) {
    if (!force) return;
    if (manualAbortCtrl) {
      try { manualAbortCtrl.abort(); } catch (_) {}
    }
  }
  manualSeq += 1;
  const seq = manualSeq;
  manualInFlight = true;
  const ctrl = new AbortController();
  manualAbortCtrl = ctrl;
  const timer = setTimeout(() => ctrl.abort(), 300);
  fetch("/api/manual", {
    method: "POST",
    headers: apiHeaders(),
    body: JSON.stringify({ x, y, max_pwm: manualMaxPwm, seq, sid: manualSid }),
    signal: ctrl.signal,
  })
    .then((res) => {
      if (res.status === 403 && !manualPinPrompted) {
        manualPinPrompted = true;
        resetAllManualInputs(false);
        askAdminPin();
      } else if (res.ok) {
        manualPinPrompted = false;
      }
    })
    .catch(() => {})
    .finally(() => {
      clearTimeout(timer);
      if (manualAbortCtrl === ctrl) {
        manualInFlight = false;
        manualAbortCtrl = null;
      }
    });
}

function sendManualTick() {
  if (currentMode !== "MANUAL") return;
  const vec = computeManualVector();
  if (vec.x === 0 && vec.y === 0 && !joyVector.active && !dpadVector.active && pressedKeys.size === 0) {
    return;
  }
  postManualFrame(vec.x, vec.y, false);
}

function sendManualStop() {
  if (currentMode === "MANUAL") {
    postManualFrame(0, 0, true);
  }
}

function resetAllManualInputs(sendStop = true) {
  const wasActive = pressedKeys.size > 0 || joyVector.active || dpadVector.active;
  pressedKeys.clear();
  joyVector = { x: 0, y: 0, active: false };
  dpadVector = { x: 0, y: 0, active: false };
  const knob = document.getElementById("joystick-knob");
  if (knob) knob.style.transform = "translate(0px, 0px)";
  document.querySelectorAll(".dpad-btn.pressed").forEach((b) => b.classList.remove("pressed"));
  if (sendStop && wasActive) {
    sendManualStop();
  }
}

function initJoystick() {
  const zone = document.getElementById("joystick-zone");
  const knob = document.getElementById("joystick-knob");
  if (!zone || !knob) return;

  let activePtr = null;

  function updateFromPoint(clientX, clientY) {
    const rect = zone.getBoundingClientRect();
    const maxDist = Math.max(48, rect.width * 0.34);
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    let dx = clientX - cx;
    let dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > maxDist) {
      dx = (dx / dist) * maxDist;
      dy = (dy / dist) * maxDist;
    }
    knob.style.transform = `translate(${dx}px, ${dy}px)`;
    joyVector.x = Number((dx / maxDist).toFixed(3));
    joyVector.y = Number((-dy / maxDist).toFixed(3));
    joyVector.active = true;
    sendManualTick();
  }

  function resetKnob() {
    activePtr = null;
    knob.style.transform = "translate(0px, 0px)";
    joyVector.x = 0;
    joyVector.y = 0;
    joyVector.active = false;
    sendManualStop();
  }

  zone.addEventListener("pointerdown", (e) => {
    if (currentMode !== "MANUAL") return;
    unlockAudioContext();
    activePtr = e.pointerId;
    zone.setPointerCapture(e.pointerId);
    updateFromPoint(e.clientX, e.clientY);
  });
  zone.addEventListener("pointermove", (e) => {
    if (activePtr !== e.pointerId) return;
    updateFromPoint(e.clientX, e.clientY);
  });
  zone.addEventListener("pointerup", (e) => {
    if (activePtr === e.pointerId) resetKnob();
  });
  zone.addEventListener("pointercancel", (e) => {
    if (activePtr === e.pointerId) resetKnob();
  });
  zone.addEventListener("lostpointercapture", (e) => {
    if (activePtr === e.pointerId) resetKnob();
  });
}

function initDpad() {
  document.querySelectorAll(".dpad-btn").forEach((btn) => {
    const x = Number(btn.dataset.x || 0);
    const y = Number(btn.dataset.y || 0);
    let activePtr = null;
    const start = (e) => {
      e.preventDefault();
      if (currentMode !== "MANUAL") return;
      unlockAudioContext();
      activePtr = e.pointerId;
      try { btn.setPointerCapture(e.pointerId); } catch (_) {}
      btn.classList.add("pressed");
      dpadVector = { x, y, active: true };
      sendManualTick();
    };
    const end = (e) => {
      if (activePtr === null) return;
      if (e && typeof e.pointerId === "number" && e.pointerId !== activePtr) return;
      activePtr = null;
      btn.classList.remove("pressed");
      dpadVector = { x: 0, y: 0, active: false };
      sendManualStop();
    };
    btn.addEventListener("pointerdown", start);
    btn.addEventListener("pointerup", end);
    btn.addEventListener("pointercancel", end);
    btn.addEventListener("lostpointercapture", end);
  });
}

function initKeyboard() {
  const driveKeys = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
  window.addEventListener("keydown", (e) => {
    if (document.activeElement && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      pressedKeys.clear();
      setMode("STOP");
      return;
    }
    if (driveKeys.has(e.code) && currentMode === "MANUAL") {
      e.preventDefault();
      if (!pressedKeys.has(e.code)) {
        pressedKeys.add(e.code);
        sendManualTick();
      }
    }
  });
  window.addEventListener("keyup", (e) => {
    if (driveKeys.has(e.code)) {
      pressedKeys.delete(e.code);
      if (pressedKeys.size === 0) sendManualStop();
    }
  });
}

// Quick actions
async function toggleTargetLock() {
  try {
    const res = await apiPost("/api/target_lock", { lock: !targetLocked });
    targetLocked = Boolean(res.target_locked);
    updateLockButtons();
  } catch (err) {
    console.error("Target lock error:", err);
  }
}

function updateLockButtons() {
  const label = targetLocked ? "Зняти фіксацію" : "Зафіксувати оператора";
  ["btn-manual-lock", "btn-auto-lock", "btn-stop-lock"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = label;
    el.classList.toggle("active-lock", targetLocked);
  });
}

async function calibrateDistance125() {
  try {
    const res = await apiPost("/api/calibrate_distance", { distance_m: 1.25 });
    if (res.ok) {
      if (res.settings) populateSettingsForm(res.settings);
      showSettingsToast(res.message || `Нахил камери відкалібровано: ${res.camera_pitch_deg}°`);
    } else {
      alert(res.error || "Не вдалося відкалібрувати нахил камери");
    }
  } catch (err) {
    console.error("Calibration error:", err);
  }
}

async function startTurnCalibration() {
  if (!confirm("Поставте візок на рівну підлогу. Запустити пошук порогу розвороту (PWM 80→255)?")) return;
  try {
    const res = await apiPost("/api/calibrate_turn/start", {});
    if (res.ok && res.turn_calibration) renderTurnCalibrationUI(res.turn_calibration);
    else if (res.error) showSettingsToast(res.error);
  } catch (err) {
    console.error("Turn cal start error:", err);
  }
}

async function confirmTurnCalibration() {
  try {
    const res = await apiPost("/api/calibrate_turn/confirm", {});
    if (res.ok) {
      if (res.settings) populateSettingsForm(res.settings);
      if (res.turn_calibration) renderTurnCalibrationUI(res.turn_calibration);
      showSettingsToast(res.message || `Збережено turn_min_pwm = ${res.turn_min_pwm}`);
    }
  } catch (err) {
    console.error("Turn cal confirm error:", err);
  }
}

async function cancelTurnCalibration() {
  try {
    const res = await apiPost("/api/calibrate_turn/cancel", {});
    if (res.ok && res.turn_calibration) renderTurnCalibrationUI(res.turn_calibration);
  } catch (err) {
    console.error("Turn cal cancel error:", err);
  }
}

function renderTurnCalibrationUI(tc) {
  if (!tc) return;
  const st = document.getElementById("turn-cal-status");
  const bStart = document.getElementById("btn-turn-cal-start");
  const bConfirm = document.getElementById("btn-turn-cal-confirm");
  const bCancel = document.getElementById("btn-turn-cal-cancel");
  if (tc.active) {
    if (st) st.textContent = `Обертання: ${tc.pwm} PWM — натисніть «Рушив!», коли колеса зрушать`;
    if (bStart) bStart.classList.add("hidden");
    if (bConfirm) bConfirm.classList.remove("hidden");
    if (bCancel) bCancel.classList.remove("hidden");
  } else {
    if (st) st.textContent = tc.message || "Колеса на підлозі · PWM росте 80→255 кожні 0.4 с";
    if (bStart) bStart.classList.remove("hidden");
    if (bConfirm) bConfirm.classList.add("hidden");
    if (bCancel) bCancel.classList.add("hidden");
  }
}

async function reconnectEsp32() {
  try {
    const res = await apiPost("/api/uart/reconnect", {});
    showSettingsToast(res.connected ? `ESP32 підключено (${res.port})` : "ESP32 не знайдено — перевірте USB-кабель");
    fetchDiagnostics();
  } catch (err) {
    console.error("Reconnect error:", err);
  }
}

async function flashEsp32() {
  if (currentMode !== "STOP") {
    alert("Переведіть візок у режим STOP перед оновленням прошивки ESP32.");
    return;
  }
  if (!confirm("Оновити прошивку ESP32 через tools/flash_esp32.sh? Компіляція на Raspberry Pi триває кілька хвилин, результат буде в журналі діагностики.")) return;
  try {
    const res = await apiPost("/api/esp32/flash", {});
    showSettingsToast(res.ok ? (res.message || "Перепрошивка запущена") : (res.error || "Помилка"));
    fetchDiagnostics();
  } catch (err) {
    console.error("Flash ESP32 error:", err);
  }
}

async function poweroffRpi() {
  if (currentMode !== "STOP") {
    alert("Переведіть візок у режим STOP перед вимкненням Raspberry Pi.");
    return;
  }
  if (!confirm("Вимкнути Raspberry Pi (безпечно для SD-карти)?")) return;
  if (!confirm("Точно вимкнути живлення Raspberry Pi зараз?")) return;
  try {
    const res = await apiPost("/api/system/poweroff", {});
    showSettingsToast(res.ok ? (res.message || "Вимикається...") : (res.error || "Помилка вимкнення"));
  } catch (err) {
    console.error("Poweroff error:", err);
  }
}

async function toggleSensorBypass() {
  if (!sensorBypass) {
    if (!confirm("УВІМКНУТИ тестовий режим без ультразвукових датчиків? Ультразвуковий стоп буде вимкнено на 60 с. Використовувати ЛИШЕ на стенді!")) {
      return;
    }
  }
  try {
    const res = await apiPost("/api/sensor_bypass", { bypass: !sensorBypass });
    if (res.ok) {
      sensorBypass = Boolean(res.sensor_bypass);
      sensorBypassRemS = Number(res.sensor_bypass_remaining_s || 0);
      renderSensorBypassUI();
      showSettingsToast(sensorBypass ? "Тестовий режим увімкнено на 60 с — датчики ігноруються" : "Тестовий режим вимкнено — датчики знову зупиняють візок");
    } else if (res.error) {
      showSettingsToast(res.error);
    }
  } catch (err) {
    console.error("Bypass toggle error:", err);
  }
}

function renderSensorBypassUI() {
  const box = document.getElementById("bypass-box");
  const btn = document.getElementById("btn-sensor-bypass");
  const sub = document.getElementById("bypass-sub-text");
  if (box) box.classList.toggle("active", sensorBypass);
  if (btn) {
    btn.textContent = sensorBypass ? "Вимкнути" : "Увімкнути";
    btn.classList.toggle("danger", sensorBypass);
  }
  if (sub) {
    sub.textContent = sensorBypass
      ? `УВАГА: ультразвук ігнорується (автовимкнення через ${Math.ceil(sensorBypassRemS)} с)`
      : "Ультразвук ігнорується (автовимкнення через 60 с) — тільки для стенду";
  }
}

// Operator database
async function fetchOperators() {
  try {
    const res = await fetch("/api/operators");
    const data = await res.json();
    if (!data.ok) return;
    renderOperatorsList(data.operators || []);
    syncWhitelistCheckboxes(Boolean(data.whitelist_only), (data.operators || []).length);
    renderScanStatus(data.scan);
  } catch (_) {}
}

function syncWhitelistCheckboxes(enabled, count) {
  const q = document.getElementById("chk-whitelist-quick");
  const s = document.getElementById("chk-whitelist-sys");
  const lbl = document.getElementById("lbl-whitelist-quick");
  if (q) q.checked = enabled;
  if (s) s.checked = enabled;
  if (lbl) lbl.textContent = `Тільки скановані люди (${count})`;
}

async function toggleWhitelist(enabled) {
  try {
    const res = await apiPost("/api/operators/whitelist", { whitelist_only: Boolean(enabled) });
    if (res.ok) {
      fetchOperators();
    }
  } catch (err) {
    console.error("Whitelist toggle error:", err);
  }
}

async function startOperatorScan() {
  const nameInput = document.getElementById("op-scan-name");
  const calibChk = document.getElementById("op-scan-calib");
  const name = (nameInput ? nameInput.value : "").trim();
  if (!name) {
    alert("Введіть ім'я людини перед скануванням.");
    return;
  }
  try {
    const res = await apiPost("/api/operators/scan", {
      name,
      duration_s: 4.5,
      calibrate_125m: Boolean(calibChk && calibChk.checked),
    });
    if (res.ok) {
      renderScanStatus(res.scan);
      if (nameInput) nameInput.value = "";
    } else {
      alert(res.error || "Помилка запуску сканування");
    }
  } catch (err) {
    console.error("Scan error:", err);
  }
}

async function cancelOperatorScan() {
  try {
    const res = await apiPost("/api/operators/cancel", {});
    if (res.ok && res.scan) {
      renderScanStatus(res.scan);
      showSettingsToast("Сканування скасовано");
    }
  } catch (err) {
    console.error("Cancel scan error:", err);
  }
}

async function deleteOperator(opId) {
  try {
    const res = await fetch(`/api/operators/${encodeURIComponent(opId)}`, { method: "DELETE" });
    const data = await res.json();
    if (data.ok) {
      renderOperatorsList(data.operators || []);
      fetchOperators();
    }
  } catch (err) {
    console.error("Delete operator error:", err);
  }
}

function isSafeThumbDataUrl(src) {
  return typeof src === "string" && /^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(src);
}

function renderOperatorsList(ops) {
  const sig = JSON.stringify(ops.map((o) => [o.id, o.name, o.views_count]));
  if (sig === lastOperatorListSig) return;
  lastOperatorListSig = sig;

  const container = document.getElementById("operators-list");
  if (!container) return;
  container.replaceChildren();
  if (!ops.length) {
    const note = document.createElement("div");
    note.className = "empty-note";
    note.textContent = "Поки немає сканованих людей — введіть ім'я та натисніть «Сканувати».";
    container.appendChild(note);
    return;
  }
  ops.forEach((op) => {
    const card = document.createElement("div");
    card.className = "op-item-card";

    const thumbsWrap = document.createElement("div");
    thumbsWrap.className = "op-thumbs";
    (op.thumbnails || []).forEach((src) => {
      if (!isSafeThumbDataUrl(src)) return;
      const img = document.createElement("img");
      img.src = src;
      img.alt = "";
      thumbsWrap.appendChild(img);
    });

    const meta = document.createElement("div");
    meta.className = "op-item-meta";
    const nameSpan = document.createElement("span");
    nameSpan.className = "op-item-name";
    nameSpan.textContent = op.name || "Оператор";
    const subSpan = document.createElement("span");
    subSpan.className = "op-item-sub";
    subSpan.textContent = `${op.views_count || 0} ракурсів · ${op.created_at || ""}`;
    meta.append(nameSpan, subSpan);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-ghost-sm";
    delBtn.textContent = "Видалити";
    delBtn.addEventListener("click", () => deleteOperator(String(op.id || "")));

    card.append(thumbsWrap, meta, delBtn);
    container.appendChild(card);
  });
}

function renderScanStatus(scan) {
  const wrap = document.getElementById("scan-progress-wrap");
  const fill = document.getElementById("scan-progress-fill");
  const txt = document.getElementById("scan-progress-text");
  const banner = document.getElementById("hud-scan-banner");
  const btn = document.getElementById("btn-op-scan");
  if (!scan) return;

  if (scan.active) {
    wasScanActive = true;
    if (wrap) wrap.classList.remove("hidden");
    if (fill) fill.style.width = `${Math.round((scan.progress || 0) * 100)}%`;
    const msg = `Сканування «${scan.name}»: ${scan.remaining_s} с · ракурсів ${scan.views_captured}/${scan.max_views}`;
    if (txt) txt.textContent = msg;
    if (banner) {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
    if (btn) btn.disabled = true;
  } else {
    if (wasScanActive) {
      wasScanActive = false;
      if (scan.message) showSettingsToast(scan.message);
      fetchOperators();
    }
    if (wrap) wrap.classList.add("hidden");
    if (banner) banner.classList.add("hidden");
    if (btn) btn.disabled = false;
  }
}

// Settings and quick tuning
function populateSettingsForm(settings) {
  if (!settings) return;
  if (typeof settings.distance_calib_k === "number" && settings.distance_calib_k > 0) {
    currentCalibK = settings.distance_calib_k;
  }
  document.querySelectorAll("[data-key]").forEach((el) => {
    const key = el.dataset.key;
    if (!(key in settings)) return;
    if (el.type === "checkbox") {
      el.checked = Boolean(settings[key]);
    } else if (document.activeElement !== el) {
      el.value = settings[key];
    }
  });
  syncQuickTuneFromSettings(settings);
}

function setQuickBadge(text, cls = "ok") {
  const badge = document.getElementById("qt-save-badge");
  if (!badge) return;
  badge.textContent = text;
  badge.className = `pill-badge ${cls}`;
}

function updateQuickTuneReadouts() {
  const fwdEl = document.getElementById("qt-speed-fwd");
  const steerEl = document.getElementById("qt-steer-max");
  const distEl = document.getElementById("qt-follow-dist");
  const stopEl = document.getElementById("qt-obs-stop");
  const slowEl = document.getElementById("qt-obs-slow");
  const dbEl = document.getElementById("qt-steer-db");

  if (fwdEl) {
    const v = Number(fwdEl.value);
    const el = document.getElementById("qt-val-fwd");
    if (el) el.textContent = `${Math.round((v / 255) * 100)}% (${v})`;
  }
  if (steerEl) {
    const v = Number(steerEl.value);
    const el = document.getElementById("qt-val-steer");
    if (el) el.textContent = `${Math.round((v / 255) * 100)}% (${v})`;
  }
  if (distEl) {
    const m = Number(distEl.value);
    const el = document.getElementById("qt-val-dist");
    if (el) el.textContent = `${m.toFixed(2)} м`;
  }
  if (stopEl) {
    const cm = Number(stopEl.value);
    const el = document.getElementById("qt-val-stop");
    if (el) el.textContent = `${cm} см`;
  }
  if (slowEl) {
    const cm = Number(slowEl.value);
    const el = document.getElementById("qt-val-slow");
    if (el) el.textContent = `${cm} см`;
  }
  if (dbEl) {
    const deg = Number(dbEl.value);
    const el = document.getElementById("qt-val-db");
    if (el) el.textContent = `${deg.toFixed(1)}°`;
  }
}

function syncQuickTuneFromSettings(settings) {
  if (!settings) return;
  const setVal = (id, val) => {
    const el = document.getElementById(id);
    if (el && document.activeElement !== el && val !== undefined) {
      el.value = val;
    }
  };
  setVal("qt-speed-fwd", settings.speed_max_forward_pwm);
  setVal("qt-steer-max", settings.turn_max_pwm);
  setVal("qt-obs-stop", settings.obstacle_stop_cm);
  setVal("qt-obs-slow", settings.obstacle_slow_cm);
  setVal("qt-steer-db", settings.steer_deadband_deg);
  if (settings.follow_distance_m !== undefined) {
    const distM = Math.max(0.8, Math.min(2.5, Number(settings.follow_distance_m)));
    setVal("qt-follow-dist", (Math.round(distM * 20) / 20).toFixed(2));
  }
  updateQuickTuneReadouts();
}

function queueQuickSettingsPatch(patch) {
  Object.assign(quickTunePending, patch);
  Object.entries(patch).forEach(([k, v]) => {
    const inp = document.querySelector(`[data-key="${k}"]`);
    if (inp && document.activeElement !== inp) inp.value = v;
  });
  setQuickBadge("Збереження...", "warn");
  if (quickTuneTimer) clearTimeout(quickTuneTimer);
  quickTuneTimer = setTimeout(async () => {
    const toSend = { ...quickTunePending };
    quickTunePending = {};
    try {
      const res = await apiPost("/api/settings", toSend);
      if (res.ok) {
        if (res.settings) populateSettingsForm(res.settings);
        setQuickBadge("Збережено ✓", "ok");
      } else {
        setQuickBadge("Помилка", "err");
      }
    } catch (_) {
      setQuickBadge("Немає зв'язку", "err");
    }
  }, 160);
}

function applyQuickSetting(key, val) {
  const idMap = {
    speed_max_forward_pwm: "qt-speed-fwd",
    turn_max_pwm: "qt-steer-max",
    obstacle_stop_cm: "qt-obs-stop",
    obstacle_slow_cm: "qt-obs-slow",
    steer_deadband_deg: "qt-steer-db",
  };
  const el = document.getElementById(idMap[key]);
  if (el) el.value = val;
  const patch = { [key]: val };
  updateQuickTuneReadouts();
  queueQuickSettingsPatch(patch);
}

function applyQuickFollowDist(meters) {
  const m = Math.max(0.8, Math.min(2.5, Number(meters)));
  const el = document.getElementById("qt-follow-dist");
  if (el) el.value = m.toFixed(2);
  updateQuickTuneReadouts();
  queueQuickSettingsPatch({ follow_distance_m: Number(m.toFixed(2)) });
}

function initQuickTuneSliders() {
  const bindNum = (id, key, extraFn = null) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("input", () => {
      updateQuickTuneReadouts();
      const val = Number(el.value);
      const patch = { [key]: val };
      if (extraFn) extraFn(patch, val);
      queueQuickSettingsPatch(patch);
    });
  };
  bindNum("qt-speed-fwd", "speed_max_forward_pwm");
  bindNum("qt-steer-max", "turn_max_pwm");
  bindNum("qt-obs-stop", "obstacle_stop_cm");
  bindNum("qt-obs-slow", "obstacle_slow_cm");
  bindNum("qt-steer-db", "steer_deadband_deg");

  const distEl = document.getElementById("qt-follow-dist");
  if (distEl) {
    distEl.addEventListener("input", () => {
      const m = Number(distEl.value);
      updateQuickTuneReadouts();
      queueQuickSettingsPatch({ follow_distance_m: Number(m.toFixed(2)) });
    });
  }
}

function collectSettingsForm() {
  const payload = {};
  document.querySelectorAll("[data-key]").forEach((el) => {
    const key = el.dataset.key;
    if (el.type === "checkbox") {
      payload[key] = Boolean(el.checked);
    } else {
      const val = el.value.replace(",", ".");
      if (val !== "") payload[key] = Number(val);
    }
  });
  return payload;
}

async function saveSettings() {
  try {
    const payload = collectSettingsForm();
    const res = await apiPost("/api/settings", payload);
    if (res.ok) {
      populateSettingsForm(res.settings);
      showSettingsToast(`Збережено ${res.updated_count} параметрів у settings.json`);
    } else {
      showSettingsToast("Помилка: " + (res.errors || []).join(", "));
    }
  } catch (err) {
    console.error("Save settings error:", err);
  }
}

async function resetSettings() {
  if (!confirm("Скинути всі параметри до заводських значень?")) return;
  try {
    const res = await apiPost("/api/settings/reset", {});
    if (res.ok) {
      populateSettingsForm(res.settings);
      showSettingsToast("Усі параметри скинуто до стандартних.");
    }
  } catch (err) {
    console.error("Reset settings error:", err);
  }
}

function showSettingsToast(msg) {
  const el = document.getElementById("settings-toast");
  if (!el) return;
  el.textContent = msg;
  setTimeout(() => {
    if (el.textContent === msg) el.textContent = "";
  }, 4500);
}

// Diagnostics
async function fetchDiagnostics() {
  try {
    const res = await fetch("/api/logs");
    const data = await res.json();
    const stagesEl = document.getElementById("diag-stages");
    if (stagesEl && Array.isArray(data.stages)) {
      stagesEl.innerHTML = data.stages
        .map(
          (st) => `
          <div class="diag-stage-row">
            <span class="diag-dot ${escapeHtml(st.status)}"></span>
            <span class="diag-name">${escapeHtml(st.name)}</span>
            <span class="diag-detail">${escapeHtml(st.detail)}</span>
          </div>`
        )
        .join("");
    }
    const consoleEl = document.getElementById("diag-console");
    if (consoleEl && Array.isArray(data.logs)) {
      diagLogsText = data.logs
        .map((l) => `[${l.ts}] [${l.level}] ${l.logger}: ${l.msg}`)
        .join("\n");
      const atBottom = consoleEl.scrollTop + consoleEl.clientHeight >= consoleEl.scrollHeight - 24;
      consoleEl.textContent = diagLogsText || "Журнал подій порожній.";
      if (atBottom) consoleEl.scrollTop = consoleEl.scrollHeight;
    }
  } catch (_) {}
}

function copyDiagLog() {
  if (!diagLogsText) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(diagLogsText).then(
      () => showSettingsToast("Лог скопійовано у буфер обміну."),
      () => fallbackCopyText(diagLogsText)
    );
  } else {
    fallbackCopyText(diagLogsText);
  }
}

function fallbackCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    if (document.execCommand("copy")) {
      showSettingsToast("Лог скопійовано у буфер обміну.");
    }
  } catch (_) {}
  document.body.removeChild(ta);
}

async function clearDiagLog() {
  await apiPost("/api/logs/clear", {});
  fetchDiagnostics();
}

async function fetchNetworkInfo() {
  try {
    const res = await fetch("/api/network");
    const data = await res.json();
    if (!data.ok) return;
    const modeEl = document.getElementById("net-mode-label");
    const urlEl = document.getElementById("net-primary-url");
    const altEl = document.getElementById("net-alt-urls");
    const canvas = document.getElementById("network-qr-canvas");
    const modeLabel =
      data.mode === "ap"
        ? "Точка доступу (CART-AP · 192.168.4.1)"
        : data.mode === "wifi"
        ? `Домашній Wi-Fi (${data.active_connection || "wlan0"})`
        : "Локальна мережа";
    if (modeEl) modeEl.textContent = `Режим: ${modeLabel}`;
    const qrTarget = data.primary_url || window.location.origin + "/";
    if (urlEl) urlEl.textContent = qrTarget;
    if (altEl) altEl.textContent = `Єдина адреса: ${data.mdns_url || "http://cart.local/"} · AP: ${data.ap_url || "http://192.168.4.1/"}`;
    const sel = document.getElementById("net-profile-select");
    if (sel && Array.isArray(data.profiles)) {
      const prev = sel.value;
      sel.replaceChildren();
      data.profiles.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = `${p.name} (p=${p.priority})${p.active ? " ✓" : ""}`;
        sel.appendChild(opt);
      });
      if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
    }
    if (canvas && typeof window.renderQrCanvas === "function") {
      window.renderQrCanvas(canvas, qrTarget, 4);
    }
  } catch (_) {}
}

async function switchNetworkProfile(profileName) {
  if (currentMode !== "STOP") {
    alert("Переведіть візок у режим STOP перед перемиканням мережі.");
    return;
  }
  if (!profileName) return;
  const label = profileName === "cartap" ? "точку доступу CART-AP (192.168.4.1)" : `Wi-Fi «${profileName}»`;
  if (!confirm(`Перемкнути візок на ${label}? Поточне з'єднання розірветься.`)) return;
  try {
    const res = await apiPost("/api/network/switch", { profile: profileName });
    showSettingsToast(res.ok ? (res.message || "Перемикання запущено...") : (res.error || "Помилка перемикання"));
  } catch (err) {
    console.error("Network switch error:", err);
  }
}

function switchSelectedNetwork() {
  const sel = document.getElementById("net-profile-select");
  if (sel && sel.value) switchNetworkProfile(sel.value);
}

function setOfflineBanner(offline) {
  const el = document.getElementById("offline-banner");
  if (el) el.classList.toggle("hidden", !offline);
}

// Telemetry polling
function setBiBar(fillId, pwm) {
  const fill = document.getElementById(fillId);
  if (!fill) return;
  const pct = Math.min(100, Math.round((Math.abs(pwm) / 255) * 100));
  const half = pct / 2;
  if (pwm >= 0) {
    fill.classList.remove("rev");
    fill.style.left = "50%";
    fill.style.width = `${half}%`;
  } else {
    fill.classList.add("rev");
    fill.style.left = `${50 - half}%`;
    fill.style.width = `${half}%`;
  }
}

function updateRadarCell(valId, barId, boxId, cm, stopCm) {
  const valEl = document.getElementById(valId);
  const barEl = document.getElementById(barId);
  const boxEl = document.getElementById(boxId);
  if (valEl) valEl.innerHTML = `${Math.round(cm)}<span class="unit"> см</span>`;
  const pct = Math.max(4, Math.min(100, Math.round((cm / 400) * 100)));
  const danger = cm <= stopCm;
  const warn = !danger && cm < stopCm * 2;
  if (barEl) {
    barEl.style.width = `${pct}%`;
    barEl.className = "rad-fill" + (danger ? " danger" : warn ? " warn" : "");
  }
  if (boxEl) {
    boxEl.classList.toggle("danger", danger);
    boxEl.classList.toggle("warn", warn);
  }
}

function formatHeaderSubtitle(data) {
  const mode = data.mode;
  const reason = (data.motors && data.motors.status_reason) || "";
  if (mode === "STOP") return "Зупинено";
  if (mode === "MANUAL") {
    if (reason.includes("BLOCKED_FRONT")) return "Ручний — стоп перешкода спереду";
    if (reason.includes("BLOCKED_REAR")) return "Ручний — стоп перешкода ззаду";
    if (reason.includes("SLOW_FRONT")) return "Ручний — сповільнення (перешкода спереду)";
    if (reason.includes("SLOW_REAR")) return "Ручний — сповільнення (перешкода ззаду)";
    return reason === "MANUAL_DRIVING" || reason === "MANUAL_BYPASS_DRIVING"
      ? "Ручний режим — рух"
      : "Ручний режим — очікування";
  }
  if (reason.includes("PASS_CORNER")) return "Авто — обхід кута";
  if (reason.includes("SEARCH_LOOK_BLOCKED")) return "Авто — пошук: поворот заблоковано перешкодою";
  if (reason.includes("PIVOT_BLOCKED")) return "Авто — розворот заблоковано перешкодою";
  if (reason.includes("DISTANCE_CONFLICT")) return "Авто — датчик і камера не збігаються, стою";
  if (reason.includes("REACQUIRE_CONFIRM")) return "Авто — оператора знайдено, перевіряю";
  if (reason.includes("SEARCH_PIVOT") || reason.includes("SEARCH_LOOK")) return "Авто — пошук оператора";
  if (reason.includes("PIVOT_TO_TARGET") || reason.includes("TURNING_TO_TARGET")) return "Авто — розворот на оператора";
  if (reason.includes("OBSTACLE_SLOWDOWN")) return "Авто — сповільнення перед перешкодою";
  if (reason.includes("OBSTACLE")) return "Авто — перешкода (стоп)";
  if (reason.includes("PIVOT_SETTLE")) return "Авто — перевірка напрямку";
  if (reason.includes("PIVOT_STALLED")) return "Авто — колеса не повертають візок (навантаження або акумулятор)";
  if (reason.includes("DISTANCE_UNKNOWN")) return "Авто — відстань невідома, без руху вперед";
  if (reason.includes("CAMERA_FAULT")) return "Авто — камера недоступна, рух заблоковано";
  if (reason.includes("CONTROL_LOOP_ERROR")) return "Помилка керування — зупинено, дивіться журнал";
  if (reason.includes("TARGET_DIST_OK") || reason.includes("HOLDING_DISTANCE")) return "Авто — утримання дистанції";
  if (reason.includes("TOO_CLOSE_BACKING_OFF")) return "Авто — оператор близько, від'їжджаю";
  if (reason.includes("TOO_CLOSE")) return "Авто — оператор близько, стою";
  if (reason.includes("POSTURE_HOLD")) return "Авто — оператор присів, стою";
  if (reason.includes("OCCLUSION_HOLD")) return "Авто — ціль перекрита, чекаю";
  if (reason.includes("FOLLOWING")) return "Авто — супровід оператора";
  if (reason.includes("TTC")) return "Авто — екстрене гальмування (TTC)";
  return reason === "TARGET_LOST" || reason === "" ? "Ціль втрачено — зупинка" : `Авто — ${reason}`;
}

async function pollTelemetry() {
  if (document.hidden || telemetryInFlight) return;
  telemetryInFlight = true;
  try {
    const res = await fetch("/api/telemetry");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    telemetryFailCount = 0;
    setOfflineBanner(false);

    currentMode = d.mode || "STOP";
    renderModeUI(currentMode);

    sensorBypass = Boolean(d.sensor_bypass);
    sensorBypassRemS = Number(d.sensor_bypass_remaining_s || 0);
    renderSensorBypassUI();

    videoEco = Boolean(d.video_eco);
    const ecoBtn = document.getElementById("btn-video-eco");
    if (ecoBtn) ecoBtn.classList.toggle("active", videoEco);

    const s = d.sensors || {};
    const v = d.vision || {};
    const m = d.motors || {};
    const t = d.thermal || {};
    const ops = d.operators || {};

    targetLocked = Boolean(v.target_locked);
    updateLockButtons();

    // Header
    document.getElementById("header-subtitle").textContent = formatHeaderSubtitle(d);
    const espBadge = document.getElementById("badge-esp");
    const hDot = document.getElementById("header-dot");
    if (s.esp_state === "ESP_DISCONNECTED" || (!s.uart_connected && !s.simulation)) {
      espBadge.textContent = "ESP32 відключено";
      espBadge.className = "pill-badge err";
      hDot.className = "status-dot err";
    } else if (s.rx_stale || String(s.esp_state).includes("TIMEOUT") || String(s.esp_state).includes("ERR")) {
      espBadge.textContent = "ESP ERR";
      espBadge.className = "pill-badge err";
      hDot.className = "status-dot err";
    } else if (s.sensor_bypass) {
      espBadge.textContent = "BYPASS";
      espBadge.className = "pill-badge warn";
      hDot.className = "status-dot warn";
    } else if (s.uart_connected) {
      espBadge.textContent = "ESP OK";
      espBadge.className = "pill-badge ok";
      hDot.className = "status-dot ok";
    } else {
      espBadge.textContent = "ESP SIM";
      espBadge.className = "pill-badge warn";
      hDot.className = "status-dot ok";
    }

    const cpuBadge = document.getElementById("badge-cpu");
    const temp = Number(t.cpu_temp_c || 0);
    cpuBadge.textContent = `${Math.round(temp)}°C`;
    cpuBadge.className = "pill-badge " + (t.undervoltage || temp >= 78 ? "err" : temp >= 68 ? "warn" : "ok");

    // Video overlays
    const fpsEl = document.getElementById("hud-fps-pill");
    if (fpsEl) fpsEl.textContent = `${Math.round(Number(d.fps || 0))} FPS`;
    const formatDistMeta = (vis) => {
      const src = vis.distance_source && vis.distance_source !== "NONE" ? vis.distance_source : "";
      const conf = vis.distance_confidence !== undefined ? `${Math.round(Number(vis.distance_confidence) * 100)}%` : "";
      return [src, conf].filter(Boolean).join(" ");
    };
    const tgtPill = document.getElementById("hud-target-pill");
    if (tgtPill) {
      if (v.detected) {
        const who = v.operator_name ? `Оператор: ${v.operator_name}` : "Людина в кадрі";
        const meta = formatDistMeta(v);
        tgtPill.textContent = `${who} · ${Number(v.distance_m).toFixed(2)} м` + (meta ? ` (${meta})` : "");
      } else if (v.occluded) {
        tgtPill.textContent = "Утримання цілі (перекриття)...";
      } else {
        tgtPill.textContent = "Ціль не в кадрі";
      }
    }

    // 4-Sensor strip
    const stopCm = Number(s.obstacle_stop_cm || 35);
    const d1 = Number(s.d1_front ?? s.d1_front_left ?? 0);
    const d2 = Number(s.d2_rear ?? s.d2_front_right ?? 0);
    const d3 = Number(s.d3_left ?? 0);
    const d4 = Number(s.d4_right ?? 0);
    [
      ["strip-d3", "strip-cell-d3", d3],
      ["strip-d1", "strip-cell-d1", d1],
      ["strip-d2", "strip-cell-d2", d2],
      ["strip-d4", "strip-cell-d4", d4],
    ].forEach(([valId, cellId, cm]) => {
      const el = document.getElementById(valId);
      const cell = document.getElementById(cellId);
      if (el) el.textContent = cm;
      if (cell) {
        cell.classList.toggle("danger", !sensorBypass && cm <= stopCm);
        cell.classList.toggle("warn", !sensorBypass && cm > stopCm && cm < stopCm * 2);
      }
    });

    // Motor readouts
    const lPwm = Number(m.left_pwm || 0);
    const rPwm = Number(m.right_pwm || 0);
    const lPct = Math.round((lPwm / 255) * 100);
    const rPct = Math.round((rPwm / 255) * 100);

    document.getElementById("manual-pwm-readout").textContent = `Л ${lPct}% / П ${rPct}%`;
    document.getElementById("auto-l-pct").textContent = `${lPct}%`;
    document.getElementById("auto-r-pct").textContent = `${rPct}%`;
    setBiBar("auto-l-fill", lPwm);
    setBiBar("auto-r-fill", rPwm);

    // AUTO operator card
    const opTitle = document.getElementById("auto-op-title");
    const opSub = document.getElementById("auto-op-sub");
    const opDist = document.getElementById("auto-op-dist");
    const opAvatar = document.getElementById("auto-op-avatar");
    if (v.detected) {
      const meta = formatDistMeta(v);
      opTitle.textContent = v.operator_name || "Людина в кадрі";
      opSub.textContent = formatHeaderSubtitle(d);
      opDist.textContent = `${Number(v.distance_m).toFixed(2)} м` + (meta ? ` · ${meta}` : "");
    } else {
      opTitle.textContent = "Очікування цілі";
      opSub.textContent = formatHeaderSubtitle(d);
      opDist.textContent = "-- м";
    }
    if (v.operator_thumb && isSafeThumbDataUrl(v.operator_thumb)) {
      if (!opAvatar.dataset.thumb || opAvatar.dataset.thumb !== v.operator_thumb) {
        opAvatar.dataset.thumb = v.operator_thumb;
        const img = document.createElement("img");
        img.src = v.operator_thumb;
        img.alt = "";
        opAvatar.replaceChildren(img);
      }
    } else if (opAvatar.dataset.thumb) {
      opAvatar.dataset.thumb = "";
      opAvatar.innerHTML = `<svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="8" r="4"/><path d="M5 20c0-3.8 3.1-6 7-6s7 2.2 7 6"/></svg>`;
    }

    syncWhitelistCheckboxes(Boolean(ops.whitelist_only), Number(ops.count || 0));
    if (ops.scan) renderScanStatus(ops.scan);
    if (d.turn_calibration) renderTurnCalibrationUI(d.turn_calibration);

    // Sensors tab
    const fwBadge = document.getElementById("esp-fw-sync-badge");
    if (fwBadge) {
      if (s.simulation) {
        fwBadge.textContent = "Симуляція ESP32";
      } else if (s.uart_connected && !s.fw_version && s.cfg_sync_status === "UNSUPPORTED") {
        fwBadge.textContent = "Стара прошивка: пороги з UI не діють на ESP32";
      } else if (s.uart_connected && s.cfg_synced && s.fw_version) {
        fwBadge.textContent = `ESP32 v${s.fw_version} · поріг ${s.esp_cfg_stop_cm ?? stopCm} см ✓`;
      } else if (s.uart_connected && s.fw_version) {
        fwBadge.textContent = `ESP32 v${s.fw_version} · ⚠ не підтверджено`;
      } else if (!s.uart_connected) {
        fwBadge.textContent = "ESP32 не підключено";
      } else {
        fwBadge.textContent = "Синхронізація ESP32...";
      }
    }

    const radEsp = document.getElementById("radar-esp-badge");
    if (radEsp) {
      radEsp.textContent = `ESP32: ${s.esp_state || "OK"}`;
      radEsp.className = "pill-badge " + (String(s.esp_state).includes("OBSTACLE") || String(s.esp_state).includes("ERR") ? "err" : "ok");
    }
    updateRadarCell("rad-d1-val", "rad-d1-bar", "rad-box-d1", d1, stopCm);
    updateRadarCell("rad-d2-val", "rad-d2-bar", "rad-box-d2", d2, stopCm);
    updateRadarCell("rad-d3-val", "rad-d3-bar", "rad-box-d3", d3, stopCm);
    updateRadarCell("rad-d4-val", "rad-d4-bar", "rad-box-d4", d4, stopCm);

    document.getElementById("telem-track-badge").textContent = v.detected ? "Супровід" : "Пошук";
    document.getElementById("t-left-val").textContent = `${lPwm} (${lPct}%)`;
    document.getElementById("t-right-val").textContent = `${rPwm} (${rPct}%)`;
    setBiBar("t-left-bar", lPwm);
    setBiBar("t-right-bar", rPwm);
    const distMeta = v.detected ? formatDistMeta(v) : "";
    document.getElementById("t-dist").textContent = v.detected
      ? `${Number(v.distance_m).toFixed(2)} м` + (distMeta ? ` · ${distMeta}` : "")
      : "-- м";
    document.getElementById("t-bh").textContent = `${v.box_height || 0} px`;
    document.getElementById("t-cam-fps").textContent = `${Number(d.fps || 0).toFixed(1)} FPS · ${v.detector || "AI"}`;
    document.getElementById("t-cpu-pwr").textContent = `${temp.toFixed(1)}°C · ${t.undervoltage ? "5V LOW" : "5V OK"}`;
    document.getElementById("t-uart-pkt").textContent = s.last_tx || "<CMD,0,0>";
    document.getElementById("t-uart-cnt").textContent = `${s.tx_count || 0} / ${s.rx_count || 0}`;

    // Hydrate the settings form once on first load
    if (!settingsHydrated && d.settings) {
      populateSettingsForm(d.settings);
      settingsHydrated = true;
    }

    // Audio alert on obstacle stop or TARGET_LOST transitions
    const reasonStr = String(m.status_reason || "");
    const criticalKey = reasonStr.includes("OBSTACLE")
      ? "OBS"
      : reasonStr === "TARGET_LOST" && currentMode === "AUTO"
      ? "LOST"
      : "";
    if (criticalKey && criticalKey !== lastAlertState) {
      playBeep(criticalKey === "LOST" ? 660 : 440, criticalKey === "LOST" ? 0.25 : 0.18);
    }
    lastAlertState = criticalKey;
  } catch (_) {
    telemetryFailCount += 1;
    if (telemetryFailCount >= 3) {
      resetAllManualInputs(false);
      setOfflineBanner(true);
      const espBadge = document.getElementById("badge-esp");
      const hDot = document.getElementById("header-dot");
      const sub = document.getElementById("header-subtitle");
      if (espBadge) {
        espBadge.textContent = "OFFLINE";
        espBadge.className = "pill-badge err";
      }
      if (hDot) hDot.className = "status-dot err";
      if (sub) sub.textContent = "Немає зв'язку з Raspberry Pi";
    }
  } finally {
    telemetryInFlight = false;
  }
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

// Init
window.addEventListener("DOMContentLoaded", () => {
  initJoystick();
  initDpad();
  initKeyboard();
  initQuickTuneSliders();
  initVideoAutoReconnect();
  renderModeUI(currentMode);

  pollTelemetry();
  fetchOperators();
  fetchDiagnostics();
  fetchNetworkInfo();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  window.addEventListener("offline", () => setOfflineBanner(true));
  window.addEventListener("online", () => pollTelemetry());

  setInterval(pollTelemetry, 300);
  setInterval(() => {
    if (activeTab === "system") {
      fetchDiagnostics();
      fetchOperators();
    }
  }, 1500);
  manualSendTimer = setInterval(sendManualTick, 80);
});
