/**
 * Target Tracking Assistant Cart: ESP32 low-level slave firmware.
 *
 * Hardware:
 *   - MCU: ESP32 DevKit V1 (30-pin)
 *   - Motor drivers: 2x L298N (ZX-040), one per side
 *   - Motors: 4x JGY-370 12V 160 RPM worm gear motors (4WD differential drive)
 *   - Sensors: 4x HC-SR04 (Front D1, Rear D2, Left D3, Right D4)
 *   - Link to Raspberry Pi 4: USB UART @ 115200 baud (/dev/ttyUSB0)
 *
 * Protocol:
 *   - RX from RPi: <CMD,L_PWM,R_PWM>\n   or  <CMD,L_PWM,R_PWM,1>\n (bench sensor bypass)
 *   - TX to RPi:   <STAT,D1,D2,D3,D4,STATE>\n
 *     where D1=Front(cm), D2=Rear(cm), D3=Left(cm), D4=Right(cm),
 *     STATE = OK | OBSTACLE | WATCHDOG | STOP | SENSOR_ERR | BYPASS
 *
 * Behaviour:
 *   - Slew-rate limiter on the motor outputs (gentle ramp for the worm gearboxes)
 *   - Obstacle interlock: D1 < 35 cm blocks forward, D2 < 35 cm blocks reverse; released only
 *     after 3 consecutive real echoes beyond the release distance
 *   - A trigger without an echo is "unknown", not "clear": the last distance is kept, and 400 cm
 *     is reported only after 5 consecutive misses
 *   - 400 ms command watchdog: stops motors and clears bypass if the RPi goes silent
 *   - Builds on ESP32 Arduino Core v2.x and v3.x
 */

#include <Arduino.h>
#include <WiFi.h>
#include <driver/gpio.h>

// Pinout (ESP32 DevKit V1, 30-pin). Avoids strapping pins (GPIO 0, 2, 5, 12, 15) and UART0 (GPIO 1, 3).

// Left Side Motor Driver (L298N #1: Front-Left on OUT1/2, Rear-Left on OUT3/4)
constexpr uint8_t PIN_L_RPWM = 25;  // Forward PWM -> IN1 + IN3 (jumpered together)
constexpr uint8_t PIN_L_LPWM = 26;  // Reverse PWM -> IN2 + IN4 (jumpered together)
constexpr uint8_t PIN_L_EN   = 27;  // Enable -> ENA + ENB (remove stock jumpers, tie together)

// Right Side Motor Driver (L298N #2: Front-Right on OUT1/2, Rear-Right on OUT3/4)
constexpr uint8_t PIN_R_RPWM = 32;  // Forward PWM -> IN1 + IN3 (jumpered together)
constexpr uint8_t PIN_R_LPWM = 33;  // Reverse PWM -> IN2 + IN4 (jumpered together)
constexpr uint8_t PIN_R_EN   = 13;  // Enable -> ENA + ENB (remove stock jumpers, tie together)

// Ultrasonic sensors, all HC-SR04 powered from 5 V. ESP32 inputs are not 5 V tolerant,
// so each ECHO needs a resistor divider (e.g. 1k in series + 2k to GND) down to ~3.3 V.
//   0 = Front (D1)
//   1 = Rear  (D2)
//   2 = Left  (D3)
//   3 = Right (D4)
constexpr uint8_t NUM_SENSORS = 4;

constexpr uint8_t TRIG_PINS[NUM_SENSORS] = {16, 18, 19, 17};
constexpr uint8_t ECHO_PINS[NUM_SENSORS] = {34, 36, 39, 35}; // Input-only GPIOs

// Control, PWM and safety constants
constexpr const char* FW_VERSION        = "2.0.1";
constexpr uint32_t SERIAL_BAUD        = 115200;
constexpr uint32_t PWM_FREQ_HZ        = 2000;  // 2 kHz PWM; keeps L298N switching losses (heating) low
constexpr uint8_t  PWM_RESOLUTION     = 8;     // 8-bit: 0..255
constexpr int16_t  MAX_PWM            = 255;

// Control loop timing
constexpr uint32_t CONTROL_LOOP_MS    = 10;    // 100 Hz internal motor update loop

// Runtime-configurable safety & ramp thresholds (updated via <CFG,...>, clamped to safe bounds)
uint16_t cfgStopCm     = 35;    // 10..80 cm: hard stop forward (D1) & reverse (D2)
uint16_t cfgReleaseCm  = 42;    // stop+3..120 cm: hysteresis release (+7 cm default)
int16_t  cfgMinPwm     = 35;    // 0..120: deadzone threshold for 4x JGY-370 via L298N
float    cfgAccelStep  = 6.0f;  // 1..60 PWM / 10ms tick (~0.42s 0->255)
float    cfgDecelStep  = 39.0f; // 1..60 PWM / 10ms tick (~70 ms); the RPi shapes the slowdown itself
float    cfgEstopStep  = 45.0f; // 1..60 PWM / 10ms tick (deceleration ONLY)
uint32_t cfgWatchdogMs = 400;   // 200..1000 ms: stop motors if RPi goes silent

// Hardware motor polarity inversion (applied AFTER front/rear obstacle interlock!).
// Matches current 4WD L298N chassis wiring so UART <CMD,+L,+R> ALWAYS means physical forward
// and <CMD,-L,-R> ALWAYS means physical reverse (keeping D1 front / D2 rear interlocks aligned).
// Keep invert_left_motor / invert_right_motor OFF on RPi to avoid double inversion!
constexpr bool INVERT_LEFT_MOTOR  = true;
constexpr bool INVERT_RIGHT_MOTOR = true;

// Static timing & sensor constants
constexpr uint16_t OBSTACLE_CONFIRM_MARGIN_CM = 6; // Confirm leg hit if 25ms re-ping <= stop+6 cm
constexpr uint16_t MAX_DISTANCE_CM    = 400;   // Sensor cap when no echo returned
constexpr uint32_t PULSE_TIMEOUT_US   = 18000; // ~300 cm max wait (18 ms) to keep loop fast
constexpr uint32_t SENSOR_INTERVAL_MS = 25;    // Read one ultrasonic sensor every 25 ms
constexpr uint32_t TELEMETRY_PERIOD_MS = 50;   // Send <STAT,...> at 20 Hz
constexpr uint8_t  SENSOR_FAULT_MISSES = 8;    // Consecutive triggers with no ECHO rising edge -> fault
constexpr uint8_t  CLEAR_AFTER_MISSES  = 5;    // Misses in a row (~0.5 s) before a reading becomes "clear" (400 cm)
constexpr uint8_t  RELEASE_CONFIRM_ECHOES = 3; // Real echoes >= release distance needed to unlatch the interlock

// Orthogonal trigger order: Front(0) -> Left(2) -> Rear(1) -> Right(3)
constexpr uint8_t  SENSOR_ORDER[NUM_SENSORS] = {0, 2, 1, 3};

// LEDC Channel definitions (for ESP32 Core v2.x compatibility)
constexpr uint8_t CH_L_RPWM = 0;
constexpr uint8_t CH_L_LPWM = 1;
constexpr uint8_t CH_R_RPWM = 2;
constexpr uint8_t CH_R_LPWM = 3;

// Global state
int16_t  targetLeftPWM     = 0;
int16_t  targetRightPWM    = 0;
float    currentLeftPWM    = 0.0f;
float    currentRightPWM   = 0.0f;

uint16_t distancesCm[NUM_SENSORS] = {200, 200, 200, 200};
uint8_t  currentSensorIdx  = 0;
uint8_t  orderPos          = 0;
uint8_t  confirmHits[NUM_SENSORS]     = {0, 0, 0, 0};
uint8_t  missedRiseCount[NUM_SENSORS] = {0, 0, 0, 0};
uint8_t  missedEchoCount[NUM_SENSORS] = {0, 0, 0, 0}; // Consecutive triggers without a usable echo
uint8_t  clearEchoCount[NUM_SENSORS]  = {0, 0, 0, 0}; // Consecutive real echoes >= release distance
bool     priorityRePing    = false;
bool     sensorFault       = false;

uint32_t lastCmdTimeMs     = 0;
uint32_t lastControlTimeMs = 0;
uint32_t lastSensorTimeMs  = 0;
uint32_t lastTelemTimeMs   = 0;

bool     hasReceivedCmd    = false;
bool     watchdogTripped   = true;
bool     obstacleBlocked   = false;
bool     frontLatched      = false;
bool     rearLatched       = false;
bool     sensorBypass      = false;
uint16_t pendingHitCm[NUM_SENSORS] = {200, 200, 200, 200};

char     rxBuf[64];
uint8_t  rxIdx             = 0;
bool     rxInFrame         = false;

// PWM setup (LEDC API differs between ESP32 Core 2.x and 3.x)
void setupPWM() {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  ledcAttach(PIN_L_RPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcAttach(PIN_L_LPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcAttach(PIN_R_RPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcAttach(PIN_R_LPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
#else
  ledcSetup(CH_L_RPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcSetup(CH_L_LPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcSetup(CH_R_RPWM, PWM_FREQ_HZ, PWM_RESOLUTION);
  ledcSetup(CH_R_LPWM, PWM_FREQ_HZ, PWM_RESOLUTION);

  ledcAttachPin(PIN_L_RPWM, CH_L_RPWM);
  ledcAttachPin(PIN_L_LPWM, CH_L_LPWM);
  ledcAttachPin(PIN_R_RPWM, CH_R_RPWM);
  ledcAttachPin(PIN_R_LPWM, CH_R_LPWM);
#endif
}

void writePWMChannel(uint8_t pin, uint8_t channel, uint8_t duty) {
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
  (void)channel;
  ledcWrite(pin, duty);
#else
  (void)pin;
  ledcWrite(channel, duty);
#endif
}

// Motor driver control and slew-rate limiter
void setDriversEnabled(bool enabled) {
  digitalWrite(PIN_L_EN, enabled ? HIGH : LOW);
  digitalWrite(PIN_R_EN, enabled ? HIGH : LOW);
}

void applySingleMotorPWM(int16_t pwm, bool invertDir, uint8_t rpwmPin, uint8_t rpwmCh, uint8_t lpwmPin, uint8_t lpwmCh) {
  pwm = constrain(pwm, -MAX_PWM, MAX_PWM);
  if (invertDir) {
    pwm = -pwm;
  }

  if (abs(pwm) < cfgMinPwm) {
    writePWMChannel(rpwmPin, rpwmCh, 0);
    writePWMChannel(lpwmPin, lpwmCh, 0);
    return;
  }

  if (pwm > 0) {
    writePWMChannel(lpwmPin, lpwmCh, 0);
    writePWMChannel(rpwmPin, rpwmCh, static_cast<uint8_t>(pwm));
  } else {
    writePWMChannel(rpwmPin, rpwmCh, 0);
    writePWMChannel(lpwmPin, lpwmCh, static_cast<uint8_t>(-pwm));
  }
}

float slewStep(float currentVal, float targetVal, bool emergencyBrake) {
  float diff = targetVal - currentVal;
  if (fabs(diff) < 1.0f) {
    return targetVal;
  }

  // Apply fast estop ramp ONLY while decelerating (|target| < |current| or sign reversal);
  // acceleration always uses the normal gentle ramp.
  bool isDecel = (fabs(targetVal) < fabs(currentVal)) || (targetVal * currentVal < 0.0f);
  float maxStep = cfgAccelStep;
  if (isDecel) {
    maxStep = emergencyBrake ? cfgEstopStep : cfgDecelStep;
  }

  if (diff > maxStep) {
    return currentVal + maxStep;
  } else if (diff < -maxStep) {
    return currentVal - maxStep;
  }
  return targetVal;
}

// The interlock opens on evidence that the obstacle is gone: several real echoes beyond the release
// distance, or 400 cm after CLEAR_AFTER_MISSES misses in a row. One lost echo is not enough.
bool isClearConfirmed(uint8_t idx) {
  if (distancesCm[idx] < cfgReleaseCm) {
    return false;
  }
  return clearEchoCount[idx] >= RELEASE_CONFIRM_ECHOES || missedEchoCount[idx] >= CLEAR_AFTER_MISSES;
}

void updateMotors() {
  uint32_t now = millis();

  // Watchdog: stays tripped until the first valid RPi command arrives
  if (!hasReceivedCmd || (now - lastCmdTimeMs > cfgWatchdogMs)) {
    watchdogTripped = true;
    sensorBypass    = false;
    targetLeftPWM   = 0;
    targetRightPWM  = 0;
  } else {
    watchdogTripped = false;
  }

  // Front (D1 = index 0) and rear (D2 = index 1) interlocks, with hysteresis
  if (distancesCm[0] <= cfgStopCm) {
    frontLatched = true;
  } else if (isClearConfirmed(0)) {
    frontLatched = false;
  }
  if (distancesCm[1] <= cfgStopCm) {
    rearLatched = true;
  } else if (isClearConfirmed(1)) {
    rearLatched = false;
  }
  bool frontObstacle = frontLatched;
  bool rearObstacle  = rearLatched;
  bool frontFault    = (missedRiseCount[0] >= SENSOR_FAULT_MISSES);
  bool rearFault     = (missedRiseCount[1] >= SENSOR_FAULT_MISSES);

  int16_t effectiveLeftTarget  = targetLeftPWM;
  int16_t effectiveRightTarget = targetRightPWM;

  if (sensorBypass) {
    sensorFault     = false;
    obstacleBlocked = false;
    frontLatched    = false;
    rearLatched     = false;
  } else {
    sensorFault = frontFault || rearFault;
    bool blockedNow = false;

    // Front obstacle or front sensor fault -> block forward (+) wheel motion
    if (frontObstacle || frontFault) {
      if (frontObstacle) blockedNow = true;
      if (effectiveLeftTarget > 0)  effectiveLeftTarget  = 0;
      if (effectiveRightTarget > 0) effectiveRightTarget = 0;
    }

    // Rear obstacle or rear sensor fault -> block reverse (-) wheel motion
    if (rearObstacle || rearFault) {
      if (rearObstacle) blockedNow = true;
      if (effectiveLeftTarget < 0)  effectiveLeftTarget  = 0;
      if (effectiveRightTarget < 0) effectiveRightTarget = 0;
    }

    obstacleBlocked = blockedNow;
  }

  bool emergencyRamp = watchdogTripped || obstacleBlocked || sensorFault;

  currentLeftPWM  = slewStep(currentLeftPWM,  static_cast<float>(effectiveLeftTarget),  emergencyRamp);
  currentRightPWM = slewStep(currentRightPWM, static_cast<float>(effectiveRightTarget), emergencyRamp);

  int16_t outL = static_cast<int16_t>(roundf(currentLeftPWM));
  int16_t outR = static_cast<int16_t>(roundf(currentRightPWM));

  bool driversActive = !(watchdogTripped && abs(outL) < cfgMinPwm && abs(outR) < cfgMinPwm);
  setDriversEnabled(driversActive);
  applySingleMotorPWM(outL, INVERT_LEFT_MOTOR,  PIN_L_RPWM, CH_L_RPWM, PIN_L_LPWM, CH_L_LPWM);
  applySingleMotorPWM(outR, INVERT_RIGHT_MOTOR, PIN_R_RPWM, CH_R_RPWM, PIN_R_LPWM, CH_R_LPWM);
}

// Ultrasonic sensors: one sensor is triggered at a time, ECHO timing is done in GPIO interrupts
portMUX_TYPE      echoMux = portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t echoRiseUs[NUM_SENSORS]     = {0, 0, 0, 0};
volatile uint32_t echoDurationUs[NUM_SENSORS] = {0, 0, 0, 0};
volatile bool     echoReady[NUM_SENSORS]      = {false, false, false, false};
volatile bool     echoRisingSeen[NUM_SENSORS] = {false, false, false, false};
volatile bool     echoPulseActive[NUM_SENSORS]= {false, false, false, false};

void IRAM_ATTR onEchoChange(uint8_t idx) {
  portENTER_CRITICAL_ISR(&echoMux);
  if (gpio_get_level(static_cast<gpio_num_t>(ECHO_PINS[idx])) == 1) {
    echoRiseUs[idx] = micros();
    echoRisingSeen[idx] = true;
    echoPulseActive[idx] = true;
  } else if (echoPulseActive[idx]) {
    echoPulseActive[idx] = false;
    uint32_t dt = micros() - echoRiseUs[idx];
    if (dt < PULSE_TIMEOUT_US) {
      echoDurationUs[idx] = dt;
      echoReady[idx] = true;
    }
  }
  portEXIT_CRITICAL_ISR(&echoMux);
}

void IRAM_ATTR isrEcho0() { onEchoChange(0); }
void IRAM_ATTR isrEcho1() { onEchoChange(1); }
void IRAM_ATTR isrEcho2() { onEchoChange(2); }
void IRAM_ATTR isrEcho3() { onEchoChange(3); }

void updateNextSensor() {
  bool gotReady = false;
  bool gotRise = false;
  uint32_t dur = 0;

  portENTER_CRITICAL(&echoMux);
  gotReady = echoReady[currentSensorIdx];
  gotRise  = echoRisingSeen[currentSensorIdx];
  dur      = echoDurationUs[currentSensorIdx];
  echoReady[currentSensorIdx] = false;
  echoRisingSeen[currentSensorIdx] = false;
  portEXIT_CRITICAL(&echoMux);

  if (!gotRise) {
    if (missedRiseCount[currentSensorIdx] < 250) {
      missedRiseCount[currentSensorIdx]++;
    }
  } else {
    missedRiseCount[currentSensorIdx] = 0;
  }

  const uint8_t idx = currentSensorIdx;
  uint16_t rawCm = MAX_DISTANCE_CM;
  bool validEcho = false;
  if (gotReady) {
    uint16_t cm = static_cast<uint16_t>((dur * 343UL) / 20000UL);
    if (cm >= 2 && cm <= MAX_DISTANCE_CM) {
      rawCm = cm;
      validEcho = true;
    }
  }

  if (validEcho) {
    missedEchoCount[idx] = 0;
    if (rawCm < cfgReleaseCm) {
      clearEchoCount[idx] = 0;
    } else if (clearEchoCount[idx] < 250) {
      clearEchoCount[idx]++;
    }

    // Anti-spike filter: a close reading is re-pinged after 25 ms and must repeat within +6 cm (soft legs/clothing give weak echoes)
    if (rawCm <= cfgStopCm || (confirmHits[idx] == 1 && rawCm <= cfgStopCm + OBSTACLE_CONFIRM_MARGIN_CM)) {
      if (confirmHits[idx] == 0) {
        confirmHits[idx] = 1;
        pendingHitCm[idx] = rawCm;
        priorityRePing = true;
      } else if (confirmHits[idx] == 1) {
        confirmHits[idx] = 2;
        distancesCm[idx] = min(pendingHitCm[idx], rawCm);
        priorityRePing = false;
      } else {
        distancesCm[idx] = rawCm;
        priorityRePing = false;
      }
    } else {
      confirmHits[idx] = 0;
      priorityRePing = false;
      // Asymmetric EMA: weight 90% on new value when an obstacle approaches, 50% when it moves away
      if (rawCm < distancesCm[idx]) {
        distancesCm[idx] = static_cast<uint16_t>((rawCm * 9 + distancesCm[idx] * 1) / 10);
      } else {
        distancesCm[idx] = static_cast<uint16_t>((rawCm + distancesCm[idx]) / 2);
      }
    }
  } else {
    // No usable echo: keep the last distance, only a run of misses means open space. A close hit
    // whose re-ping got no echo was not disproved (soft clothing), so it counts as an obstacle.
    // A trigger without a rising edge is a wiring fault, never "clear".
    priorityRePing = false;
    if (confirmHits[idx] == 1) {
      confirmHits[idx] = 2;
      distancesCm[idx] = pendingHitCm[idx];
    }
    if (gotRise) {
      if (missedEchoCount[idx] < 250) {
        missedEchoCount[idx]++;
      }
      if (missedEchoCount[idx] >= CLEAR_AFTER_MISSES) {
        distancesCm[idx] = MAX_DISTANCE_CM;
        confirmHits[idx] = 0;
      }
    }
  }

  if (!priorityRePing) {
    orderPos = (orderPos + 1) % NUM_SENSORS;
    currentSensorIdx = SENSOR_ORDER[orderPos];
  }

  portENTER_CRITICAL(&echoMux);
  echoReady[currentSensorIdx] = false;
  echoRisingSeen[currentSensorIdx] = false;
  echoPulseActive[currentSensorIdx] = false;
  portEXIT_CRITICAL(&echoMux);

  digitalWrite(TRIG_PINS[currentSensorIdx], LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PINS[currentSensorIdx], HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PINS[currentSensorIdx], LOW);
}

// UART protocol parser and telemetry sender
//   Command:   <CMD,L_PWM,R_PWM>\n  or  <CMD,L_PWM,R_PWM,1>\n (bypass)
//   Config:    <CFG,stop_cm,release_cm,min_pwm,accel,decel,estop,wd_ms>\n
//   Info req:  <GETINFO>\n
//   Telemetry: <STAT,D1,D2,D3,D4,STATE>\n (unchanged format)
void sendInfo() {
  Serial.printf("<INFO,FW=%s,STOP=%u,REL=%u,MINPWM=%d,WD=%lu>\n",
                FW_VERSION,
                cfgStopCm,
                cfgReleaseCm,
                cfgMinPwm,
                static_cast<unsigned long>(cfgWatchdogMs));
}

void parseCfgFrame(const char* args) {
  char* p = nullptr;
  long stopVal = strtol(args, &p, 10);
  if (p == args || *p != ',') return;
  const char* q = p + 1;
  long relVal = strtol(q, &p, 10);
  if (p == q || *p != ',') return;
  q = p + 1;
  long minPwmVal = strtol(q, &p, 10);
  if (p == q || *p != ',') return;
  q = p + 1;
  float accelVal = strtof(q, &p);
  if (p == q || *p != ',') return;
  q = p + 1;
  float decelVal = strtof(q, &p);
  if (p == q || *p != ',') return;
  q = p + 1;
  float estopVal = strtof(q, &p);
  if (p == q || *p != ',') return;
  q = p + 1;
  long wdVal = strtol(q, &p, 10);
  if (p == q || *p != '\0') return;

  // Reject any out-of-range configuration without mutating active values
  if (stopVal < 10 || stopVal > 80) return;
  if (relVal < stopVal + 3 || relVal > 120) return;
  if (minPwmVal < 0 || minPwmVal > 120) return;
  if (!isfinite(accelVal) || accelVal < 1.0f || accelVal > 60.0f) return;
  if (!isfinite(decelVal) || decelVal < 1.0f || decelVal > 60.0f) return;
  if (!isfinite(estopVal) || estopVal < 1.0f || estopVal > 60.0f) return;
  if (wdVal < 200 || wdVal > 1000) return;

  cfgStopCm     = static_cast<uint16_t>(stopVal);
  cfgReleaseCm  = static_cast<uint16_t>(relVal);
  cfgMinPwm     = static_cast<int16_t>(minPwmVal);
  cfgAccelStep  = accelVal;
  cfgDecelStep  = decelVal;
  cfgEstopStep  = estopVal;
  cfgWatchdogMs = static_cast<uint32_t>(wdVal);

  Serial.printf("<CFGACK,%u,%u,%d,%.1f,%.1f,%.1f,%lu>\n",
                cfgStopCm,
                cfgReleaseCm,
                cfgMinPwm,
                cfgAccelStep,
                cfgDecelStep,
                cfgEstopStep,
                static_cast<unsigned long>(cfgWatchdogMs));
  sendInfo();
}

void parseCommandFrame(const char* frame) {
  if (strcmp(frame, "GETINFO") == 0) {
    sendInfo();
    return;
  }
  if (strncmp(frame, "CFG,", 4) == 0) {
    parseCfgFrame(frame + 4);
    return;
  }
  if (strncmp(frame, "CMD,", 4) != 0) {
    return;
  }

  char* endPtr1 = nullptr;
  long lVal = strtol(frame + 4, &endPtr1, 10);
  if (endPtr1 == (frame + 4) || *endPtr1 != ',') {
    return;
  }

  char* endPtr2 = nullptr;
  long rVal = strtol(endPtr1 + 1, &endPtr2, 10);
  if (endPtr2 == (endPtr1 + 1)) {
    return;
  }

  bool parsedBypass = false;
  if (*endPtr2 == ',') {
    char* endPtr3 = nullptr;
    long bVal = strtol(endPtr2 + 1, &endPtr3, 10);
    if (endPtr3 == (endPtr2 + 1) || *endPtr3 != '\0') {
      return;
    }
    parsedBypass = (bVal == 1);
  } else if (*endPtr2 != '\0') {
    return;
  }

  long clampedL = constrain(lVal, -static_cast<long>(MAX_PWM), static_cast<long>(MAX_PWM));
  long clampedR = constrain(rVal, -static_cast<long>(MAX_PWM), static_cast<long>(MAX_PWM));
  targetLeftPWM  = static_cast<int16_t>(clampedL);
  targetRightPWM = static_cast<int16_t>(clampedR);
  sensorBypass   = parsedBypass;
  hasReceivedCmd = true;
  lastCmdTimeMs  = millis();
}

void pollSerialInput() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());

    if (c == '<') {
      rxIdx = 0;
      rxInFrame = true;
    } else if (c == '>') {
      if (rxInFrame && rxIdx > 0) {
        rxBuf[rxIdx] = '\0';
        parseCommandFrame(rxBuf);
      }
      rxIdx = 0;
      rxInFrame = false;
    } else if (rxInFrame && c != '\r' && c != '\n') {
      if (rxIdx < sizeof(rxBuf) - 1) {
        rxBuf[rxIdx++] = c;
      } else {
        rxIdx = 0;
        rxInFrame = false;
      }
    }
  }
}

void sendTelemetry() {
  const char* stateStr = "OK";
  if (watchdogTripped) {
    stateStr = "WATCHDOG";
  } else if (sensorBypass) {
    stateStr = "BYPASS";
  } else if (sensorFault) {
    stateStr = "SENSOR_ERR";
  } else if (obstacleBlocked) {
    stateStr = "OBSTACLE";
  } else if (targetLeftPWM == 0 && targetRightPWM == 0 &&
             abs(static_cast<int>(currentLeftPWM)) < cfgMinPwm &&
             abs(static_cast<int>(currentRightPWM)) < cfgMinPwm) {
    stateStr = "STOP";
  }

  Serial.printf("<STAT,%u,%u,%u,%u,%s>\n",
                distancesCm[0],
                distancesCm[1],
                distancesCm[2],
                distancesCm[3],
                stateStr);
}

// Setup and main loop
void setup() {
  // Disable unused Wi-Fi & Bluetooth radios to save ~100 mA on Raspberry Pi 4's 1.1A USB rail
  WiFi.mode(WIFI_OFF);
  btStop();

  Serial.begin(SERIAL_BAUD);
  currentSensorIdx = SENSOR_ORDER[0];

  pinMode(PIN_L_EN, OUTPUT);
  pinMode(PIN_R_EN, OUTPUT);
  setDriversEnabled(false);

  setupPWM();
  writePWMChannel(PIN_L_RPWM, CH_L_RPWM, 0);
  writePWMChannel(PIN_L_LPWM, CH_L_LPWM, 0);
  writePWMChannel(PIN_R_RPWM, CH_R_RPWM, 0);
  writePWMChannel(PIN_R_LPWM, CH_R_LPWM, 0);

  for (uint8_t i = 0; i < NUM_SENSORS; i++) {
    pinMode(TRIG_PINS[i], OUTPUT);
    digitalWrite(TRIG_PINS[i], LOW);
    pinMode(ECHO_PINS[i], INPUT);
  }
  attachInterrupt(digitalPinToInterrupt(ECHO_PINS[0]), isrEcho0, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ECHO_PINS[1]), isrEcho1, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ECHO_PINS[2]), isrEcho2, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ECHO_PINS[3]), isrEcho3, CHANGE);

  // Keep motor drivers disabled until the first valid <CMD,...> arrives from RPi
  setDriversEnabled(false);
  hasReceivedCmd = false;
  lastCmdTimeMs = 0;
  sendInfo();
}

void loop() {
  pollSerialInput();

  uint32_t now = millis();

  if (now - lastSensorTimeMs >= SENSOR_INTERVAL_MS) {
    lastSensorTimeMs = now;
    updateNextSensor();
  }

  if (now - lastControlTimeMs >= CONTROL_LOOP_MS) {
    lastControlTimeMs = now;
    updateMotors();
  }

  if (now - lastTelemTimeMs >= TELEMETRY_PERIOD_MS) {
    lastTelemTimeMs = now;
    sendTelemetry();
  }
}
