"""
Camera capture (Picamera2 / OpenCV / demo source) and asynchronous YOLOv8n person tracking
(NCNN, PyTorch or demo fallback) with alpha-beta filtering of cx and box height, a short
occlusion hold, an HSV-histogram operator database (operators.json) and thermal throttling
(SLEEP_IDLE / ECO_IDLE / THERMAL_ECO / THERMAL_PROTECT). Frames are 640x480 @ 30 FPS.
"""

import base64
from collections import deque
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

# Eliminate OpenMP/GOMP busy-wait spinning on 4-core ARM Cortex-A72 (drops NCNN CPU temp ~84°C -> 65-71°C)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
from config import CartConfig, CONFIG, OPERATORS_FILE

try:
    cv2.setNumThreads(2)
except Exception:
    pass

logger = logging.getLogger("VisionTracker")

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class DetectionResult:
    detected: bool = False
    cx: int = 320
    cy: int = 240
    box_height: int = 0
    box_width: int = 0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x1, y1, x2, y2)
    confidence: float = 0.0
    distance_m: float = 0.0
    # "US+GROUND" | "US" | "GROUND" | "BBOX_FULL" | "WIDTH" | "HOLD" | "UNKNOWN" | "NONE"
    distance_source: str = "NONE"
    distance_confidence: float = 0.0  # 0.0..1.0 reliability of current distance estimate
    bearing_deg: float = 0.0       # Horizontal angle from camera optical axis (+ = right)
    v_distance_mps: float = 0.0    # Distance velocity (m/s) from alpha-beta filter
    detector_name: str = "NONE"
    vx: float = 0.0             # Horizontal velocity (px/s) from 1D Alpha-Beta filter
    v_box_height: float = 0.0   # Bounding-box height rate (px/s) from 1D Alpha-Beta filter
    occluded: bool = False      # True while coasting through a short occlusion
    target_locked: bool = False # True when manual color lock or whitelist operator match is active
    color_match: float = 0.0    # Dual-zone HSV histogram correlation (0.0..1.0)
    posture_state: str = "STANDING"  # "STANDING" | "CROUCHED" | "CLIPPED_NEAR"
    raw_box_height: int = 0     # Uncompensated pixel height before posture compensation
    # D1 is much closer than the camera places the person and the camera alone cannot settle it yet
    distance_conflict: bool = False
    # D1 sees something else than the person: the obstacle limits apply, the distance is the camera's
    front_object: bool = False
    track_hits: int = 0         # Detections in a row, 0 while the person is not seen
    distance_debug: Optional[Dict[str, Any]] = None  # Candidates before the filter, for /api/telemetry
    operator_id: str = ""
    operator_name: str = ""
    operator_thumb: str = ""


SHOULDER_WIDTH_M = 0.45
SIDE_EDGE_PX = 4            # A box closer than this to a side edge counts as cut off
DIST_JUMP_M = 0.50          # A distance this far from the prediction needs confirmation
DIST_HOLD_MAX_S = 1.0       # How long the last trusted distance may replace a missing one

# Does the front echo belong to the person? The box width gives the distance only roughly: the same
# person is ~0.45 m wide from the front, ~0.25 m from the side, and the tilted camera sees only the
# legs up close. These are bench parameters: check them against floor marks before relying on them.
US_REF_TOL_M = 0.60         # Allowed difference from GROUND / BBOX_FULL
US_WIDTH_FAR_M = 0.35       # An echo may be this much farther than the width says
US_WIDTH_RATIO_MIN = 0.55   # A person turned sideways: 0.25 m of the 0.45 m the width is computed with
US_NEAR_MARGIN_M = 0.10     # The sensor sits in front of the lens
FULL_WIDTH_RATIO_MAX = 1.35  # BBOX_FULL farther than this against the width: a part of the body is hidden
OBJECT_GAP_M = 0.15         # The person has to be clearly behind the echo ...
OBJECT_CONFIRM_RESULTS = 3  # ... in this many results in a row to call the echo another object
CONFLICT_CLEAR_RESULTS = 2  # Results without a contradiction before the cart may drive again
WIDTH_LEARN_RESULTS = 8     # Echo and width have to agree this long before the width is corrected


def compute_camera_focal_px(width_px: int, hfov_deg: float) -> float:
    """Horizontal focal length in pixels for a pinhole camera model."""
    half_fov_rad = math.radians(max(10.0, min(140.0, float(hfov_deg))) * 0.5)
    return (float(width_px) * 0.5) / max(1e-4, math.tan(half_fov_rad))


def compute_bearing_rad(cx: float, width_px: int, focal_px: float) -> float:
    """Horizontal bearing angle in radians (+ = target is right of center)."""
    return math.atan((float(cx) - float(width_px) * 0.5) / max(1.0, float(focal_px)))


@dataclass
class DistanceEstimate:
    """One reading of all distance sources, before the jump filter."""

    distance_m: float = 0.0
    source: str = "UNKNOWN"
    confidence: float = 0.0
    us_m: Optional[float] = None         # Median front echo, whoever it belongs to
    ground_m: Optional[float] = None
    full_m: Optional[float] = None
    width_m: Optional[float] = None      # From the box width, corrected by the learned scale
    width_raw_m: Optional[float] = None  # The same without the correction (independent of the echo)
    person_min_m: float = 0.0            # The closest distance at which the box can look like this
    # "OK" | "CLOSER_THAN_PERSON" | "FARTHER_THAN_PERSON" | "OFF_AXIS" | "NO_ECHO" | "BYPASS"
    us_verdict: str = "NO_ECHO"


def estimate_distance(*args: Any, **kwargs: Any) -> Tuple[float, str, float]:
    """`analyze_distance()` reduced to (distance_m, source, confidence)."""
    est = analyze_distance(*args, **kwargs)
    return est.distance_m, est.source, est.confidence


def analyze_distance(
    bbox: Tuple[int, int, int, int],
    d1_front_cm: Optional[int],
    bearing_rad: float,
    cfg: CartConfig = CONFIG,
    us_history: Optional[List[int]] = None,
    sensor_bypass: bool = False,
    last_trusted_m: Optional[float] = None,
    width_scale: float = 1.0,
) -> DistanceEstimate:
    """
    Geometric distance estimator. It only decides whose echo D1 is; an echo that is not taken for the
    person still limits the speed and stops the cart in the controller and in the ESP32.
    Priority:
      1. US + GROUND weighted average (0.60 * US + 0.40 * GROUND) when both valid
      2. US (|bearing| <= 10°, median of the last samples in 20..300 cm) when it agrees with the
         camera: ±0.6 m from GROUND/BBOX_FULL, or between person_min_m and WIDTH + 0.35 m. The
         uncorrected width is compared, because the correction was learned from the echo itself.
      3. GROUND plane from bottom edge (y2 < H - 6, elevation depression > 2°)
      4. BBOX_FULL (both top and bottom edges inside the frame, and not much farther than WIDTH:
         a body half hidden by a table looks small, i.e. falsely far)
      5. WIDTH fallback (low confidence), corrected by `width_scale`
      6. HOLD: the box is cut by a side edge, so its width says nothing -> last trusted distance;
         UNKNOWN when there is none
    """
    x1, y1, x2, y2 = bbox
    w = int(cfg.frame_width)
    h = int(cfg.frame_height)
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))

    hfov = float(getattr(cfg, "camera_hfov_deg", 53.5))
    cam_h = float(getattr(cfg, "camera_height_m", 0.19))
    pitch_rad = math.radians(float(getattr(cfg, "camera_pitch_deg", 0.0)))
    person_h = float(getattr(cfg, "person_height_m", 1.70))
    focal = compute_camera_focal_px(w, hfov)

    # 1. Ground-plane estimate using feet edge (y2)
    d_ground: Optional[float] = None
    if y2 < (h - 6):
        alpha = math.atan((float(y2) - h * 0.5) / focal) - pitch_rad
        if alpha > math.radians(2.0):
            d_ground = max(0.25, min(12.0, cam_h / math.tan(alpha)))

    # 2. Full-height bbox estimate (only when unclipped top and bottom)
    d_full: Optional[float] = None
    if y1 > 6 and y2 < (h - 6) and bh >= 20.0:
        d_full = max(0.30, min(12.0, (focal * person_h) / bh))

    # 3. Shoulder-width fallback. A box cut by one side edge looks narrow, so it only says "not
    # farther than this"; a box that fills the whole frame width is simply very close.
    width_raw = (focal * SHOULDER_WIDTH_M) / bw
    cut_left = x1 <= SIDE_EDGE_PX
    cut_right = x2 >= (w - 1 - SIDE_EDGE_PX)
    d_width: Optional[float] = None
    if cut_left == cut_right:
        d_width = max(0.30, min(12.0, width_raw * float(width_scale)))
    if d_ground is None and d_full is not None and d_full > width_raw * FULL_WIDTH_RATIO_MAX:
        d_full = None

    # 4. The closest distance at which this person can produce this box
    if cut_left and cut_right:
        person_min = 0.0
    else:
        # A cut box shows at least half of the person: the tracked centre is inside the picture
        person_min = width_raw * US_WIDTH_RATIO_MIN * (0.5 if cut_left or cut_right else 1.0) - US_NEAR_MARGIN_M
    d_cam_ref = d_ground if d_ground is not None else d_full
    if d_cam_ref is not None:
        person_min = min(person_min, d_cam_ref - US_REF_TOL_M) if d_ground is None else d_ground - US_REF_TOL_M
    person_min = max(0.0, person_min)

    # 5. Ultrasonic median: is it the person?
    d_us: Optional[float] = None
    cand_us: Optional[float] = None
    verdict = "NO_ECHO"
    samples: List[int] = []
    if us_history:
        samples = [int(v) for v in us_history if v is not None and 20 <= int(v) <= 300]
    elif d1_front_cm is not None and 20 <= int(d1_front_cm) <= 300:
        samples = [int(d1_front_cm)]
    if samples:
        cand_us = sorted(samples)[len(samples) // 2] / 100.0
    if sensor_bypass:
        verdict = "BYPASS"
    elif cand_us is not None:
        if d_cam_ref is not None:
            near_m, far_m = d_cam_ref - US_REF_TOL_M, d_cam_ref + US_REF_TOL_M
        else:
            near_m = person_min
            far_m = min(width_raw, d_width if d_width is not None else width_raw) + US_WIDTH_FAR_M
        if abs(math.degrees(bearing_rad)) > 10.0:
            verdict = "OFF_AXIS"
        elif cand_us < near_m:
            verdict = "CLOSER_THAN_PERSON"
        elif cand_us > far_m:
            verdict = "FARTHER_THAN_PERSON"
        else:
            verdict = "OK"
            d_us = cand_us

    if d_us is not None and d_ground is not None:
        value, source, conf = 0.60 * d_us + 0.40 * d_ground, "US+GROUND", 0.95
    elif d_us is not None:
        value, source, conf = d_us, "US", 0.90
    elif d_ground is not None:
        value, source, conf = d_ground, "GROUND", 0.80
    elif d_full is not None:
        value, source, conf = d_full, "BBOX_FULL", 0.70
    elif d_width is not None:
        value, source, conf = d_width, "WIDTH", 0.35
    elif last_trusted_m is not None:
        value, source, conf = min(float(last_trusted_m), max(0.30, width_raw)), "HOLD", 0.20
    else:
        value, source, conf = 0.0, "UNKNOWN", 0.0
    return DistanceEstimate(
        distance_m=round(value, 3),
        source=source,
        confidence=conf,
        us_m=cand_us,
        ground_m=d_ground,
        full_m=d_full,
        width_m=d_width,
        width_raw_m=width_raw,
        person_min_m=person_min,
        us_verdict=verdict,
    )


def read_cpu_temperature_c() -> float:
    """Reads Raspberry Pi SoC temperature in Celsius from sysfs thermal_zone0."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as fh:
            return round(int(fh.read().strip()) / 1000.0, 1)
    except Exception:
        return 45.0


class VisualYawEstimator:
    """
    Lightweight frame-to-frame yaw estimator using cv2.phaseCorrelate on 160x120 grayscale
    images with a cached Hanning window. Positive delta_yaw_deg = turning RIGHT (scene moves left).
    """

    def __init__(self, width: int = 160, height: int = 120) -> None:
        self._w = width
        self._h = height
        self._hann = cv2.createHanningWindow((width, height), cv2.CV_32F)
        self._prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev = None

    def update(self, frame: np.ndarray, hfov_deg: float = 53.5) -> Tuple[float, float]:
        if frame is None or frame.size == 0:
            return 0.0, 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (self._w, self._h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev is None:
            self._prev = small
            return 0.0, 0.0
        (dx, _dy), response = cv2.phaseCorrelate(self._prev, small, self._hann)
        self._prev = small
        f_160 = compute_camera_focal_px(self._w, hfov_deg)
        delta_yaw_deg = -math.degrees(math.atan(float(dx) / max(1.0, f_160)))
        return float(delta_yaw_deg), float(response)


def read_throttled_bitmask() -> int:
    """Reads Raspberry Pi 4 PMIC / firmware under-voltage and thermal throttle bitmask."""
    sysfs_path = "/sys/devices/platform/soc/soc:firmware/get_throttled"
    try:
        if os.path.exists(sysfs_path):
            with open(sysfs_path, "r", encoding="utf-8") as fh:
                return int(fh.read().strip(), 16)
        out = subprocess.check_output(["vcgencmd", "get_throttled"], timeout=0.4).decode("ascii")
        if "=" in out:
            return int(out.strip().split("=")[1], 16)
    except Exception:
        pass
    return 0


class AlphaBetaFilter1D:
    """
    1D alpha-beta filter estimating position (x) and velocity (v). Avoids noisy
    finite-difference D-term spikes in the PID and lets the estimate coast at constant
    velocity between AI frames or during short occlusions.
    """

    def __init__(
        self,
        alpha: float = 0.60,
        beta: float = 0.20,
        max_velocity: float = 1200.0,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.max_velocity = float(max_velocity)
        self.x: Optional[float] = None
        self.v: float = 0.0
        self.last_time: Optional[float] = None

    def reset(self) -> None:
        self.x = None
        self.v = 0.0
        self.last_time = None

    def update(self, measurement: float, now: Optional[float] = None) -> Tuple[float, float]:
        if now is None:
            now = time.monotonic()
        m = float(measurement)
        if self.x is None or self.last_time is None:
            self.x = m
            self.v = 0.0
            self.last_time = now
            return self.x, self.v

        dt = max(0.005, min(0.50, now - self.last_time))
        x_pred = self.x + self.v * dt
        residual = m - x_pred

        self.x = x_pred + self.alpha * residual
        self.v = self.v + (self.beta / dt) * residual
        self.v = max(-self.max_velocity, min(self.max_velocity, self.v))
        self.last_time = now
        return self.x, self.v

    def predict(
        self,
        now: Optional[float] = None,
        decay_tau: float = 0.45,
        max_horizon: float = 0.40,
    ) -> Tuple[Optional[float], float]:
        """
        Extrapolates state to `now` with exponential velocity decay without mutating the
        last measurement anchor.
        """
        if self.x is None or self.last_time is None:
            return None, 0.0
        if now is None:
            now = time.monotonic()
        dt = max(0.0, min(max_horizon, now - self.last_time))
        tau = max(0.05, float(decay_tau))
        decay = math.exp(-dt / tau)
        v_eff = self.v * decay
        x_pred = self.x + v_eff * dt
        return x_pred, v_eff


def _extract_region_hist(roi: np.ndarray) -> Optional[np.ndarray]:
    if roi is None or roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array((0, 30, 30), dtype=np.uint8),
        np.array((180, 255, 250), dtype=np.uint8),
    )
    if cv2.countNonZero(mask) >= 20:
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
    else:
        hist = cv2.calcHist([hsv], [1, 2], None, [16, 16], [0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.astype(np.float32)


def extract_dual_zone_hist(
    frame: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Extracts normalized two-zone HSV histograms:
      - Upper zone (torso): 20%..55% of box height
      - Lower zone (pants/legs): 56%..90% of box height (optional if clipped/short)
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 16 or bh < 32:
        return None

    tx1 = max(0, int(x1 + bw * 0.22))
    tx2 = min(w, int(x2 - bw * 0.22))
    uy1 = max(0, int(y1 + bh * 0.20))
    uy2 = min(h, int(y1 + bh * 0.56))
    upper = _extract_region_hist(frame[uy1:uy2, tx1:tx2])
    if upper is None:
        return None

    ly1 = max(0, int(y1 + bh * 0.56))
    ly2 = min(h, int(y1 + bh * 0.90))
    lower = _extract_region_hist(frame[ly1:ly2, tx1:tx2]) if (ly2 - ly1 >= 10) else None
    return upper, lower


def compare_dual_zone_pair(
    ref_pair: Tuple[np.ndarray, Optional[np.ndarray]],
    cand_pair: Tuple[np.ndarray, Optional[np.ndarray]],
) -> float:
    ref_u, ref_l = ref_pair
    cand_u, cand_l = cand_pair
    sim_u = max(0.0, float(cv2.compareHist(ref_u, cand_u, cv2.HISTCMP_CORREL)))
    if ref_l is not None and cand_l is not None:
        sim_l = max(0.0, float(cv2.compareHist(ref_l, cand_l, cv2.HISTCMP_CORREL)))
        return 0.62 * sim_u + 0.38 * sim_l
    return sim_u


def make_person_thumbnail(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
    """Encodes a compact base64 JPEG thumbnail (88x116) of the scanned operator."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = max(4, int((x2 - x1) * 0.08))
    pad_y = max(4, int((y2 - y1) * 0.06))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return ""
    thumb = cv2.resize(crop, (88, 116), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


class OperatorDatabase:
    """
    Operator Re-ID database stored in `operators.json` (written atomically).
    Each operator has up to 10 two-zone HSV views (upper + lower clothing) from different
    angles and up to 3 JPEG thumbnails, plus a persistent `whitelist_only` switch.
    """

    MAX_VIEWS = 10
    MAX_THUMBS = 3

    def __init__(self, path: str = OPERATORS_FILE, base_dir: Optional[str] = None) -> None:
        self._base_dir = base_dir or _BASE_DIR
        self._path = path if os.path.isabs(path) else os.path.join(self._base_dir, path)
        self._lock = threading.Lock()
        self._operators: List[Dict[str, Any]] = []
        self._whitelist_only: bool = False
        self.load()

    def load(self) -> bool:
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except FileNotFoundError:
            return False
        except (OSError, ValueError) as exc:
            logger.warning("Cannot read %s (%s) — starting empty operator DB", self._path, exc)
            return False

        if not isinstance(raw, dict):
            return False
        ops_in = raw.get("operators", [])
        loaded_ops: List[Dict[str, Any]] = []
        if isinstance(ops_in, list):
            for item in ops_in:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                views_raw = item.get("views", [])
                parsed_views: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
                for v in views_raw[: self.MAX_VIEWS]:
                    try:
                        u_arr = np.array(v["u"], dtype=np.float32).reshape((16, 16))
                        l_raw = v.get("l")
                        l_arr = (
                            np.array(l_raw, dtype=np.float32).reshape((16, 16))
                            if l_raw is not None
                            else None
                        )
                        parsed_views.append((u_arr, l_arr))
                    except Exception:
                        continue
                if not parsed_views:
                    continue
                loaded_ops.append(
                    {
                        "id": str(item.get("id") or uuid.uuid4().hex[:8]),
                        "name": str(item["name"])[:40],
                        "created_at": str(item.get("created_at", "")),
                        "views": parsed_views,
                        "thumbnails": [
                            str(t) for t in (item.get("thumbnails") or [])[: self.MAX_THUMBS]
                        ],
                    }
                )
        with self._lock:
            self._operators = loaded_ops
            self._whitelist_only = bool(raw.get("whitelist_only", False))
        logger.info("Loaded %d operator(s) from %s (whitelist=%s)", len(loaded_ops), self._path, self._whitelist_only)
        return True

    def save(self) -> bool:
        with self._lock:
            payload = {
                "whitelist_only": self._whitelist_only,
                "operators": [
                    {
                        "id": op["id"],
                        "name": op["name"],
                        "created_at": op["created_at"],
                        "views": [
                            {
                                "u": np.round(u, 4).flatten().tolist(),
                                "l": np.round(l, 4).flatten().tolist() if l is not None else None,
                            }
                            for (u, l) in op["views"][: self.MAX_VIEWS]
                        ],
                        "thumbnails": op["thumbnails"][: self.MAX_THUMBS],
                    }
                    for op in self._operators
                ],
            }
        tmp_path = None
        try:
            parent = os.path.dirname(self._path) or "."
            os.makedirs(parent, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".operators_", suffix=".tmp", dir=parent)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, self._path)
            return True
        except OSError as exc:
            logger.error("Cannot save operators to %s: %s", self._path, exc)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return False

    def add_operator(
        self,
        name: str,
        views: List[Tuple[np.ndarray, Optional[np.ndarray]]],
        thumbnails: List[str],
    ) -> Dict[str, Any]:
        clean_name = name.strip()[:40] or "Оператор"
        op_id = uuid.uuid4().hex[:8]
        entry = {
            "id": op_id,
            "name": clean_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M"),
            "views": views[: self.MAX_VIEWS],
            "thumbnails": thumbnails[: self.MAX_THUMBS],
        }
        with self._lock:
            self._operators = [o for o in self._operators if o["name"].lower() != clean_name.lower()]
            self._operators.append(entry)
        self.save()
        return self._public_view(entry)

    def delete_operator(self, op_id: str) -> bool:
        with self._lock:
            before = len(self._operators)
            self._operators = [o for o in self._operators if o["id"] != op_id]
            removed = len(self._operators) < before
        if removed:
            self.save()
        return removed

    def set_whitelist_only(self, enabled: bool) -> bool:
        with self._lock:
            self._whitelist_only = bool(enabled)
        self.save()
        return self._whitelist_only

    @property
    def whitelist_only(self) -> bool:
        with self._lock:
            return self._whitelist_only

    def count(self) -> int:
        with self._lock:
            return len(self._operators)

    @staticmethod
    def _public_view(op: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": op["id"],
            "name": op["name"],
            "created_at": op["created_at"],
            "views_count": len(op["views"]),
            "thumbnails": list(op["thumbnails"]),
        }

    def list_public(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._public_view(op) for op in self._operators]

    def match_candidate(
        self, cand_pair: Tuple[np.ndarray, Optional[np.ndarray]]
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        with self._lock:
            ops_snapshot = list(self._operators)
        if not ops_snapshot:
            return None, 0.0
        best_op = None
        best_sim = 0.0
        for op in ops_snapshot:
            op_best = 0.0
            for view_pair in op["views"]:
                sim = compare_dual_zone_pair(view_pair, cand_pair)
                if sim > op_best:
                    op_best = sim
            if op_best > best_sim:
                best_sim = op_best
                best_op = op
        if best_op is None:
            return None, 0.0
        return {
            "id": best_op["id"],
            "name": best_op["name"],
            "thumb": best_op["thumbnails"][0] if best_op["thumbnails"] else "",
        }, best_sim


class CameraStream:
    """
    Camera source, tried in order: Picamera2 (OV5647 CSI), OpenCV VideoCapture (V4L2 / USB),
    synthetic demo mode (no camera connected).
    """

    def __init__(self, config: CartConfig = CONFIG) -> None:
        self.cfg = config
        self.source_type: str = "DEMO"
        self._picam2 = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._demo_start_time = time.monotonic()

        # Demo target state (auto figure-8 or manual web override)
        self.demo_auto_motion: bool = True
        self.demo_target_x_norm: float = 0.5   # 0.0 (left) .. 1.0 (right)
        self.demo_target_dist_m: float = 1.65  # 0.8m .. 2.8m
        self.demo_person_visible: bool = True

        self._init_hardware()

    def _init_hardware(self) -> None:
        # Tests must not take the camera away from a running robot-cart.service
        if os.environ.get("CART_FORCE_DEMO_CAMERA") == "1":
            self.source_type = "DEMO_SIMULATOR"
            return

        # Try Picamera2 (OV5647 CSI)
        try:
            from picamera2 import Picamera2

            cam_info = Picamera2.global_camera_info()
            if cam_info and len(cam_info) > 0:
                picam = Picamera2()
                cam_cfg = picam.create_video_configuration(
                    main={"size": (self.cfg.frame_width, self.cfg.frame_height), "format": "RGB888"},
                    controls={"FrameDurationLimits": (33333, 33333)},  # 30 FPS
                )
                picam.configure(cam_cfg)
                picam.start()
                self._picam2 = picam
                model_name = cam_info[0].get("Model", "ov5647")
                self.source_type = f"PICAMERA2 ({model_name})"
                logger.info("Initialized Picamera2 CSI camera: %s", self.source_type)
                return
            else:
                logger.info("Picamera2 available, but no CSI camera detected in global_camera_info().")
        except Exception as exc:
            logger.debug("Picamera2 init skipped: %s", exc)

        # Try OpenCV VideoCapture
        try:
            for dev_idx in (0, 1):
                if not os.path.exists(f"/dev/video{dev_idx}"):
                    continue
                cap = cv2.VideoCapture(dev_idx)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
                    cap.set(cv2.CAP_PROP_FPS, self.cfg.target_fps)
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        if test_frame.shape[1] >= 160:
                            self._cap = cap
                            self.source_type = f"OPENCV (/dev/video{dev_idx})"
                            logger.info("Initialized OpenCV camera on /dev/video%d", dev_idx)
                            return
                    cap.release()
        except Exception as exc:
            logger.debug("OpenCV VideoCapture init skipped: %s", exc)

        # Fall back to synthetic demo mode
        self.source_type = "DEMO_SIMULATOR"
        logger.info(
            "No physical camera connected — running in interactive DEMO_SIMULATOR mode (640x480 @ 30 FPS)."
        )

    def _apply_camera_flip(self, frame: np.ndarray) -> np.ndarray:
        hflip = bool(getattr(self.cfg, "camera_hflip", False))
        vflip = bool(getattr(self.cfg, "camera_vflip", False))
        if hflip and vflip:
            return cv2.flip(frame, -1)
        if hflip:
            return cv2.flip(frame, 1)
        if vflip:
            return cv2.flip(frame, 0)
        return frame

    def read_frame(self) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        """Returns (bgr_frame, synthetic_bbox_or_None)."""
        if self._picam2 is not None:
            try:
                frame = self._picam2.capture_array("main")
                if frame is not None:
                    if frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                    return self._apply_camera_flip(frame), None
            except Exception as exc:
                logger.warning("Picamera2 read error (%s) — falling back to Demo mode", exc)
                cam = self._picam2
                self._picam2 = None
                self.source_type = "DEMO_SIMULATOR"
                if cam is not None:
                    try:
                        cam.stop()
                    except Exception:
                        pass
                    try:
                        cam.close()
                    except Exception:
                        pass

        if self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                if (
                    frame.shape[1] != self.cfg.frame_width
                    or frame.shape[0] != self.cfg.frame_height
                ):
                    frame = cv2.resize(frame, (self.cfg.frame_width, self.cfg.frame_height))
                return self._apply_camera_flip(frame), None
            else:
                logger.warning("OpenCV camera lost — falling back to Demo mode")
                self._cap.release()
                self._cap = None
                self.source_type = "DEMO_SIMULATOR"

        return self._generate_demo_frame()

    def _generate_demo_frame(self) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        w, h = self.cfg.frame_width, self.cfg.frame_height
        t = time.monotonic() - self._demo_start_time

        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[: h // 2, :] = (28, 24, 20)
        frame[h // 2 :, :] = (42, 38, 34)

        horizon_y = h // 2 - 10
        vanish_x = w // 2
        for offset in range(-600, 601, 120):
            cv2.line(
                frame,
                (vanish_x + offset // 8, horizon_y),
                (vanish_x + offset, h),
                (58, 54, 48),
                1,
                cv2.LINE_AA,
            )
        for row_y in range(horizon_y + 20, h, 36):
            cv2.line(frame, (0, row_y), (w, row_y), (54, 50, 44), 1)

        if not self.demo_person_visible:
            return frame, None

        if self.demo_auto_motion:
            x_norm = 0.5 + 0.28 * math.sin(t * 0.55)
            dist_m = 1.38 + 0.42 * math.sin(t * 0.32)
        else:
            x_norm = self.demo_target_x_norm
            dist_m = self.demo_target_dist_m

        dist_m = max(0.75, min(2.80, dist_m))
        box_h = int(round(self.cfg.distance_calib_k / dist_m))
        box_h = max(90, min(h - 20, box_h))
        box_w = int(round(box_h * 0.42))

        cx = int(round(x_norm * (w - 120) + 60))
        cy = int(round(horizon_y + (h - horizon_y) * 0.32))

        x1 = max(8, cx - box_w // 2)
        x2 = min(w - 8, cx + box_w // 2)
        y1 = max(8, cy - box_h // 2)
        y2 = min(h - 8, cy + box_h // 2)

        head_r = max(12, box_h // 9)
        head_center = (cx, y1 + head_r + 6)
        cv2.ellipse(
            frame,
            (cx, y2 - 4),
            (box_w // 2, max(6, box_w // 6)),
            0,
            0,
            360,
            (24, 22, 20),
            -1,
            cv2.LINE_AA,
        )
        torso_top = y1 + head_r * 2 + 10
        torso_bottom = y1 + int(box_h * 0.58)
        cv2.rectangle(
            frame,
            (cx - box_w // 3, torso_top),
            (cx + box_w // 3, torso_bottom),
            (195, 135, 70),
            -1,
        )
        cv2.circle(frame, head_center, head_r, (185, 205, 235), -1, cv2.LINE_AA)
        leg_w = max(8, box_w // 6)
        cv2.rectangle(
            frame,
            (cx - box_w // 4, torso_bottom),
            (cx - box_w // 4 + leg_w, y2 - 6),
            (85, 95, 115),
            -1,
        )
        cv2.rectangle(
            frame,
            (cx + box_w // 4 - leg_w, torso_bottom),
            (cx + box_w // 4, y2 - 6),
            (85, 95, 115),
            -1,
        )

        return frame, (x1, y1, x2, y2)

    def release(self) -> None:
        if self._picam2 is not None:
            cam = self._picam2
            self._picam2 = None
            try:
                cam.stop()
            except Exception:
                pass
            try:
                cam.close()
            except Exception:
                pass
        if self._cap is not None:
            cap = self._cap
            self._cap = None
            try:
                cap.release()
            except Exception:
                pass


class PersonTracker:
    """
    Runs person detection on a background thread and tracks the operator.
    Detector priority: exported YOLOv8n NCNN model (`models/yolov8n_ncnn_model`), then PyTorch
    YOLOv8n (`models/yolov8n.pt`, class 0 = person), then a synthetic demo target.
    Also filters cx / box_height, matches operators by HSV histogram and throttles inference
    by CPU temperature (SLEEP_IDLE / ECO_IDLE / THERMAL_ECO / THERMAL_PROTECT).
    """

    def __init__(
        self,
        config: CartConfig = CONFIG,
        base_dir: Optional[str] = None,
        operators_path: str = OPERATORS_FILE,
        on_scan_calibrate: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.cfg = config
        self._base_dir = base_dir or _BASE_DIR
        self._on_scan_calibrate = on_scan_calibrate
        self.active_backend: str = "INITIALIZING"
        self._yolo_model = None
        self.operator_db = OperatorDatabase(path=operators_path, base_dir=self._base_dir)

        self.cx_filter = AlphaBetaFilter1D(
            alpha=self.cfg.track_cx_alpha,
            beta=self.cfg.track_cx_beta,
            max_velocity=1200.0,
        )
        self.bh_filter = AlphaBetaFilter1D(
            alpha=self.cfg.track_bh_alpha,
            beta=self.cfg.track_bh_beta,
            max_velocity=800.0,
        )
        self.dist_filter = AlphaBetaFilter1D(
            alpha=0.55,
            beta=0.18,
            max_velocity=4.0,
        )
        self._us_history: deque = deque(maxlen=5)   # One entry per <STAT> (20 Hz)
        self._us_last_seq: Optional[int] = None
        self._dist_trusted_m: Optional[float] = None
        self._dist_trusted_time: float = 0.0
        self._dist_jump_count: int = 0
        self._dist_jump_m: Optional[float] = None   # Last candidate that waits for confirmation
        self._dist_jump_time: float = 0.0
        self._person_min_log: deque = deque(maxlen=OBJECT_CONFIRM_RESULTS)  # (time, person_min_m)
        self._conflict: bool = False
        self._conflict_time: float = 0.0
        self._conflict_us_m: float = 0.0
        self._conflict_clear: int = 0
        self._front_object: bool = False
        self._width_agree: int = 0
        self._track_hits: int = 0
        self._dist_debug: Dict[str, Any] = {}
        self._width_scale: float = 1.0
        self._last_distance_source: str = "NONE"
        self._last_distance_conf: float = 0.0
        self._last_bearing_deg: float = 0.0
        self._latest_d1_front_cm: Optional[int] = None
        self._latest_sensor_bypass: bool = False

        self._locked_cx: Optional[float] = None
        self._locked_cy: Optional[float] = None
        self._locked_bh: Optional[float] = None
        self._locked_bw: Optional[float] = None
        self._last_conf: float = 0.0
        self._last_det_label: str = "INITIALIZING"
        self._last_seen_time: Optional[float] = None
        self._raw_visible: bool = False

        # One-click manual HSV lock + matched operator metadata
        self._target_color_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None
        self._last_dual_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None
        self._last_raw_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_color_match: float = 0.0
        self._last_posture_state: str = "STANDING"
        self._last_raw_bh: int = 0
        self._last_op_id: str = ""
        self._last_op_name: str = ""
        self._last_op_thumb: str = ""

        # Operator scan state (4.5 s, up to 10 views, 3 thumbnails)
        self._scan_active: bool = False
        self._scan_name: str = ""
        self._scan_start_time: float = 0.0
        self._scan_duration_s: float = 4.5
        self._scan_calibrate_125m: bool = False
        self._scan_last_sample_time: float = 0.0
        self._scan_views: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        self._scan_thumbs: List[str] = []
        self._scan_box_heights: List[int] = []
        self._scan_message: str = ""

        # Thermal throttling and eco/sleep pacing
        self._operating_mode: str = "STOP"
        self._stream_active: bool = False
        self.cpu_temp_c: float = read_cpu_temperature_c()
        self.throttled_hex: str = "0x0"
        self.undervoltage_now: bool = False
        self.thermal_state: str = "SLEEP_IDLE"
        self._last_temp_check: float = 0.0

        # Background inference thread; holds only the latest frame
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._wake_event = threading.Event()
        self._result_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_demo_bbox: Optional[Tuple[int, int, int, int]] = None
        self._latest_frame_time: float = 0.0
        self._submitted_seq: int = 0
        self._completed_seq: int = 0
        self._running: bool = True

        self._init_detector()
        self._last_det_label = self.active_backend

        self._worker_thread = threading.Thread(
            target=self._inference_worker,
            name="PersonTrackerAsyncWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def _resolve_yolo_model(self) -> Tuple[str, bool]:
        ncnn_dir_cfg = getattr(self.cfg, "yolo_ncnn_model_dir", "yolov8n_ncnn_model")
        ncnn_candidates = [
            os.path.join(self._base_dir, "models", ncnn_dir_cfg),
            os.path.join("models", ncnn_dir_cfg),
            ncnn_dir_cfg,
        ]
        for cand in ncnn_candidates:
            if os.path.isdir(cand):
                try:
                    if any(os.scandir(cand)):
                        return cand, True
                except OSError:
                    continue

        pt_candidates = [
            os.path.join(self._base_dir, "models", self.cfg.yolo_model_path),
            os.path.join("models", self.cfg.yolo_model_path),
            self.cfg.yolo_model_path,
        ]
        for cand in pt_candidates:
            if os.path.exists(cand):
                return cand, False
        return self.cfg.yolo_model_path, False

    def _init_detector(self) -> None:
        if self.cfg.preferred_detector.lower() in ("yolov8n", "yolo", "ncnn", "auto"):
            try:
                try:
                    import torch
                    torch.set_num_threads(max(1, int(getattr(self.cfg, "torch_num_threads", 2))))
                except Exception:
                    pass
                from ultralytics import YOLO

                model_path, is_ncnn = self._resolve_yolo_model()
                if is_ncnn:
                    try:
                        self._yolo_model = YOLO(model_path, task="detect")
                        self.active_backend = "YOLOv8n-NCNN"
                        logger.info("Loaded YOLOv8n NCNN model from %s", model_path)
                        return
                    except Exception as ncnn_exc:
                        logger.warning(
                            "NCNN model at %s failed (%s) — falling back to PyTorch .pt",
                            model_path,
                            ncnn_exc,
                        )
                        pt_path = os.path.join(self._base_dir, "models", self.cfg.yolo_model_path)
                        if not os.path.exists(pt_path):
                            pt_path = self.cfg.yolo_model_path
                        self._yolo_model = YOLO(pt_path)
                        self.active_backend = "YOLOv8n"
                        logger.info("Loaded YOLOv8n PyTorch detector from %s", pt_path)
                        return
                else:
                    self._yolo_model = YOLO(model_path)
                    self.active_backend = "YOLOv8n"
                    logger.info("Loaded YOLOv8n person detector from %s", model_path)
                    return
            except Exception as exc:
                logger.info("YOLOv8n unavailable (%s) — enabling Demo-AI fallback.", exc)

        self.active_backend = "Demo-AI"

    def stop(self) -> None:
        self._running = False
        self._frame_event.set()
        self._wake_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def reset(self) -> None:
        with self._lock:
            self.cx_filter.reset()
            self.bh_filter.reset()
            self._reset_distance_locked()
            self._us_history.clear()
            self._last_distance_source = "NONE"
            self._last_distance_conf = 0.0
            self._last_bearing_deg = 0.0
            self._locked_cx = None
            self._locked_cy = None
            self._locked_bh = None
            self._locked_bw = None
            self._last_seen_time = None
            self._raw_visible = False
            self._track_hits = 0

    def _reset_distance_locked(self) -> None:
        self.dist_filter.reset()
        self._dist_trusted_m = None
        self._dist_jump_count = 0
        self._dist_jump_m = None
        self._person_min_log.clear()
        self._conflict = False
        self._conflict_clear = 0
        self._front_object = False
        self._width_agree = 0
        self._dist_debug = {}
        self._width_scale = 1.0

    def _update_distance_locked(
        self,
        bbox: Tuple[int, int, int, int],
        d1_front_cm: Optional[int],
        bearing_rad: float,
        focal: float,
        sensor_bypass: bool,
        now: float,
    ) -> None:
        """Runs the estimator, rejects single jumps and feeds the distance filter."""
        trusted = self._dist_trusted_m
        if trusted is not None and (now - self._dist_trusted_time) > DIST_HOLD_MAX_S:
            trusted = None
        est = analyze_distance(
            bbox,
            d1_front_cm=d1_front_cm,
            bearing_rad=bearing_rad,
            cfg=self.cfg,
            us_history=list(self._us_history),
            sensor_bypass=sensor_bypass,
            last_trusted_m=trusted,
            width_scale=self._width_scale,
        )
        self._update_conflict_locked(est, now)
        rejected = self._accept_distance_locked(est, now)
        if not rejected:
            self._last_distance_source = est.source
            self._last_distance_conf = est.confidence
            self._learn_width_locked(est, now)
        else:
            self._width_agree = 0
        self._dist_debug = {
            "candidate_source": est.source,
            "candidate_m": est.distance_m,
            "us_m": est.us_m,
            "ground_m": est.ground_m,
            "full_m": est.full_m,
            "width_m": est.width_m,
            "width_raw_m": est.width_raw_m,
            "person_min_m": est.person_min_m,
            "width_scale": self._width_scale,
            "us_verdict": est.us_verdict,
            "rejected": rejected,
            "sample_time": now,
        }

    def _update_conflict_locked(self, est: DistanceEstimate, now: float) -> None:
        """
        A front echo much closer than the camera places the person is another object or a false echo.
        The camera has to say so several times in a row; until then the cart must not drive on it.
        """
        self._person_min_log.append((now, est.person_min_m))
        closer = est.us_verdict == "CLOSER_THAN_PERSON" and est.us_m is not None
        if closer:
            self._conflict_us_m = float(est.us_m)
        camera_sure = len(self._person_min_log) == OBJECT_CONFIRM_RESULTS and all(
            now - t <= DIST_HOLD_MAX_S and near_m >= self._conflict_us_m + OBJECT_GAP_M
            for t, near_m in self._person_min_log
        )
        self._front_object = closer and camera_sure
        if closer and not camera_sure:
            self._conflict = True
            self._conflict_time = now
            self._conflict_clear = 0
        elif self._conflict:
            # A missing echo proves nothing: a sure camera, readings without a contradiction or
            # time end the wait
            if est.us_verdict not in ("NO_ECHO", "OFF_AXIS"):
                self._conflict_clear += 1
            if (
                camera_sure
                or self._conflict_clear >= CONFLICT_CLEAR_RESULTS
                or now - self._conflict_time > DIST_HOLD_MAX_S
            ):
                self._conflict = False

    def _accept_distance_locked(self, est: DistanceEstimate, now: float) -> str:
        """Feeds the distance filter. Returns why the candidate was rejected, or ""."""
        if est.source == "UNKNOWN":
            return ""
        raw_m = est.distance_m
        if est.source == "HOLD":
            self.dist_filter.update(raw_m, now)
            return ""
        pred_m, _ = self.dist_filter.predict(
            now, decay_tau=self.cfg.occlusion_decay_tau_s, max_horizon=self.cfg.track_predict_horizon_s
        )
        if pred_m is not None and abs(raw_m - pred_m) > DIST_JUMP_M:
            # Closer needs 2 results in a row, farther (the cart would speed up) needs 3, and they
            # have to agree with each other: 0.6, 3.9, 0.6 m confirm nothing
            farther = raw_m > pred_m
            same = (
                self._dist_jump_m is not None
                and abs(raw_m - self._dist_jump_m) <= DIST_JUMP_M
                and (self._dist_jump_m > pred_m) == farther
                and now - self._dist_jump_time <= DIST_HOLD_MAX_S
            )
            self._dist_jump_count = self._dist_jump_count + 1 if same else 1
            self._dist_jump_m = raw_m
            self._dist_jump_time = now
            if self._dist_jump_count < (3 if farther else 2):
                return "JUMP_FARTHER" if farther else "JUMP_CLOSER"
            self.dist_filter.reset()
        self._dist_jump_count = 0
        self._dist_jump_m = None
        self.dist_filter.update(raw_m, now)
        self._dist_trusted_m = raw_m
        self._dist_trusted_time = now
        return ""

    def _learn_width_locked(self, est: DistanceEstimate, now: float) -> None:
        """
        While another source is available, learn how far off the width is for this person and camera
        tilt, so that losing the ultrasound does not shift the distance. An echo that only the width
        itself confirms has to agree with it for a while: a short false echo must not teach it.
        """
        if est.width_m is None or est.width_raw_m is None or self._conflict or self._front_object:
            self._width_agree = 0
            return
        if est.source == "US" and est.full_m is None:
            self._width_agree += 1
            if self._width_agree < WIDTH_LEARN_RESULTS:
                return
        elif est.source not in ("US", "US+GROUND", "GROUND"):
            self._width_agree = 0
            return
        ratio = max(0.65, min(1.10, est.distance_m / max(0.10, est.width_raw_m)))
        self._width_scale += 0.10 * (ratio - self._width_scale)

    def get_result_info(self) -> Dict[str, Any]:
        """Number and age of the last finished inference (the picture was taken that long ago)."""
        with self._lock:
            return {"result_seq": self._completed_seq, "submitted_seq": self._submitted_seq}

    def _distance_fields_locked(self) -> Dict[str, Any]:
        return {
            "distance_conflict": self._conflict,
            "front_object": self._front_object,
            "track_hits": self._track_hits if self._raw_visible else 0,
            "distance_debug": dict(self._dist_debug),
        }

    def get_last_raw_bbox(self) -> Optional[Tuple[int, int, int, int]]:
        with self._lock:
            return self._last_raw_bbox

    def set_operating_mode(self, mode: str) -> None:
        with self._lock:
            self._operating_mode = mode
        self._wake_event.set()
        self._frame_event.set()

    def set_stream_active(self, active: bool) -> None:
        with self._lock:
            self._stream_active = bool(active)
        self._wake_event.set()
        self._frame_event.set()

    @staticmethod
    def _extract_torso_hist(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        pair = extract_dual_zone_hist(frame, bbox)
        return pair[0] if pair is not None else None

    def set_target_color_lock(self, enabled: bool) -> bool:
        """Locks or unlocks the clothing HSV profile on demand."""
        with self._lock:
            if not enabled:
                self._target_color_pair = None
                self._last_dual_pair = None
                self._last_color_match = 0.0
                return False
            if not self._raw_visible or self._latest_frame is None or self._last_raw_bbox is None:
                return False
            pair = extract_dual_zone_hist(self._latest_frame, self._last_raw_bbox)
            if pair is not None:
                self._last_dual_pair = pair
                self._target_color_pair = (
                    pair[0].copy(),
                    pair[1].copy() if pair[1] is not None else None,
                )
                self._last_color_match = 1.0
                return True
            return False

    def is_target_color_locked(self) -> bool:
        with self._lock:
            return self._target_color_pair is not None

    # --- Operator scanner API ---
    def start_operator_scan(
        self,
        name: str,
        duration_s: float = 4.5,
        calibrate_125m: bool = False,
    ) -> Dict[str, Any]:
        clean_name = name.strip()[:40]
        if not clean_name:
            return {"ok": False, "error": "Введіть ім'я людини перед скануванням."}
        now = time.monotonic()
        with self._lock:
            self._scan_active = True
            self._scan_name = clean_name
            self._scan_start_time = now
            self._scan_duration_s = max(1.0, min(10.0, float(duration_s)))
            self._scan_calibrate_125m = bool(calibrate_125m)
            self._scan_last_sample_time = 0.0
            self._scan_views = []
            self._scan_thumbs = []
            self._scan_box_heights = []
            self._scan_message = f"Сканування {clean_name} — повільно оберніться на 360°"
        self._wake_event.set()
        self._frame_event.set()
        logger.info("Started 360° operator scan for '%s' (%.1fs, calib=%s)", clean_name, duration_s, calibrate_125m)
        return {"ok": True, "scan": self.get_scan_status()}

    def cancel_operator_scan(self) -> None:
        with self._lock:
            self._scan_active = False
            self._scan_views = []
            self._scan_thumbs = []
            self._scan_box_heights = []
            self._scan_message = "Сканування скасовано"

    def get_scan_status(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            active = self._scan_active
            elapsed = max(0.0, now - self._scan_start_time) if active else 0.0
            dur = self._scan_duration_s
            progress = min(1.0, elapsed / dur) if active and dur > 0 else 0.0
            return {
                "active": active,
                "name": self._scan_name,
                "elapsed_s": round(elapsed, 2),
                "duration_s": round(dur, 2),
                "remaining_s": round(max(0.0, dur - elapsed), 1) if active else 0.0,
                "progress": round(progress, 3),
                "views_captured": len(self._scan_views),
                "max_views": OperatorDatabase.MAX_VIEWS,
                "message": self._scan_message,
            }

    def _process_scan_step(
        self,
        frame: np.ndarray,
        raw_bbox: Optional[Tuple[int, int, int, int]],
        now: float,
    ) -> None:
        finished_payload = None
        calibrate_bh: Optional[int] = None

        with self._lock:
            if not self._scan_active:
                return
            elapsed = now - self._scan_start_time
            if raw_bbox is not None and (now - self._scan_last_sample_time) >= 0.35:
                if len(self._scan_views) < OperatorDatabase.MAX_VIEWS:
                    pair = extract_dual_zone_hist(frame, raw_bbox)
                    if pair is not None:
                        self._scan_views.append(pair)
                        self._scan_last_sample_time = now
                        bh = max(20, int(raw_bbox[3] - raw_bbox[1]))
                        self._scan_box_heights.append(bh)
                        # Capture up to 3 evenly spaced thumbnails (1st, 4th, 7th view)
                        if len(self._scan_thumbs) < OperatorDatabase.MAX_THUMBS and len(self._scan_views) in (1, 4, 7):
                            thumb = make_person_thumbnail(frame, raw_bbox)
                            if thumb:
                                self._scan_thumbs.append(thumb)

            if elapsed >= self._scan_duration_s or len(self._scan_views) >= OperatorDatabase.MAX_VIEWS:
                self._scan_active = False
                if self._scan_views:
                    if not self._scan_thumbs and raw_bbox is not None:
                        t = make_person_thumbnail(frame, raw_bbox)
                        if t:
                            self._scan_thumbs.append(t)
                    finished_payload = (
                        self._scan_name,
                        list(self._scan_views),
                        list(self._scan_thumbs),
                    )
                    if self._scan_calibrate_125m and self._scan_box_heights:
                        sorted_bh = sorted(self._scan_box_heights)
                        calibrate_bh = sorted_bh[len(sorted_bh) // 2]
                    self._scan_message = (
                        f"Збережено '{self._scan_name}' ({len(self._scan_views)} ракурсів)"
                    )
                else:
                    self._scan_message = "Сканування завершено: людину не знайдено у кадрі"
                self._scan_views = []
                self._scan_thumbs = []
                self._scan_box_heights = []

        if finished_payload is not None:
            op_name, views, thumbs = finished_payload
            self.operator_db.add_operator(op_name, views, thumbs)
            logger.info("360° scan saved operator '%s' (%d views, %d thumbs)", op_name, len(views), len(thumbs))
            if calibrate_bh is not None and self._on_scan_calibrate is not None:
                try:
                    self._on_scan_calibrate(calibrate_bh)
                except Exception as exc:
                    logger.warning("Scan 1.25m auto-calibration callback failed: %s", exc)

    def get_thermal_status(self) -> Tuple[float, str, float]:
        """Returns (cpu_temp_c, thermal_state, target_ai_fps)."""
        now = time.monotonic()
        need_poll = False
        with self._lock:
            if now - self._last_temp_check >= 1.5:
                self._last_temp_check = now
                need_poll = True
        if need_poll:
            temp_now = read_cpu_temperature_c()
            mask = read_throttled_bitmask()
            with self._lock:
                self.cpu_temp_c = temp_now
                self.throttled_hex = hex(mask)
                self.undervoltage_now = bool(mask & 0x1)

        with self._lock:
            temp = self.cpu_temp_c
            mode = self._operating_mode
            stream_active = self._stream_active
            scan_active = self._scan_active

            warn_c = getattr(self.cfg, "thermal_warn_c", 70.0)
            prot_c = getattr(self.cfg, "thermal_protect_c", 78.0)
            if scan_active:
                state = "SCAN_ACTIVE"
                ai_fps = 10.0
            elif mode == "STOP" and not stream_active:
                state = "SLEEP_IDLE"
                ai_fps = 0.0
            elif mode != "AUTO":
                state = "ECO_IDLE"
                ai_fps = getattr(self.cfg, "ai_max_fps_idle", 0.8)
            elif temp >= prot_c:
                state = "THERMAL_PROTECT"
                ai_fps = getattr(self.cfg, "ai_max_fps_protect", 3.5)
            elif temp >= warn_c:
                state = "THERMAL_ECO"
                ai_fps = getattr(self.cfg, "ai_max_fps_eco", 6.0)
            else:
                state = "NORMAL"
                ai_fps = getattr(self.cfg, "ai_max_fps_normal", 12.0)
            self.thermal_state = state
        return temp, state, float(ai_fps)

    def _run_raw_inference(
        self,
        frame: np.ndarray,
        demo_bbox: Optional[Tuple[int, int, int, int]],
        locked_cx: Optional[float],
        locked_cy: Optional[float],
        target_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
        scan_active: bool = False,
    ) -> Tuple[
        Optional[Tuple[int, int, int, int]],
        float,
        str,
        Optional[Tuple[np.ndarray, Optional[np.ndarray]]],
        float,
        Optional[Dict[str, Any]],
    ]:
        h, w = frame.shape[:2]
        raw_bbox: Optional[Tuple[int, int, int, int]] = None
        conf: float = 0.0
        det_label: str = self.active_backend
        best_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None
        best_sim: float = 0.0
        best_op: Optional[Dict[str, Any]] = None

        min_sim = float(getattr(self.cfg, "min_color_similarity", 0.35))
        whitelist_enforced = (
            (not scan_active)
            and self.operator_db.whitelist_only
            and self.operator_db.count() > 0
        )
        has_registered_ops = self.operator_db.count() > 0

        def _evaluate_candidate(cand_box: Tuple[int, int, int, int], c_val: float):
            bx = (cand_box[0] + cand_box[2]) * 0.5
            by = (cand_box[1] + cand_box[3]) * 0.5
            on_track = False
            if locked_cx is not None and locked_cy is not None:
                dist_penalty = math.hypot(bx - locked_cx, by - locked_cy) / float(w)
                score = c_val - 0.75 * dist_penalty
                # Between two results (~85 ms) the tracked person cannot jump across the frame, while
                # clothes colour is a weak cue: a somewhat lower similarity is enough on the old spot.
                on_track = dist_penalty <= 0.12
                score += 0.60 * max(0.0, 1.0 - dist_penalty / 0.25)
            else:
                score = c_val * ((cand_box[3] - cand_box[1]) / float(h))

            cand_pair = None
            sim = 0.0
            matched_op = None

            need_hist = (target_pair is not None) or has_registered_ops
            accept_sim = min_sim * 0.7 if on_track else min_sim
            if need_hist and not scan_active:
                cand_pair = extract_dual_zone_hist(frame, cand_box)
                if cand_pair is not None:
                    if target_pair is not None:
                        sim = compare_dual_zone_pair(target_pair, cand_pair)
                        if sim < accept_sim:
                            return None
                        score = score * 0.45 + sim * 0.65
                    if has_registered_ops:
                        op_info, op_sim = self.operator_db.match_candidate(cand_pair)
                        if op_info is not None and op_sim >= accept_sim:
                            matched_op = op_info
                            if target_pair is None:
                                sim = op_sim
                                # Additive bonus so a registered operator wins over bystanders
                                score = score + 0.35 + op_sim * 0.45
                        elif whitelist_enforced:
                            return None
                elif target_pair is not None or whitelist_enforced:
                    return None
            return score, cand_pair, sim, matched_op

        # YOLOv8n (NCNN or PyTorch) on real camera frames
        if self._yolo_model is not None and demo_bbox is None:
            try:
                results = self._yolo_model.predict(
                    frame,
                    classes=[0],
                    conf=self.cfg.yolo_conf_threshold,
                    imgsz=self.cfg.yolo_imgsz,
                    verbose=False,
                )
                best_box = None
                best_score = -1.0
                for r in results:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    boxes_xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for coords, c_val in zip(boxes_xyxy, confs):
                        cand_box = (
                            int(coords[0]),
                            int(coords[1]),
                            int(coords[2]),
                            int(coords[3]),
                        )
                        c = float(c_val)
                        ev = _evaluate_candidate(cand_box, c)
                        if ev is None:
                            continue
                        score, cand_pair, sim, matched_op = ev
                        if score > best_score:
                            best_score = score
                            best_box = cand_box
                            conf = c
                            best_pair = cand_pair
                            best_sim = sim
                            best_op = matched_op
                raw_bbox = best_box
            except Exception as exc:
                logger.debug("YOLOv8n inference error: %s", exc)

        # Synthetic demo bbox fallback
        if raw_bbox is None and demo_bbox is not None:
            ev = _evaluate_candidate(demo_bbox, 0.94)
            if ev is not None:
                _, best_pair, best_sim, best_op = ev
                raw_bbox = demo_bbox
                conf = 0.94
            det_label = f"{self.active_backend} (Demo)"

        return raw_bbox, conf, det_label, best_pair, best_sim, best_op

    def _apply_inference_output(
        self,
        raw_bbox: Optional[Tuple[int, int, int, int]],
        conf: float,
        det_label: str,
        sample_time: float,
        seq: int,
        best_pair: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
        best_sim: float = 0.0,
        best_op: Optional[Dict[str, Any]] = None,
        d1_front_cm: Optional[int] = None,
        sensor_bypass: bool = False,
    ) -> None:
        with self._lock:
            self._last_det_label = det_label
            if raw_bbox is not None:
                self._last_raw_bbox = raw_bbox
                self._last_dual_pair = best_pair
                self._last_color_match = round(best_sim, 2) if best_pair is not None else 0.0
                if best_op is not None:
                    self._last_op_id = best_op["id"]
                    self._last_op_name = best_op["name"]
                    self._last_op_thumb = best_op["thumb"]
                else:
                    self._last_op_id = ""
                    self._last_op_name = ""
                    self._last_op_thumb = ""

                x1, y1, x2, y2 = raw_bbox
                raw_cx = (x1 + x2) * 0.5
                raw_cy = (y1 + y2) * 0.5
                raw_bw = max(10.0, float(x2 - x1))
                raw_bh = max(20.0, float(y2 - y1))
                self._last_raw_bh = int(round(raw_bh))

                aspect_ratio = raw_bw / raw_bh
                frame_h = self.cfg.frame_height
                frame_w = self.cfg.frame_width
                unclipped = (y1 > 6 and y2 < frame_h - 6)
                clipped_near = (y1 <= 6 or y2 >= frame_h - 6)
                if unclipped and aspect_ratio > 0.65:
                    self._last_posture_state = "CROUCHED"
                elif clipped_near:
                    self._last_posture_state = "CLIPPED_NEAR"
                else:
                    self._last_posture_state = "STANDING"

                if (
                    self._last_seen_time is not None
                    and (sample_time - self._last_seen_time) > self.cfg.target_lost_timeout_s
                ):
                    self.cx_filter.reset()
                    self.bh_filter.reset()
                    self._reset_distance_locked()
                    self._locked_cy = None
                    self._locked_bw = None

                filt_cx, _ = self.cx_filter.update(raw_cx, sample_time)
                filt_bh, _ = self.bh_filter.update(raw_bh, sample_time)

                focal = compute_camera_focal_px(frame_w, float(getattr(self.cfg, "camera_hfov_deg", 53.5)))
                bearing_rad = compute_bearing_rad(filt_cx, frame_w, focal)
                self._update_distance_locked(
                    raw_bbox, d1_front_cm, bearing_rad, focal, sensor_bypass, sample_time
                )
                self._last_bearing_deg = round(math.degrees(bearing_rad), 2)

                alpha_aux = 0.65
                if self._locked_cy is None or self._locked_bw is None:
                    self._locked_cy = raw_cy
                    self._locked_bw = raw_bw
                else:
                    self._locked_cy = alpha_aux * raw_cy + (1.0 - alpha_aux) * self._locked_cy
                    self._locked_bw = alpha_aux * raw_bw + (1.0 - alpha_aux) * self._locked_bw

                self._locked_cx = filt_cx
                self._locked_bh = filt_bh
                self._last_conf = conf
                self._last_seen_time = sample_time
                self._raw_visible = True
                self._track_hits += 1
            else:
                self._raw_visible = False
                self._track_hits = 0
                self._last_raw_bbox = None
                self._last_dual_pair = None
                self._last_color_match = 0.0
                self._last_op_id = ""
                self._last_op_name = ""
                self._last_op_thumb = ""

            self._completed_seq = seq
            self._result_event.set()

    def _inference_worker(self) -> None:
        last_seq = 0
        while self._running:
            self._frame_event.wait(timeout=0.10)
            if not self._running:
                break

            with self._lock:
                if self._latest_frame is None or self._submitted_seq == last_seq:
                    self._frame_event.clear()
                    continue
                frame = self._latest_frame
                demo_bbox = self._latest_demo_bbox
                sample_time = self._latest_frame_time
                seq = self._submitted_seq
                locked_cx = self._locked_cx
                locked_cy = self._locked_cy
                target_pair = self._target_color_pair
                scan_active = self._scan_active
                d1_front_cm = self._latest_d1_front_cm
                sensor_bypass = self._latest_sensor_bypass
                self._frame_event.clear()

            # Sleep AI completely in SLEEP_IDLE (STOP + no viewer + no scan) on real camera
            if demo_bbox is None and self._yolo_model is not None and not scan_active:
                _, t_state, target_ai_fps = self.get_thermal_status()
                if t_state == "SLEEP_IDLE" or target_ai_fps <= 0.0:
                    last_seq = seq
                    with self._lock:
                        self._completed_seq = seq
                        self._result_event.set()
                    self._wake_event.clear()
                    self._wake_event.wait(timeout=0.15)
                    continue

            last_seq = seq
            t_infer_start = time.monotonic()
            raw_bbox, conf, det_label, best_pair, best_sim, best_op = self._run_raw_inference(
                frame,
                demo_bbox,
                locked_cx,
                locked_cy,
                target_pair=target_pair,
                scan_active=scan_active,
            )
            if scan_active:
                self._process_scan_step(frame, raw_bbox, time.monotonic())
            self._apply_inference_output(
                raw_bbox,
                conf,
                det_label,
                sample_time,
                seq,
                best_pair=best_pair,
                best_sim=best_sim,
                best_op=best_op,
                d1_front_cm=d1_front_cm,
                sensor_bypass=sensor_bypass,
            )

            # Thermal throttling and eco pacing on real camera frames (interruptible on mode/scan/stop)
            if demo_bbox is None and self._yolo_model is not None:
                _, _, target_ai_fps = self.get_thermal_status()
                if target_ai_fps > 0.0:
                    min_period = 1.0 / max(0.4, target_ai_fps)
                    elapsed_infer = time.monotonic() - t_infer_start
                    if elapsed_infer < min_period:
                        self._wake_event.clear()
                        self._wake_event.wait(timeout=min_period - elapsed_infer)

    def _build_current_result(self, w: int, h: int, now: float) -> DetectionResult:
        with self._lock:
            det_label = self._last_det_label
            last_seen = self._last_seen_time
            raw_visible = self._raw_visible
            is_locked = (self._target_color_pair is not None) or (
                self.operator_db.whitelist_only and self.operator_db.count() > 0
            )

            if last_seen is None:
                return DetectionResult(
                    detected=False,
                    detector_name=det_label,
                    target_locked=is_locked,
                )

            elapsed_since_seen = max(0.0, now - last_seen)

            if raw_visible and elapsed_since_seen <= self.cfg.detection_stale_timeout_s:
                pred_cx, vx = self.cx_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.track_predict_horizon_s,
                )
                pred_bh, v_bh = self.bh_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.track_predict_horizon_s,
                )
                cx_val = pred_cx if pred_cx is not None else (self._locked_cx or w * 0.5)
                bh_val = pred_bh if pred_bh is not None else (self._locked_bh or 200.0)
                cy_val = self._locked_cy if self._locked_cy is not None else h * 0.5
                bw_val = self._locked_bw if self._locked_bw is not None else bh_val * 0.42

                cx_int = int(max(0, min(w - 1, round(cx_val))))
                cy_int = int(max(0, min(h - 1, round(cy_val))))
                bh_int = int(max(20, min(h, round(bh_val))))
                bw_int = int(max(10, min(w, round(bw_val))))

                sx1 = max(0, cx_int - bw_int // 2)
                sy1 = max(0, cy_int - bh_int // 2)
                sx2 = min(w - 1, cx_int + bw_int // 2)
                sy2 = min(h - 1, cy_int + bh_int // 2)
                pred_d, v_dist = self.dist_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.track_predict_horizon_s,
                )
                dist_m = round(max(0.20, min(12.0, pred_d)), 2) if pred_d is not None else 0.0
                focal = compute_camera_focal_px(w, float(getattr(self.cfg, "camera_hfov_deg", 53.5)))
                bearing_deg = round(math.degrees(compute_bearing_rad(cx_val, w, focal)), 2)

                return DetectionResult(
                    detected=True,
                    cx=cx_int,
                    cy=cy_int,
                    box_height=bh_int,
                    box_width=bw_int,
                    bbox=(sx1, sy1, sx2, sy2),
                    confidence=round(self._last_conf, 2),
                    distance_m=dist_m,
                    distance_source=self._last_distance_source,
                    distance_confidence=round(self._last_distance_conf, 2),
                    bearing_deg=bearing_deg,
                    v_distance_mps=round(v_dist, 3),
                    detector_name=det_label,
                    vx=round(vx, 2),
                    v_box_height=round(v_bh, 2),
                    occluded=False,
                    target_locked=is_locked,
                    color_match=self._last_color_match,
                    posture_state=self._last_posture_state,
                    raw_box_height=self._last_raw_bh or bh_int,
                    operator_id=self._last_op_id,
                    operator_name=self._last_op_name,
                    operator_thumb=self._last_op_thumb,
                    **self._distance_fields_locked(),
                )

            if elapsed_since_seen < self.cfg.target_lost_timeout_s:
                pred_cx, vx = self.cx_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.target_lost_timeout_s,
                )
                pred_bh, v_bh = self.bh_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.target_lost_timeout_s,
                )
                pred_d, v_dist = self.dist_filter.predict(
                    now,
                    decay_tau=self.cfg.occlusion_decay_tau_s,
                    max_horizon=self.cfg.target_lost_timeout_s,
                )
                cx_val = pred_cx if pred_cx is not None else (self._locked_cx or w * 0.5)
                bh_val = pred_bh if pred_bh is not None else (self._locked_bh or 200.0)
                cy_val = self._locked_cy if self._locked_cy is not None else h * 0.5
                bw_val = self._locked_bw if self._locked_bw is not None else bh_val * 0.42

                cx_int = int(max(0, min(w - 1, round(cx_val))))
                cy_int = int(max(0, min(h - 1, round(cy_val))))
                bh_int = int(max(20, min(h, round(bh_val))))
                bw_int = int(max(10, min(w, round(bw_val))))

                sx1 = max(0, cx_int - bw_int // 2)
                sy1 = max(0, cy_int - bh_int // 2)
                sx2 = min(w - 1, cx_int + bw_int // 2)
                sy2 = min(h - 1, cy_int + bh_int // 2)
                dist_m = round(max(0.20, min(12.0, pred_d)), 2) if pred_d is not None else 0.0
                focal = compute_camera_focal_px(w, float(getattr(self.cfg, "camera_hfov_deg", 53.5)))
                bearing_deg = round(math.degrees(compute_bearing_rad(cx_val, w, focal)), 2)
                decay = math.exp(-elapsed_since_seen / max(0.05, self.cfg.occlusion_decay_tau_s))

                return DetectionResult(
                    detected=False,
                    cx=cx_int,
                    cy=cy_int,
                    box_height=bh_int,
                    box_width=bw_int,
                    bbox=(sx1, sy1, sx2, sy2),
                    confidence=round(self._last_conf * decay, 2),
                    distance_m=dist_m,
                    distance_source=self._last_distance_source,
                    distance_confidence=round(self._last_distance_conf * decay, 2),
                    bearing_deg=bearing_deg,
                    v_distance_mps=round(v_dist, 3),
                    detector_name=det_label,
                    vx=round(vx, 2),
                    v_box_height=round(v_bh, 2),
                    occluded=True,
                    target_locked=is_locked,
                    color_match=self._last_color_match,
                    posture_state=self._last_posture_state,
                    raw_box_height=self._last_raw_bh or bh_int,
                    operator_id=self._last_op_id,
                    operator_name=self._last_op_name,
                    operator_thumb=self._last_op_thumb,
                    **self._distance_fields_locked(),
                )

            self.cx_filter.reset()
            self.bh_filter.reset()
            self._reset_distance_locked()
            self._last_distance_source = "NONE"
            self._last_distance_conf = 0.0
            self._last_bearing_deg = 0.0
            self._locked_cx = None
            self._locked_cy = None
            self._locked_bh = None
            self._locked_bw = None
            self._last_raw_bbox = None
            self._last_dual_pair = None
            self._last_color_match = 0.0
            self._last_posture_state = "STANDING"
            self._last_op_id = ""
            self._last_op_name = ""
            self._last_op_thumb = ""
            return DetectionResult(
                detected=False,
                detector_name=det_label,
                occluded=False,
                target_locked=is_locked,
            )

    def detect(
        self,
        frame: np.ndarray,
        demo_bbox: Optional[Tuple[int, int, int, int]] = None,
        now: Optional[float] = None,
        d1_front_cm: Optional[int] = None,
        sensor_bypass: bool = False,
        us_seq: Optional[int] = None,
    ) -> DetectionResult:
        """`us_seq` is the <STAT> counter: a reading is stored once, not on every camera frame."""
        if now is None:
            now = time.monotonic()
        h, w = frame.shape[:2]

        with self._lock:
            self._latest_frame = frame
            self._latest_demo_bbox = demo_bbox
            self._latest_frame_time = now
            self._latest_d1_front_cm = d1_front_cm
            self._latest_sensor_bypass = bool(sensor_bypass)
            if d1_front_cm is not None and (us_seq is None or us_seq != self._us_last_seq):
                self._us_last_seq = us_seq
                self._us_history.append(int(d1_front_cm))
            self._submitted_seq += 1
            target_seq = self._submitted_seq
            self._result_event.clear()
        self._frame_event.set()

        if demo_bbox is not None or self._completed_seq == 0 or self._yolo_model is None:
            deadline = time.monotonic() + 0.150
            while self._completed_seq < target_seq and time.monotonic() < deadline:
                self._result_event.wait(timeout=0.005)

        return self._build_current_result(w, h, now)


def draw_hud_overlay(
    frame: np.ndarray,
    det: DetectionResult,
    mode: str,
    left_pwm: int,
    right_pwm: int,
    sensors_cm: Tuple[int, int, int, int],
    fps: float,
    camera_source: str,
    status_reason: str,
    cfg: CartConfig = CONFIG,
) -> np.ndarray:
    """
    Draws the video HUD: deadband guides and crosshair, left/right thrust bars, trajectory
    arc, target box with distance and safety badges. Telemetry pills and the STOP stamp are
    rendered in HTML/CSS, not here.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    center_x, center_y = w // 2, h // 2

    # Crosshair and deadband guides
    db = cfg.steer_deadband_px
    cv2.line(out, (center_x - db, 42), (center_x - db, h - 42), (80, 80, 80), 1, cv2.LINE_AA)
    cv2.line(out, (center_x + db, 42), (center_x + db, h - 42), (80, 80, 80), 1, cv2.LINE_AA)
    cv2.drawMarker(
        out, (center_x, center_y), (170, 170, 170), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA
    )

    # Trajectory arc
    net_fwd = max(0.0, float(left_pwm + right_pwm) * 0.5)
    diff_steer = float(left_pwm - right_pwm) * 0.5
    if abs(left_pwm) > 0 or abs(right_pwm) > 0:
        arc_len_px = max(48, min(190, int(48 + (net_fwd / 185.0) * 140)))
        arc_pts = []
        steps = 10
        base_y = h - 32
        for i in range(steps + 1):
            t = i / float(steps)
            px = int(round(center_x + (diff_steer / 135.0) * 140.0 * (t * t)))
            py = int(round(base_y - arc_len_px * t))
            px = max(24, min(w - 24, px))
            arc_pts.append((px, py))
        arc_color = (80, 230, 100) if net_fwd > 10 else (255, 190, 50)
        pts_arr = np.array(arc_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts_arr], False, arc_color, 2, cv2.LINE_AA)
        cv2.circle(out, arc_pts[-1], 4, arc_color, -1, cv2.LINE_AA)

    # Left/right thrust bars
    bar_h_max = 148
    bar_bottom = h - 42
    for bx, pwm_val in ((8, left_pwm), (w - 18, right_pwm)):
        cv2.rectangle(out, (bx, bar_bottom - bar_h_max), (bx + 10, bar_bottom), (36, 36, 42), -1)
        fill_h = int(round((min(255, abs(pwm_val)) / 255.0) * bar_h_max))
        if fill_h > 0:
            b_color = (80, 225, 115) if pwm_val >= 0 else (75, 145, 255)
            cv2.rectangle(out, (bx + 1, bar_bottom - fill_h), (bx + 9, bar_bottom), b_color, -1)

    # Target box, distance and safety badges
    if det.detected or (det.occluded and det.box_height > 20):
        x1, y1, x2, y2 = det.bbox
        if det.occluded and not det.detected:
            box_color = (0, 190, 255)
        elif cfg.target_distance_min_m <= det.distance_m <= cfg.target_distance_max_m:
            box_color = (80, 230, 100)
        elif det.distance_m > cfg.target_distance_max_m:
            box_color = (245, 200, 60)
        else:
            box_color = (60, 140, 255)

        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

        clen = min(18, max(4, (x2 - x1) // 4), max(4, (y2 - y1) // 4))
        for px, py, dx, dy in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(out, (px, py), (px + dx * clen, py), box_color, 3, cv2.LINE_AA)
            cv2.line(out, (px, py), (px, py + dy * clen), box_color, 3, cv2.LINE_AA)

        cv2.line(out, (center_x, center_y), (det.cx, det.cy), box_color, 2, cv2.LINE_AA)
        cv2.circle(out, (det.cx, det.cy), 5, (0, 255, 255), -1, cv2.LINE_AA)

        if det.occluded and not det.detected:
            tag = "HOLD"
        elif det.operator_name:
            tag = f"ID:{det.operator_name.encode('ascii', 'ignore').decode() or 'OP'} {det.confidence:.0%}"
        else:
            tag = f"PERSON {det.confidence:.0%}"
        src_tag = det.distance_source or "NONE"
        conf_pct = int(round(det.distance_confidence * 100))
        label = f"{tag} | {det.distance_m:.2f}m {src_tag} {conf_pct}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ly = max(y1 - 8, th + 16)
        cv2.rectangle(out, (x1, ly - th - 6), (x1 + tw + 10, ly + 4), (18, 20, 26), -1)
        cv2.putText(
            out,
            label,
            (x1 + 5, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            box_color,
            1,
            cv2.LINE_AA,
        )

        badges = []
        if det.target_locked:
            badges.append(f"[RE-ID {int(round(det.color_match * 100))}%]")
        if det.posture_state == "CROUCHED":
            badges.append("[CROUCH HOLD]")
        elif det.posture_state == "CLIPPED_NEAR":
            badges.append("[CLIPPED]")
        if "TTC" in status_reason:
            badges.append("[TTC BRAKE]")
        if badges:
            badge_str = " ".join(badges)
            by_pos = min(h - 14, y2 + 16)
            cv2.rectangle(out, (x1, by_pos - 14), (x1 + len(badge_str) * 8 + 10, by_pos + 4), (18, 20, 26), -1)
            cv2.putText(
                out,
                badge_str,
                (x1 + 4, by_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    return out
