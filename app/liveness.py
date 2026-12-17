import threading
import time

import cv2
import mediapipe as mp
import numpy as np

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
NOSE_TIP = 1
CHEEK_A = 234
CHEEK_B = 454

CHALLENGES = {
    "BLINK": "دو بار آرام پلک بزنید",
    "TURN_LEFT": "سر خود را کمی به سمت چپ بچرخانید و برگردانید",
    "TURN_RIGHT": "سر خود را کمی به سمت راست بچرخانید و برگردانید",
}

_MESH = None
_MESH_LOCK = threading.Lock()


def _get_mesh():
    global _MESH
    if _MESH is None:
        _MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
    return _MESH


def _calc_ear(pts: np.ndarray) -> float:
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    return float((v1 + v2) / (2.0 * h + 1e-12))


def analyze_frame(frame_bgr: np.ndarray) -> dict:
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    with _MESH_LOCK:
        res = _get_mesh().process(rgb)

    if not res.multi_face_landmarks:
        return {
            "face_found": False,
            "ear": 0.0,
            "yaw_offset": 0.0,
            "sharpness": sharpness,
        }

    lms = res.multi_face_landmarks[0].landmark
    coords = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

    left_ear = _calc_ear(coords[LEFT_EYE])
    right_ear = _calc_ear(coords[RIGHT_EYE])
    avg_ear = (left_ear + right_ear) / 2.0

    # raw unflipped frame: turning user's own left pushes nose toward larger x
    x_min = float(min(coords[CHEEK_A, 0], coords[CHEEK_B, 0]))
    x_max = float(max(coords[CHEEK_A, 0], coords[CHEEK_B, 0]))
    center_x = (x_min + x_max) / 2.0
    half_width = max((x_max - x_min) / 2.0, 1.0)
    yaw_offset = float((coords[NOSE_TIP, 0] - center_x) / half_width)

    return {
        "face_found": True,
        "ear": round(avg_ear, 4),
        "yaw_offset": round(yaw_offset, 4),
        "sharpness": round(sharpness, 2),
    }


def has_face(frame_bgr: np.ndarray) -> bool:
    return bool(analyze_frame(frame_bgr)["face_found"])


def _pick_pad_indices(valid_stats: list[tuple[int, dict]], k: int = 3) -> list[int]:
    if not valid_stats:
        return []
    # prefer frames with open eyes so natural blink does not hurt pad score
    ears = [s["ear"] for _, s in valid_stats]
    med_ear = float(np.median(ears))
    open_candidates = [(i, s) for i, s in valid_stats if s["ear"] >= med_ear * 0.90]
    pool = open_candidates if len(open_candidates) >= k else valid_stats
    if len(pool) <= k:
        return [i for i, _ in pool]
    picks = np.linspace(0, len(pool) - 1, k, dtype=int)
    return [pool[p][0] for p in picks]


def _pick_verify_index(valid_stats: list[tuple[int, dict]]) -> int:
    ears = [s["ear"] for _, s in valid_stats]
    med_ear = float(np.median(ears))
    open_pool = [(i, s) for i, s in valid_stats if s["ear"] >= med_ear * 0.85]
    pool = open_pool if open_pool else valid_stats
    # choose most frontal and sharpest frame
    best = min(pool, key=lambda item: (abs(item[1]["yaw_offset"]), -item[1]["sharpness"]))
    return best[0]


def evaluate_liveness(frames_bgr: list[np.ndarray], challenge: str) -> dict:
    t0 = time.perf_counter()
    valid_stats: list[tuple[int, dict]] = []
    for idx, frame in enumerate(frames_bgr):
        st = analyze_frame(frame)
        if st["face_found"]:
            valid_stats.append((idx, st))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    min_required = min(5, max(1, len(frames_bgr)))
    if len(valid_stats) < min_required:
        return {
            "face_detected": False,
            "liveness_ok": False,
            "frames_total": len(frames_bgr),
            "frames_with_face": len(valid_stats),
            "pad_indices": [],
            "verify_index": 0,
            "metrics": {},
            "latency_ms": latency_ms,
        }

    ears = np.array([s["ear"] for _, s in valid_stats], dtype=np.float32)
    yaws = np.array([s["yaw_offset"] for _, s in valid_stats], dtype=np.float32)

    baseline_ear = float(np.percentile(ears, 85))
    min_ear = float(np.min(ears))
    ear_drop = float(baseline_ear - min_ear)
    min_yaw = float(np.min(yaws))
    max_yaw = float(np.max(yaws))
    yaw_range = float(max_yaw - min_yaw)

    if challenge == "BLINK":
        liveness_ok = (
            baseline_ear >= 0.18
            and ear_drop >= 0.045
            and (min_ear < baseline_ear * 0.72 or min_ear < 0.20)
        )
    elif challenge == "TURN_LEFT":
        liveness_ok = max_yaw >= 0.20 and yaw_range >= 0.12
    elif challenge == "TURN_RIGHT":
        liveness_ok = min_yaw <= -0.20 and yaw_range >= 0.12
    else:
        liveness_ok = False

    return {
        "face_detected": True,
        "liveness_ok": bool(liveness_ok),
        "frames_total": len(frames_bgr),
        "frames_with_face": len(valid_stats),
        "pad_indices": _pick_pad_indices(valid_stats, k=3),
        "verify_index": _pick_verify_index(valid_stats),
        "metrics": {
            "baseline_ear": round(baseline_ear, 4),
            "min_ear": round(min_ear, 4),
            "ear_drop": round(ear_drop, 4),
            "min_yaw": round(min_yaw, 4),
            "max_yaw": round(max_yaw, 4),
            "yaw_range": round(yaw_range, 4),
        },
        "latency_ms": latency_ms,
    }
