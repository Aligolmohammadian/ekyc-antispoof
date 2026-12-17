import threading
import time

import numpy as np
from deepface import DeepFace

from app.config import DETECTOR_BACKEND

DF_LOCK = threading.Lock()


def score_frame(frame_bgr: np.ndarray) -> dict:
    with DF_LOCK:
        faces = DeepFace.extract_faces(
            img_path=frame_bgr,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            anti_spoofing=True,
        )

    if not faces:
        raise RuntimeError("deepface returned no face entry")

    first = faces[0]
    if "is_real" not in first:
        raise RuntimeError("antispoofing output missing 'is_real'; check torch installation")

    is_real = bool(first["is_real"])
    raw_score = float(first.get("antispoof_score", 0.0))
    # fasnet returns confidence of predicted class; convert to p(real)
    real_score = raw_score if is_real else (1.0 - raw_score)
    real_score = float(np.clip(real_score, 0.0, 1.0))

    return {
        "is_real": is_real,
        "raw_score": round(raw_score, 4),
        "real_score": round(real_score, 4),
        "face_conf": round(float(first.get("confidence", 0.0) or 0.0), 4),
    }


def evaluate_pad(frames_bgr: list[np.ndarray], indices: list[int]) -> dict:
    t0 = time.perf_counter()
    per_frame = []
    for idx in indices:
        per_frame.append({"frame_idx": int(idx), **score_frame(frames_bgr[idx])})

    scores = [item["real_score"] for item in per_frame]
    median_score = float(np.median(scores)) if scores else 0.0
    min_score = float(np.min(scores)) if scores else 0.0
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "pad_score": round(median_score, 4),
        "min_pad_score": round(min_score, 4),
        "per_frame": per_frame,
        "latency_ms": latency_ms,
    }
