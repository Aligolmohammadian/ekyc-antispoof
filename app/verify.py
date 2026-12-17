import json
import os
import time

import numpy as np
from cryptography.fernet import Fernet
from deepface import DeepFace

from app.antispoof import DF_LOCK
from app.config import DATA_DIR, DETECTOR_BACKEND, FACE_MODEL, KEY_PATH

_CIPHER: Fernet | None = None


def _get_cipher() -> Fernet:
    global _CIPHER
    if _CIPHER is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not KEY_PATH.exists():
            KEY_PATH.write_bytes(Fernet.generate_key())
            try:
                os.chmod(KEY_PATH, 0o600)
            except OSError:
                pass
        _CIPHER = Fernet(KEY_PATH.read_bytes().strip())
    return _CIPHER


def extract_embedding(frame_bgr: np.ndarray, model_name: str | None = None) -> np.ndarray:
    target_model = model_name or FACE_MODEL
    with DF_LOCK:
        reps = DeepFace.represent(
            img_path=frame_bgr,
            model_name=target_model,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
        )
    if not reps or "embedding" not in reps[0]:
        raise RuntimeError("failed to extract face embedding")
    return np.asarray(reps[0]["embedding"], dtype=np.float32)


def encrypt_embedding(emb: np.ndarray) -> bytes:
    raw = json.dumps(emb.tolist(), separators=(",", ":")).encode("utf-8")
    return _get_cipher().encrypt(raw)


def decrypt_embedding(token: bytes) -> np.ndarray:
    raw = _get_cipher().decrypt(token)
    return np.asarray(json.loads(raw.decode("utf-8")), dtype=np.float32)


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom < 1e-12:
        return 1.0
    sim = float(np.dot(u, v) / denom)
    return float(np.clip(1.0 - sim, 0.0, 2.0))


def verify_against_encrypted(
    frame_bgr: np.ndarray,
    embedding_enc: bytes,
    model_name: str | None = None,
) -> dict:
    t0 = time.perf_counter()
    live_emb = extract_embedding(frame_bgr, model_name=model_name)
    ref_emb = decrypt_embedding(embedding_enc)
    dist = cosine_distance(ref_emb, live_emb)
    sim = max(0.0, min(1.0, 1.0 - dist))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "cosine_dist": round(dist, 4),
        "similarity": round(sim, 4),
        "latency_ms": latency_ms,
    }
