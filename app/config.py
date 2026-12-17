import os
import secrets
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "ekyc.db"
KEY_PATH = DATA_DIR / "fernet.key"
PEPPER_PATH = DATA_DIR / "pepper.txt"
STATIC_DIR = BASE_DIR / "app" / "static"

FACE_MODEL = os.environ.get("EKYC_FACE_MODEL", "Facenet")
DETECTOR_BACKEND = os.environ.get("EKYC_DETECTOR", "opencv")

# (pass_threshold, review_threshold) on cosine distance
MODEL_THRESHOLDS = {
    "Facenet": (0.40, 0.52),
    "Facenet512": (0.30, 0.42),
    "SFace": (0.55, 0.65),
    "ArcFace": (0.62, 0.72),
}

PAD_REJECT_THRESHOLD = 0.45
PAD_PASS_THRESHOLD = 0.65

SESSION_TTL_SEC = 60
MAX_FRAMES = 30
GENESIS_HASH = "0" * 64

_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_national_id(raw: str) -> str:
    cleaned = raw.translate(_DIGIT_MAP)
    return "".join(ch for ch in cleaned if ch.isdigit())


def get_thresholds(model_name: str | None = None) -> tuple[float, float]:
    return MODEL_THRESHOLDS.get(model_name or FACE_MODEL, (0.40, 0.52))


def get_pepper() -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not PEPPER_PATH.exists():
        PEPPER_PATH.write_text(secrets.token_hex(32), encoding="utf-8")
        try:
            os.chmod(PEPPER_PATH, 0o600)
        except OSError:
            pass
    return PEPPER_PATH.read_text(encoding="utf-8").strip()
