import secrets
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import antispoof, audit, liveness, verify
from app.config import (
    DETECTOR_BACKEND,
    FACE_MODEL,
    MAX_FRAMES,
    PAD_PASS_THRESHOLD,
    PAD_REJECT_THRESHOLD,
    STATIC_DIR,
    get_thresholds,
    normalize_national_id,
)

REASON_FA = {
    "enrolled": "مشتری با موفقیت ثبت و بردار چهره رمزگذاری شد.",
    "verified": "احراز هویت با موفقیت تأیید شد.",
    "no_face_detected": "چهره واضح در فریم‌ها شناسایی نشد.",
    "spoof_attack_detected": "حمله جعل (عکس یا بازپخش صفحه) شناسایی و مسدود شد.",
    "liveness_challenge_failed": "چالش زنده‌سنجی فعال انجام نشد.",
    "face_mismatch": "چهره با تصویر مرجع مشتری مطابقت ندارد.",
    "borderline_manual_review": "امتیاز در بازه مرزی است؛ پرونده به بررسی انسانی ارجاع شد.",
    "replay_attack_blocked": "حمله بازپخش (Nonce تکراری یا نامعتبر) مسدود شد.",
    "session_expired": "مهلت زمانی چالش تمام شده است.",
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    audit.init_db()
    yield


app = FastAPI(title="eKYC Anti-Spoofing Demo", lifespan=lifespan)


class SessionStartRequest(BaseModel):
    national_id: str


def _decode_image(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="تصویر ارسالی قابل خواندن نیست.")
    return img


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    pass_th, review_th = get_thresholds()
    return {
        "status": "ok",
        "face_model": FACE_MODEL,
        "detector_backend": DETECTOR_BACKEND,
        "pad_reject_threshold": PAD_REJECT_THRESHOLD,
        "pad_pass_threshold": PAD_PASS_THRESHOLD,
        "cosine_pass_threshold": pass_th,
        "cosine_review_threshold": review_th,
    }


@app.get("/api/users")
def list_users():
    return {"users": audit.list_users()}


@app.post("/api/enroll")
async def enroll_user(
    full_name: str = Form(...),
    national_id: str = Form(...),
    overwrite: bool = Form(False),
    image: UploadFile = File(...),
):
    name = full_name.strip()
    nid = normalize_national_id(national_id)
    if len(name) < 2:
        raise HTTPException(status_code=400, detail="نام کامل را وارد کنید.")
    if len(nid) < 4:
        raise HTTPException(status_code=400, detail="کد ملی نامعتبر است (حداقل ۴ رقم).")

    raw = await image.read()
    frame = _decode_image(raw)
    if not liveness.has_face(frame):
        raise HTTPException(status_code=400, detail="در تصویر ارسالی چهره‌ای پیدا نشد.")

    try:
        emb = verify.extract_embedding(frame, model_name=FACE_MODEL)
        enc = verify.encrypt_embedding(emb)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"خطا در استخراج بردار چهره: {exc}")

    nid_hash = audit.hash_national_id(nid)
    created, user_id = audit.upsert_user(name, nid_hash, enc, FACE_MODEL, overwrite=overwrite)
    if not created:
        raise HTTPException(
            status_code=409,
            detail="این کد ملی قبلاً ثبت شده است. برای جایگزینی گزینه به‌روزرسانی را فعال کنید.",
        )

    log_entry = audit.append_audit_log(
        session_id="",
        event_type="ENROLL",
        national_id_hash=nid_hash,
        decision="ENROLLED",
        pad_score=None,
        cosine_dist=None,
        reason="enrolled",
    )
    return {
        "user_id": user_id,
        "full_name": name,
        "id_hash_short": nid_hash[:12] + "...",
        "embedding_dim": int(emb.shape[0]),
        "model_name": FACE_MODEL,
        "audit_hash": log_entry["curr_hash"][:16] + "...",
        "message": REASON_FA["enrolled"],
    }


@app.post("/api/session/start")
def start_session(req: SessionStartRequest):
    nid = normalize_national_id(req.national_id)
    if len(nid) < 4:
        raise HTTPException(status_code=400, detail="کد ملی نامعتبر است.")

    nid_hash = audit.hash_national_id(nid)
    user = audit.get_user_by_hash(nid_hash)
    if not user:
        raise HTTPException(status_code=404, detail="مشتری با این کد ملی ثبت‌نام نشده است.")

    challenge_key = secrets.choice(list(liveness.CHALLENGES.keys()))
    sess = audit.create_session(nid_hash, challenge_key)
    return {
        **sess,
        "challenge_label_fa": liveness.CHALLENGES[challenge_key],
        "full_name": user["full_name"],
    }


@app.post("/api/verify")
async def verify_user(
    session_id: str = Form(...),
    nonce: str = Form(...),
    frames: list[UploadFile] = File(...),
):
    status, sess = audit.consume_session(session_id, nonce)
    if status == "NOT_FOUND":
        raise HTTPException(status_code=404, detail="شناسه نشست یافت نشد.")

    if status in ("BAD_NONCE", "REPLAY"):
        log_entry = audit.append_audit_log(
            session_id=session_id,
            event_type="REPLAY_BLOCKED",
            national_id_hash=sess["national_id_hash"],
            decision="REJECT",
            pad_score=None,
            cosine_dist=None,
            reason="replay_attack_blocked",
        )
        raise HTTPException(
            status_code=409,
            detail={
                "decision": "REJECT",
                "reason": "replay_attack_blocked",
                "reason_fa": REASON_FA["replay_attack_blocked"],
                "audit_hash": log_entry["curr_hash"][:16] + "...",
            },
        )

    if status == "EXPIRED":
        audit.append_audit_log(
            session_id=session_id,
            event_type="VERIFY",
            national_id_hash=sess["national_id_hash"],
            decision="REJECT",
            pad_score=None,
            cosine_dist=None,
            reason="session_expired",
        )
        raise HTTPException(
            status_code=410,
            detail={
                "decision": "REJECT",
                "reason": "session_expired",
                "reason_fa": REASON_FA["session_expired"],
            },
        )

    if not frames or len(frames) > MAX_FRAMES:
        raise HTTPException(status_code=400, detail=f"تعداد فریم‌ها باید بین 1 تا {MAX_FRAMES} باشد.")

    decoded = []
    for f in frames:
        decoded.append(_decode_image(await f.read()))

    user = audit.get_user_by_hash(sess["national_id_hash"])
    if not user:
        raise HTTPException(status_code=404, detail="کاربر مربوط به این نشست یافت نشد.")

    # layer 1: active liveness
    live_res = liveness.evaluate_liveness(decoded, sess["challenge"])
    if not live_res["face_detected"]:
        decision, reason = "REJECT", "no_face_detected"
        pad_res = {"pad_score": None, "per_frame": [], "latency_ms": 0.0}
        ver_res = {"cosine_dist": None, "similarity": None, "latency_ms": 0.0}
    else:
        # layer 2: passive anti-spoofing (fasnet)
        try:
            pad_res = antispoof.evaluate_pad(decoded, live_res["pad_indices"])
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"خطا در مدل ضد جعل: {exc}")

        # layer 3: face verification
        try:
            ver_res = verify.verify_against_encrypted(
                decoded[live_res["verify_index"]],
                user["embedding_enc"],
                model_name=user["model_name"],
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"خطا در تطبیق چهره: {exc}")

        pass_th, review_th = get_thresholds(user["model_name"])
        pad_score = pad_res["pad_score"]
        cos_dist = ver_res["cosine_dist"]

        if pad_score < PAD_REJECT_THRESHOLD:
            decision, reason = "REJECT", "spoof_attack_detected"
        elif not live_res["liveness_ok"]:
            decision, reason = "REJECT", "liveness_challenge_failed"
        elif cos_dist > review_th:
            decision, reason = "REJECT", "face_mismatch"
        elif pad_score < PAD_PASS_THRESHOLD or cos_dist > pass_th:
            decision, reason = "REVIEW", "borderline_manual_review"
        else:
            decision, reason = "PASS", "verified"

    audit.save_session_result(
        session_id=session_id,
        liveness_ok=live_res["liveness_ok"],
        pad_score=pad_res["pad_score"],
        cosine_dist=ver_res["cosine_dist"],
        decision=decision,
        reason=reason,
    )
    log_entry = audit.append_audit_log(
        session_id=session_id,
        event_type="VERIFY",
        national_id_hash=sess["national_id_hash"],
        decision=decision,
        pad_score=pad_res["pad_score"],
        cosine_dist=ver_res["cosine_dist"],
        reason=reason,
    )
    total_ms = round(
        live_res["latency_ms"] + pad_res["latency_ms"] + ver_res["latency_ms"], 2
    )

    return {
        "decision": decision,
        "reason": reason,
        "reason_fa": REASON_FA[reason],
        "session_id": session_id,
        "challenge": sess["challenge"],
        "liveness": live_res,
        "antispoof": pad_res,
        "verification": ver_res,
        "total_latency_ms": total_ms,
        "audit_hash": log_entry["curr_hash"],
    }


@app.get("/api/audit/logs")
def get_logs(limit: int = 100):
    rows = audit.get_audit_logs(limit=limit)
    return {"count": len(rows), "logs": rows}


@app.get("/api/audit/verify")
def verify_audit():
    return audit.verify_hash_chain()
