import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone

from app.config import DB_PATH, DATA_DIR, GENESIS_HASH, SESSION_TTL_SEC, get_pepper

_DB_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_num(val: float | None) -> float | None:
    if val is None:
        return None
    return round(float(val), 6)


def _canonical_payload(
    timestamp: str,
    session_id: str,
    event_type: str,
    national_id_hash: str,
    decision: str,
    pad_score: float | None,
    cosine_dist: float | None,
    reason: str,
) -> str:
    data = {
        "cosine_dist": _fmt_num(cosine_dist),
        "decision": str(decision),
        "event_type": str(event_type),
        "national_id_hash": str(national_id_hash),
        "pad_score": _fmt_num(pad_score),
        "reason": str(reason),
        "session_id": str(session_id or ""),
        "timestamp": str(timestamp),
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _compute_hash(prev_hash: str, payload: str) -> str:
    return hashlib.sha256(f"{prev_hash}|{payload}".encode("utf-8")).hexdigest()


def hash_national_id(national_id: str) -> str:
    pepper = get_pepper()
    return hashlib.sha256(f"{pepper}:{national_id}".encode("utf-8")).hexdigest()


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    national_id_hash TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    embedding_enc BLOB NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kyc_sessions (
                    session_id TEXT PRIMARY KEY,
                    national_id_hash TEXT NOT NULL,
                    nonce TEXT NOT NULL,
                    challenge TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    liveness_ok INTEGER,
                    pad_score REAL,
                    cosine_dist REAL,
                    decision TEXT NOT NULL DEFAULT 'PENDING',
                    reason TEXT
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    national_id_hash TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    pad_score REAL,
                    cosine_dist REAL,
                    reason TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    curr_hash TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def upsert_user(
    full_name: str,
    national_id_hash: str,
    embedding_enc: bytes,
    model_name: str,
    overwrite: bool = False,
) -> tuple[bool, int]:
    now = _utc_now()
    with _DB_LOCK:
        conn = _connect()
        try:
            existing = conn.execute(
                "SELECT id FROM users WHERE national_id_hash = ?",
                (national_id_hash,),
            ).fetchone()
            if existing and not overwrite:
                return False, int(existing["id"])
            if existing and overwrite:
                conn.execute(
                    """
                    UPDATE users
                    SET full_name = ?, embedding_enc = ?, model_name = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (full_name, embedding_enc, model_name, now, existing["id"]),
                )
                conn.commit()
                return True, int(existing["id"])

            cur = conn.execute(
                """
                INSERT INTO users (national_id_hash, full_name, embedding_enc, model_name, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (national_id_hash, full_name, embedding_enc, model_name, now),
            )
            conn.commit()
            return True, int(cur.lastrowid)
        finally:
            conn.close()


def get_user_by_hash(national_id_hash: str) -> dict | None:
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE national_id_hash = ?",
            (national_id_hash,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_users() -> list[dict]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, full_name, national_id_hash, model_name, created_at FROM users ORDER BY id DESC"
        ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "full_name": r["full_name"],
                    "id_hash_short": r["national_id_hash"][:12] + "...",
                    "model_name": r["model_name"],
                    "created_at": r["created_at"],
                }
            )
        return out
    finally:
        conn.close()


def create_session(national_id_hash: str, challenge: str) -> dict:
    session_id = secrets.token_urlsafe(12)
    nonce = secrets.token_hex(16)
    created_at = time.time()
    expires_at = created_at + SESSION_TTL_SEC

    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO kyc_sessions
                    (session_id, national_id_hash, nonce, challenge, created_at, expires_at, used, decision)
                VALUES (?, ?, ?, ?, ?, ?, 0, 'PENDING')
                """,
                (session_id, national_id_hash, nonce, challenge, created_at, expires_at),
            )
            conn.commit()
        finally:
            conn.close()

    return {
        "session_id": session_id,
        "nonce": nonce,
        "challenge": challenge,
        "expires_in_sec": SESSION_TTL_SEC,
    }


def consume_session(session_id: str, nonce: str) -> tuple[str, dict | None]:
    now = time.time()
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM kyc_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return "NOT_FOUND", None

            sess = dict(row)
            if not hmac.compare_digest(sess["nonce"], nonce or ""):
                return "BAD_NONCE", sess
            if int(sess["used"]) == 1:
                return "REPLAY", sess
            if now > float(sess["expires_at"]):
                conn.execute(
                    "UPDATE kyc_sessions SET used = 1, decision = 'EXPIRED', reason = 'session_expired' WHERE session_id = ?",
                    (session_id,),
                )
                conn.commit()
                return "EXPIRED", sess

            cur = conn.execute(
                "UPDATE kyc_sessions SET used = 1 WHERE session_id = ? AND used = 0",
                (session_id,),
            )
            conn.commit()
            if cur.rowcount != 1:
                return "REPLAY", sess
            return "OK", sess
        finally:
            conn.close()


def save_session_result(
    session_id: str,
    liveness_ok: bool,
    pad_score: float | None,
    cosine_dist: float | None,
    decision: str,
    reason: str,
) -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE kyc_sessions
                SET liveness_ok = ?, pad_score = ?, cosine_dist = ?, decision = ?, reason = ?
                WHERE session_id = ?
                """,
                (
                    1 if liveness_ok else 0,
                    _fmt_num(pad_score),
                    _fmt_num(cosine_dist),
                    decision,
                    reason,
                    session_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def append_audit_log(
    session_id: str,
    event_type: str,
    national_id_hash: str,
    decision: str,
    pad_score: float | None,
    cosine_dist: float | None,
    reason: str,
) -> dict:
    ts = _utc_now()
    p_val = _fmt_num(pad_score)
    c_val = _fmt_num(cosine_dist)

    with _DB_LOCK:
        conn = _connect()
        try:
            last = conn.execute(
                "SELECT curr_hash FROM audit_logs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = last["curr_hash"] if last else GENESIS_HASH
            payload = _canonical_payload(
                ts, session_id, event_type, national_id_hash, decision, p_val, c_val, reason
            )
            curr_hash = _compute_hash(prev_hash, payload)
            cur = conn.execute(
                """
                INSERT INTO audit_logs
                    (timestamp, session_id, event_type, national_id_hash, decision, pad_score, cosine_dist, reason, prev_hash, curr_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    session_id or "",
                    event_type,
                    national_id_hash,
                    decision,
                    p_val,
                    c_val,
                    reason,
                    prev_hash,
                    curr_hash,
                ),
            )
            conn.commit()
            return {
                "id": int(cur.lastrowid),
                "timestamp": ts,
                "prev_hash": prev_hash,
                "curr_hash": curr_hash,
            }
        finally:
            conn.close()


def get_audit_logs(limit: int = 100) -> list[dict]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def verify_hash_chain() -> dict:
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id ASC").fetchall()
    finally:
        conn.close()

    expected_prev = GENESIS_HASH
    checked = 0
    for r in rows:
        checked += 1
        row_id = int(r["id"])
        if r["prev_hash"] != expected_prev:
            return {
                "valid": False,
                "checked_rows": checked,
                "total_rows": len(rows),
                "broken_id": row_id,
                "error": f"prev_hash mismatch at row {row_id} (previous row altered or deleted)",
            }
        payload = _canonical_payload(
            r["timestamp"],
            r["session_id"],
            r["event_type"],
            r["national_id_hash"],
            r["decision"],
            r["pad_score"],
            r["cosine_dist"],
            r["reason"],
        )
        recomputed = _compute_hash(r["prev_hash"], payload)
        if recomputed != r["curr_hash"]:
            return {
                "valid": False,
                "checked_rows": checked,
                "total_rows": len(rows),
                "broken_id": row_id,
                "error": f"content hash mismatch at row {row_id} (record fields modified)",
            }
        expected_prev = r["curr_hash"]

    return {
        "valid": True,
        "checked_rows": checked,
        "total_rows": len(rows),
        "broken_id": None,
        "error": None,
    }
