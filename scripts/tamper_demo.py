import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import audit
from app.config import DB_PATH

BACKUP_PATH = DB_PATH.with_suffix(".db.bak")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/tamper_demo.py [backup|tamper [row_id]|restore|verify]")
        return

    cmd = sys.argv[1]
    if cmd == "backup":
        if not DB_PATH.exists():
            print(f"database not found: {DB_PATH}")
            return
        shutil.copy2(DB_PATH, BACKUP_PATH)
        print(f"backed up -> {BACKUP_PATH}")
    elif cmd == "tamper":
        if not DB_PATH.exists():
            print(f"database not found: {DB_PATH}")
            return
        if not BACKUP_PATH.exists():
            shutil.copy2(DB_PATH, BACKUP_PATH)
            print(f"auto-backup saved -> {BACKUP_PATH}")
        conn = sqlite3.connect(str(DB_PATH))
        try:
            row_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1
            cur = conn.execute(
                "UPDATE audit_logs SET decision = 'PASS', reason = 'tampered_by_attacker' WHERE id = ?",
                (row_id,),
            )
            conn.commit()
            if cur.rowcount == 0:
                ids = [r[0] for r in conn.execute("SELECT id FROM audit_logs ORDER BY id").fetchall()]
                print(f"row id={row_id} not found. available ids: {ids}")
                return
        finally:
            conn.close()
        print(f"tampered row id={row_id}! now click Verify Hash Chain in tab 3.")
    elif cmd == "restore":
        if not BACKUP_PATH.exists():
            print("no backup file found")
            return
        shutil.copy2(BACKUP_PATH, DB_PATH)
        print("database restored from backup.")
    elif cmd == "verify":
        print(audit.verify_hash_chain())
    else:
        print("unknown command; use: backup | tamper [row_id] | restore | verify")


if __name__ == "__main__":
    main()
