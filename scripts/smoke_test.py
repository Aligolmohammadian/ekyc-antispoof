import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2

from app import antispoof, audit, liveness, verify


def main() -> int:
    print("=== 1. Import & Init DB ===")
    audit.init_db()
    print("[PASS] database initialized")

    print("\n=== 2. Frame Capture ===")
    img_path = Path("samples/smoke_test_frame.jpg")
    img_path.parent.mkdir(parents=True, exist_ok=True)
    frame = None
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        frame = cv2.imread(sys.argv[1])
        print(f"[PASS] loaded image {sys.argv[1]}")
    else:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            for _ in range(10):
                ok, cand = cap.read()
                if ok and cand is not None:
                    frame = cand
                time.sleep(0.05)
            cap.release()
    if frame is None:
        print("[FAIL] no webcam frame found. Pass a face photo: python scripts/smoke_test.py samples/me.jpg")
        return 1
    cv2.imwrite(str(img_path), frame)
    print(f"[PASS] saved frame {img_path} shape={frame.shape}")

    print("\n=== 3. MediaPipe FaceMesh ===")
    st = liveness.analyze_frame(frame)
    print(f"[{'PASS' if st['face_found'] else 'WARN'}] {st}")

    print("\n=== 4. DeepFace Anti-Spoofing (downloads weights on first run) ===")
    pad = antispoof.score_frame(frame)
    print(f"[PASS] {pad}")

    print("\n=== 5. DeepFace Embedding & Fernet ===")
    emb = verify.extract_embedding(frame)
    enc = verify.encrypt_embedding(emb)
    dec = verify.decrypt_embedding(enc)
    self_dist = verify.cosine_distance(emb, dec)
    print(f"[PASS] dim={emb.shape[0]}, enc_bytes={len(enc)}, roundtrip_cos_dist={self_dist:.6f}")

    print("\n=== 6. Weight Cache Check ===")
    wdir = Path(os.environ.get("DEEPFACE_HOME", str(Path.home()))) / ".deepface" / "weights"
    if wdir.exists():
        for f in sorted(wdir.iterdir()):
            if f.is_file():
                print(f"[OK] {f.name:<40} {f.stat().st_size / (1024*1024):6.1f} MB")
    print("\n[PASS] Stack is ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
