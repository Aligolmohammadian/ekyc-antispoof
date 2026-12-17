import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from app import antispoof, verify
from app.config import PAD_REJECT_THRESHOLD, get_thresholds

BENCH_DIR = Path("samples/bench")
DOCS_DIR = Path("docs")
EXTS = {".jpg", ".jpeg", ".png"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in EXTS])


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    ref_files = _list_images(BENCH_DIR / "ref")
    real_files = _list_images(BENCH_DIR / "real")
    spoof_photo = _list_images(BENCH_DIR / "spoof_photo")
    spoof_video = _list_images(BENCH_DIR / "spoof_video")
    imp_files = _list_images(BENCH_DIR / "impostor")

    if not ref_files or not (real_files or spoof_photo or spoof_video or imp_files):
        print("Place test images in:")
        print("  samples/bench/ref/         (1 reference photo of target user)")
        print("  samples/bench/real/        (real selfies)")
        print("  samples/bench/spoof_photo/ (printed / screen photo attacks)")
        print("  samples/bench/spoof_video/ (video replay screen attacks)")
        print("  samples/bench/impostor/    (other person's face)")
        return 1

    ref_img = cv2.imread(str(ref_files[0]))
    if ref_img is None:
        print(f"cannot read reference image: {ref_files[0]}")
        return 1

    ref_emb = verify.extract_embedding(ref_img)
    _, review_th = get_thresholds()

    rows = []
    groups = [
        ("real", real_files, 1),
        ("spoof_photo", spoof_photo, 0),
        ("spoof_video", spoof_video, 0),
        ("impostor", imp_files, 0),
    ]

    for label_name, files, true_accept in groups:
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                print(f"[SKIP] unreadable image: {p}")
                continue
            t0 = time.perf_counter()
            pad = antispoof.score_frame(img)
            pad_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            emb = verify.extract_embedding(img)
            dist = verify.cosine_distance(ref_emb, emb)
            ver_ms = (time.perf_counter() - t1) * 1000.0

            pad_ok = pad["real_score"] >= PAD_REJECT_THRESHOLD
            id_ok = dist <= review_th
            pred_accept = 1 if (pad_ok and id_ok) else 0

            rows.append({
                "file": p.name,
                "category": label_name,
                "true_accept": true_accept,
                "pred_accept": pred_accept,
                "pad_score": pad["real_score"],
                "cosine_dist": round(dist, 4),
                "pad_ms": round(pad_ms, 1),
                "verify_ms": round(ver_ms, 1),
            })
            print(f"{label_name:<12} {p.name:<22} pad={pad['real_score']:.3f} dist={dist:.3f} pred={pred_accept}")

    if not rows:
        print("no readable test images found")
        return 1

    csv_path = DOCS_DIR / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    real_rows = [r for r in rows if r["category"] == "real"]
    spoof_rows = [r for r in rows if r["category"].startswith("spoof")]
    imp_rows = [r for r in rows if r["category"] == "impostor"]

    bpcer = (sum(1 for r in real_rows if r["pred_accept"] == 0) / len(real_rows)) if real_rows else 0.0
    apcer = (sum(1 for r in spoof_rows if r["pred_accept"] == 1) / len(spoof_rows)) if spoof_rows else 0.0
    acer = (apcer + bpcer) / 2.0
    acc = sum(1 for r in rows if r["pred_accept"] == r["true_accept"]) / len(rows)
    imp_rej = (sum(1 for r in imp_rows if r["pred_accept"] == 0) / len(imp_rows)) if imp_rows else 0.0

    print(
        f"\nTotal={len(rows)} | Accuracy={acc:.3f} | APCER={apcer:.3f} | "
        f"BPCER={bpcer:.3f} | ACER={acer:.3f} | ImpostorRej={imp_rej:.3f}"
    )

    y_true = [r["true_accept"] for r in rows]
    y_pred = [r["pred_accept"] for r in rows]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Reject", "Accept"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Attack/Impostor", "Real"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("eKYC Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    vals = [apcer * 100, bpcer * 100, acer * 100]
    bars = ax.bar(["APCER", "BPCER", "ACER"], vals, color=["#ef4444", "#f59e0b", "#3b82f6"])
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("ISO/IEC 30107-3 PAD Error Metrics")
    ax.set_ylim(0, max(100, max(vals) + 15))
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "pad_metrics.png", dpi=180)
    plt.close(fig)

    avg_pad = float(np.mean([r["pad_ms"] for r in rows]))
    avg_ver = float(np.mean([r["verify_ms"] for r in rows]))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(["FasNet PAD", "Face Embedding"], [avg_pad, avg_ver], color=["#10b981", "#6366f1"])
    ax.set_ylabel("Mean Latency per Frame (ms)")
    ax.set_title("Processing Latency Breakdown (CPU)")
    for b, v in zip(bars, [avg_pad, avg_ver]):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f} ms", ha="center")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "latency_breakdown.png", dpi=180)
    plt.close(fig)

    print(f"Saved CSV and charts to {DOCS_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
