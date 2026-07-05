"""Danh gia luat TE NGA tren bo du lieu chuan co nhan: UR Fall Detection.

Bo du lieu: University of Rzeszow — 30 chuoi te nga + 40 chuoi sinh hoat
binh thuong (ADL), camera ngang cam0, 640x480 @ 30fps, co nhan chuan
theo tung chuoi (https://fenix.ur.edu.pl/~mkepski/ds/uf.html).

Cach danh gia: chay pipeline THAT (YOLOv8 detect + ByteTrack + analyzer)
tren tung video. Chuoi 'fall-*' phai phat su kien te nga (positive),
chuoi 'adl-*' khong duoc phat (negative). Tinh precision/recall/F1.

Chay:  venv/Scripts/python.exe evaluate_dataset.py [--limit N]
       --limit N: chi chay N chuoi moi loai (mac dinh: tat ca 30+40)

Video duoc cache tai data/datasets/urfall/ (tai lan dau ~150MB).
Ket qua luu tai data/outputs/urfall_eval_results.json.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime

sys.path.insert(0, "app")

import cv2

from analyzer import BehaviorAnalyzer
from detection import PersonTracker

BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data"
CACHE_DIR = "data/datasets/urfall"
OUT_PATH = "data/outputs/urfall_eval_results.json"
N_FALL, N_ADL = 30, 40


def download(name):
    """Tai video ve cache neu chua co. Tra ve duong dan hoac None neu loi."""
    path = os.path.join(CACHE_DIR, f"{name}.mp4")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = f"{BASE_URL}/{name}.mp4"
    try:
        urllib.request.urlretrieve(url, path)
        return path
    except Exception as e:
        print(f"  LOI tai {name}: {e}")
        if os.path.exists(path):
            os.remove(path)
        return None


def run_sequence(tracker, path):
    """Chay pipeline tren 1 video, tra ve (tap su kien, so frame, so nguoi max)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 30
    analyzer = BehaviorAnalyzer(roi=None, fps=fps)
    tracker.reset()
    fired = set()
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        tracks = tracker.track(frame)
        fired |= {e["type"] for e in analyzer.analyze(tracks)}
        n += 1
    cap.release()
    return fired, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="so chuoi moi loai (mac dinh: tat ca)")
    args = ap.parse_args()
    n_fall = min(args.limit or N_FALL, N_FALL)
    n_adl = min(args.limit or N_ADL, N_ADL)

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs("data/outputs", exist_ok=True)

    seqs = ([(f"fall-{i:02d}-cam0", True) for i in range(1, n_fall + 1)]
            + [(f"adl-{i:02d}-cam0", False) for i in range(1, n_adl + 1)])

    print("=" * 64)
    print(f"DANH GIA TREN UR FALL DETECTION — {n_fall} fall + {n_adl} ADL")
    print("=" * 64)

    tracker = PersonTracker("models/yolov8n.pt", conf_thres=0.5)
    tp = fp = fn = tn = 0
    results = []
    total_frames = 0
    t0 = time.time()

    for name, is_fall in seqs:
        path = download(name)
        if path is None:
            results.append({"seq": name, "label_fall": is_fall,
                            "status": "download_failed"})
            continue
        fired, n = run_sequence(tracker, path)
        total_frames += n
        pred = "fall" in fired
        if is_fall and pred:
            tp += 1; verdict = "TP"
        elif is_fall and not pred:
            fn += 1; verdict = "FN"
        elif not is_fall and pred:
            fp += 1; verdict = "FP"
        else:
            tn += 1; verdict = "TN"
        fired_str = ",".join(sorted(fired)) if fired else "-"
        print(f"  {name:<14} nhan={'FALL' if is_fall else 'ADL '} "
              f"phat_hien={fired_str:<20} -> {verdict}")
        results.append({"seq": name, "label_fall": is_fall,
                        "fired": sorted(fired), "frames": n, "verdict": verdict})

    elapsed = time.time() - t0
    n_eval = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / n_eval if n_eval else 0.0

    print("\n" + "=" * 64)
    print(f"KET QUA (fall detection, {n_eval} chuoi):")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  Precision = {precision:.3f}")
    print(f"  Recall    = {recall:.3f}")
    print(f"  F1        = {f1:.3f}")
    print(f"  Accuracy  = {accuracy:.3f}")
    print(f"  Tong {total_frames} frame / {elapsed:.0f}s "
          f"({total_frames / max(elapsed, 1e-6):.1f} FPS end-to-end)")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {"dataset": "UR Fall Detection (cam0 RGB)",
                     "date": datetime.now().isoformat(timespec="seconds"),
                     "n_fall": n_fall, "n_adl": n_adl,
                     "model": "yolov8n", "conf_thres": 0.5},
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "metrics": {"precision": round(precision, 3),
                        "recall": round(recall, 3), "f1": round(f1, 3),
                        "accuracy": round(accuracy, 3)},
            "throughput": {"total_frames": total_frames,
                           "seconds": round(elapsed, 1),
                           "fps": round(total_frames / max(elapsed, 1e-6), 1)},
            "sequences": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu ket qua chi tiet: {OUT_PATH}")


if __name__ == "__main__":
    main()
