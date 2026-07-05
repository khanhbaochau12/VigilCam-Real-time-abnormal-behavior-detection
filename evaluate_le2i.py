"""Danh gia phat hien TE NGA tren bo Le2i Fall Detection (da moi truong).

Bo du lieu: Le2i / IMVIA (I. Charfi et al., JEI 2013) — video 320x240 @25fps
quay o NHIEU MOI TRUONG khac nhau (Coffee room, Home, ...), anh sang thay
doi, co nhan chuan theo frame (file annotation kem tung video: frame bat
dau va ket thuc cu nga; video khong co nga thi ghi 0).

Nguon: mirror Kaggle 'tuyenldvn/falldataset-imvia', tai qua kagglehub
(khong can tai khoan). Kich thuoc ~9.4GB — chi tai lan dau, cache lai.

Cach danh gia: chay pipeline day du (YOLOv8 + ByteTrack + analyzer) tren
tung video; video co nhan nga phai phat su kien te nga. Bao cao
precision/recall/F1 theo TUNG MOI TRUONG va tong hop.

Chay:  venv/Scripts/python.exe evaluate_le2i.py [--limit N]
Ket qua: data/outputs/le2i_eval_results.json
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, "app")

import cv2

from analyzer import BehaviorAnalyzer
from detection import PersonTracker

OUT_PATH = "data/outputs/le2i_eval_results.json"


def get_dataset_root():
    import kagglehub
    return kagglehub.dataset_download("tuyenldvn/falldataset-imvia")


def parse_annotation(path):
    """Doc file nhan: 2 dong dau la frame bat dau/ket thuc cu nga.

    Tra ve True neu video co cu nga (end > start > 0), False neu khong,
    None neu file khong doc duoc.
    """
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        start, end = int(float(lines[0])), int(float(lines[1]))
        return end > start > 0
    except Exception:
        return None


def collect_videos(root):
    """Quet cac thu muc con co cap Videos/ + Annotation_files/.

    Tra ve list (env, video_path, label_fall).
    """
    items = []
    for ann_dir in glob.glob(os.path.join(root, "**", "Annotation_files"),
                             recursive=True):
        scene_dir = os.path.dirname(ann_dir)
        env = re.sub(r"_\d+$", "", os.path.basename(scene_dir))
        vid_dir = os.path.join(scene_dir, "Videos")
        if not os.path.isdir(vid_dir):
            continue
        for vid in sorted(glob.glob(os.path.join(vid_dir, "*.avi"))
                          + glob.glob(os.path.join(vid_dir, "*.mp4"))):
            stem = os.path.splitext(os.path.basename(vid))[0]
            ann = os.path.join(ann_dir, stem + ".txt")
            if not os.path.exists(ann):
                continue
            label = parse_annotation(ann)
            if label is None:
                continue
            items.append((env, vid, label))
    return items


def run_video(tracker, path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25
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
                    help="so video toi da moi moi truong")
    args = ap.parse_args()

    print("Dang chuan bi bo du lieu Le2i (kagglehub cache)...")
    root = get_dataset_root()
    items = collect_videos(root)
    if args.limit:
        by_env = {}
        items = [it for it in items
                 if by_env.setdefault(it[0], []).append(it) or
                 len(by_env[it[0]]) <= args.limit]
    envs = sorted({e for e, _, _ in items})
    print(f"Tim thay {len(items)} video co nhan, moi truong: {envs}")

    tracker = PersonTracker("models/yolov8n.pt", conf_thres=0.5)
    stats = {e: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for e in envs + ["ALL"]}
    details = []
    total_frames = 0
    t0 = time.time()

    for i, (env, vid, label) in enumerate(items, 1):
        fired, n = run_video(tracker, vid)
        total_frames += n
        pred = "fall" in fired
        v = ("TP" if pred else "FN") if label else ("FP" if pred else "TN")
        for key in (env, "ALL"):
            stats[key][v.lower()] += 1
        details.append({"env": env, "video": os.path.basename(vid),
                        "label_fall": label, "fired": sorted(fired),
                        "frames": n, "verdict": v})
        print(f"  [{i}/{len(items)}] {env}/{os.path.basename(vid)} "
              f"nhan={'FALL' if label else 'NORM'} -> {v}")

    def m(cm):
        p = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
        r = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 3), "recall": round(r, 3),
                "f1": round(f1, 3)}

    print("\n" + "=" * 64)
    for env in envs + ["ALL"]:
        cm = stats[env]
        print(f"  {env:<14} TP={cm['tp']:<3} FP={cm['fp']:<3} "
              f"FN={cm['fn']:<3} TN={cm['tn']:<3} | {m(cm)}")
    elapsed = time.time() - t0
    print(f"  Tong {total_frames} frame / {elapsed:.0f}s")

    os.makedirs("data/outputs", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {"dataset": "Le2i Fall Detection (Kaggle mirror)",
                     "date": datetime.now().isoformat(timespec="seconds"),
                     "n_videos": len(items), "envs": envs,
                     "model": "yolov8n", "conf_thres": 0.5,
                     "elapsed_s": round(elapsed)},
            "per_env": {e: {"confusion": stats[e], "metrics": m(stats[e])}
                        for e in envs + ["ALL"]},
            "videos": details,
        }, f, ensure_ascii=False, indent=2)
    print(f"Da luu: {OUT_PATH}")


if __name__ == "__main__":
    main()
