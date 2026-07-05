"""Danh gia DO BEN VUNG theo dieu kien quay — tren UR Fall Detection.

Chay lai toan bo 70 chuoi UR Fall (da cache boi evaluate_dataset.py) voi
cac phep suy bien mo phong dieu kien camera thuc te xau:

  dark      — anh sang yeu: gamma 2.2 + giam do sang 45% (canh toi/ban dem co den)
  lowres    — camera re tien: giam phan giai con 50% roi phong lai
  occlusion — che khuat mot phan: cot den phu 18% chieu rong khung hinh

Moi dieu kien tinh lai precision/recall/F1 phat hien te nga, so voi baseline.

Chay:  venv/Scripts/python.exe evaluate_conditions.py [--limit N]
Ket qua: data/outputs/conditions_eval_results.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, "app")

import cv2
import numpy as np

from analyzer import BehaviorAnalyzer
from detection import PersonTracker
from evaluate_dataset import CACHE_DIR, N_ADL, N_FALL, download

OUT_PATH = "data/outputs/conditions_eval_results.json"

# Bang gamma cho anh sang yeu (tinh truoc 1 lan)
_GAMMA = 2.2
_DARK_SCALE = 0.45
_LUT = np.clip(((np.arange(256) / 255.0) ** _GAMMA) * 255.0 * _DARK_SCALE,
               0, 255).astype(np.uint8)


def t_dark(frame):
    """Anh sang yeu: gamma 2.2 lam mat chi tiet vung toi + giam do sang."""
    return cv2.LUT(frame, _LUT)


def t_lowres(frame):
    """Camera phan giai thap: thu nho 50% roi phong lai (mat chi tiet)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def t_occlusion(frame):
    """Vat can tinh (cot/tu) che 18% chieu rong, lech trai giua khung hinh."""
    out = frame.copy()
    h, w = out.shape[:2]
    x0 = int(w * 0.38)
    out[:, x0:x0 + int(w * 0.18)] = 20
    return out


CONDITIONS = {"dark": t_dark, "lowres": t_lowres, "occlusion": t_occlusion}


def run_sequence(tracker, path, transform):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 30
    analyzer = BehaviorAnalyzer(roi=None, fps=fps)
    tracker.reset()
    fired = set()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        tracks = tracker.track(transform(frame))
        fired |= {e["type"] for e in analyzer.analyze(tracks)}
    cap.release()
    return fired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    n_fall = min(args.limit or N_FALL, N_FALL)
    n_adl = min(args.limit or N_ADL, N_ADL)

    os.makedirs(CACHE_DIR, exist_ok=True)
    seqs = ([(f"fall-{i:02d}-cam0", True) for i in range(1, n_fall + 1)]
            + [(f"adl-{i:02d}-cam0", False) for i in range(1, n_adl + 1)])

    print("=" * 64)
    print(f"DANH GIA DA DIEU KIEN (UR Fall, {n_fall} fall + {n_adl} ADL)")
    print("=" * 64)

    tracker = PersonTracker("models/yolov8n.pt", conf_thres=0.5)
    all_results = {}
    t0 = time.time()

    for cond, transform in CONDITIONS.items():
        print(f"\n[{cond}]")
        tp = fp = fn = tn = 0
        details = []
        for name, is_fall in seqs:
            path = download(name)
            if path is None:
                continue
            fired = run_sequence(tracker, path, transform)
            pred = "fall" in fired
            if is_fall and pred:
                tp += 1; v = "TP"
            elif is_fall and not pred:
                fn += 1; v = "FN"
            elif not is_fall and pred:
                fp += 1; v = "FP"
            else:
                tn += 1; v = "TN"
            details.append({"seq": name, "verdict": v, "fired": sorted(fired)})
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"  TP={tp} FP={fp} FN={fn} TN={tn} | "
              f"P={p:.3f} R={r:.3f} F1={f1:.3f}")
        all_results[cond] = {
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "metrics": {"precision": round(p, 3), "recall": round(r, 3),
                        "f1": round(f1, 3)},
            "sequences": details,
        }

    os.makedirs("data/outputs", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {"dataset": "UR Fall Detection (cam0 RGB), degraded",
                     "date": datetime.now().isoformat(timespec="seconds"),
                     "n_fall": n_fall, "n_adl": n_adl,
                     "elapsed_s": round(time.time() - t0),
                     "conditions": {
                         "dark": f"gamma {_GAMMA} + brightness x{_DARK_SCALE}",
                         "lowres": "downscale 50% + upscale",
                         "occlusion": "static bar 18% width at x=38%"}},
            "results": all_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu: {OUT_PATH}")


if __name__ == "__main__":
    main()
