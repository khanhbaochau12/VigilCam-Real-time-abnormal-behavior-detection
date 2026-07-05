"""Danh gia he thong doc lap — chay khong can Streamlit.

Gom 3 phan:
  [A] Do chinh xac cac luat phan tich tren bo kich ban tong hop co nhan
      (ground truth): precision / recall / F1 tung luat + do chinh xac
      theo ca kich ban. Moi kich ban chay o 3 vi tri/ty le khac nhau va
      co nhieu Gaussian tren bbox (mo phong bbox rung thuc te).
  [B] Ablation: tat co che xac nhan nhieu frame (confirm=1) de do luong
      gia tri chong bao nham cua co che nay.
  [C] Benchmark hieu nang tung tang pipeline tren video thuc.

Chay:  venv/Scripts/python.exe evaluate.py
Ket qua luu tai: data/outputs/evaluation_results.json
"""
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, "app")

import numpy as np

from analyzer import BehaviorAnalyzer

RULES = ["intrusion", "fall", "running", "crowd"]
FPS = 30
NOISE_SIGMA = 1.5   # do lech chuan nhieu pixel tren toa do bbox
SEED = 42
VARIANTS = [(500, 200, 1.0), (300, 300, 0.8), (800, 400, 1.3)]  # (ox, oy, scale)


def track(tid, cx, cy, w, h):
    return {"id": tid, "bbox": (int(cx - w / 2), int(cy - h / 2),
                                int(cx + w / 2), int(cy + h / 2)), "conf": 0.9}


def person(tid, cx, cy, s=1.0, lying=False, h_override=None):
    """Nguoi dung: bbox 40x100 (aspect 2.5); nam: 100x50 (aspect 0.5)."""
    if lying:
        w, h = 100 * s, 50 * s
    else:
        w, h = 40 * s, (h_override if h_override else 100) * s
    return track(tid, cx, cy, w, h)


def build_scenarios(ox, oy, s):
    """Tra ve list (ten, frames, roi, expected_set).

    frames: list cac frame, moi frame la list track.
    expected_set: tap loai su kien DUNG ra phai phat hien.
    """
    sc = []

    # ---- Kich ban DUONG TINH (phai phat hien) ----
    # Te nga co ban: dung 10 frame roi nam
    sc.append(("fall_basic",
               [[person(1, ox, oy, s)]] * 10
               + [[person(1, ox, oy + 25 * s, s, lying=True)]] * 5,
               None, {"fall"}))
    # Te nga sau khi di bo
    sc.append(("fall_after_walk",
               [[person(1, ox + i * 2 * s, oy, s)] for i in range(10)]
               + [[person(1, ox + 20 * s, oy + 25 * s, s, lying=True)]] * 5,
               None, {"fall"}))
    # Chay nhanh: 20px/frame -> 6.0 chieu-cao/giay
    sc.append(("run_fast",
               [[person(1, ox + i * 20 * s, oy, s)] for i in range(15)],
               None, {"running"}))
    # Chay vua: 8px/frame -> 2.4 h/s (van > nguong 1.8)
    sc.append(("run_moderate",
               [[person(1, ox + i * 8 * s, oy, s)] for i in range(15)],
               None, {"running"}))
    # Chay roi nga: phai bat duoc CA HAI
    sc.append(("run_then_fall",
               [[person(1, ox + i * 20 * s, oy, s)] for i in range(10)]
               + [[person(1, ox + 180 * s, oy + 25 * s, s, lying=True)]] * 5,
               None, {"running", "fall"}))
    # Xam nhap: dung yen trong vung cam 10 frame
    roi_in = [(ox - 40 * s, oy + 30 * s), (ox + 40 * s, oy + 30 * s),
              (ox + 40 * s, oy + 70 * s), (ox - 40 * s, oy + 70 * s)]
    sc.append(("intrusion_stay",
               [[person(1, ox, oy, s)]] * 10,
               roi_in, {"intrusion"}))
    # Tu tap: 6 nguoi (nguong 5) duy tri 15 frame
    sc.append(("crowd_6",
               [[person(i, ox + i * 80 * s, oy, s) for i in range(1, 7)]] * 15,
               None, {"crowd"}))

    # ---- Kich ban AM TINH (KHONG duoc bao) ----
    # Di bo cham: 2px/frame -> 0.6 h/s
    sc.append(("walk_slow",
               [[person(1, ox + i * 2 * s, oy, s)] for i in range(15)],
               None, set()))
    # Dung yen
    sc.append(("stand_still", [[person(1, ox, oy, s)]] * 15, None, set()))
    # Ngoi xom TU TU: chieu cao bbox giam dan 100 -> 44 (aspect 1.1 — ngoi
    # xom sau nhung van la tu the gap nguoi, chua phai nam) trong 60 frame
    # (~2s o 30fps — toc do ngoi thuc te)
    sc.append(("sit_down_slow",
               [[person(1, ox, oy, s, h_override=100 - 56 * i / 59)]
                for i in range(60)]
               + [[person(1, ox, oy, s, h_override=44)]] * 10,
               None, set()))
    # Cat ngang mep vung cam chi 2 frame (< nguong xac nhan 3)
    roi_brief = [(ox + 30 * s, oy + 40 * s), (ox + 38 * s, oy + 40 * s),
                 (ox + 38 * s, oy + 60 * s), (ox + 30 * s, oy + 60 * s)]
    sc.append(("roi_cross_brief",
               [[person(1, ox + i * 5 * s, oy, s)] for i in range(15)],
               roi_brief, set()))
    # Teleport do tracker gan nham ID: nhay 800px trong 1 frame
    sc.append(("teleport_id_switch",
               [[person(1, ox, oy, s)]] * 6
               + [[person(1, ox + 800, oy, s)]] * 6,
               None, set()))
    # Detection chap chon: 1 frame duy nhat bbox thanh nam roi tro lai dung
    sc.append(("fall_flicker_1frame",
               [[person(1, ox, oy, s)]] * 10
               + [[person(1, ox, oy + 25 * s, s, lying=True)]]
               + [[person(1, ox, oy, s)]] * 4,
               None, set()))
    # 4 nguoi — duoi nguong tu tap (5)
    sc.append(("crowd_4_under",
               [[person(i, ox + i * 80 * s, oy, s) for i in range(1, 5)]] * 15,
               None, set()))
    # 5 nguoi nhung chi 5 frame (< nguong xac nhan 10) roi tan
    sc.append(("crowd_brief",
               [[person(i, ox + i * 80 * s, oy, s) for i in range(1, 6)]] * 5
               + [[person(i, ox + i * 80 * s, oy, s) for i in range(1, 3)]] * 10,
               None, set()))
    # Nguoi nam san tu dau (khong phai te nga)
    sc.append(("lying_from_start",
               [[person(1, ox, oy, s, lying=True)]] * 15, None, set()))

    return sc


def add_noise(frames, rng, sigma=NOISE_SIGMA):
    """Them nhieu Gaussian vao toa do bbox — mo phong bbox rung thuc te."""
    noisy = []
    for tracks in frames:
        row = []
        for t in tracks:
            x1, y1, x2, y2 = t["bbox"]
            n = rng.normal(0, sigma, 4)
            row.append({"id": t["id"], "conf": t["conf"],
                        "bbox": (int(x1 + n[0]), int(y1 + n[1]),
                                 int(x2 + n[2]), int(y2 + n[3]))})
        noisy.append(row)
    return noisy


def run_case(frames, roi, confirm=None):
    an = BehaviorAnalyzer(roi=roi, fps=FPS, confirm_frames=confirm)
    fired = set()
    for tracks in frames:
        fired |= {e["type"] for e in an.analyze(tracks)}
    return fired


def evaluate_rules(confirm=None):
    """Chay toan bo kich ban x bien the, tra ve confusion tung luat + case log."""
    rng = np.random.default_rng(SEED)
    conf_mat = {r: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for r in RULES}
    cases = []
    exact = 0
    for ox, oy, s in VARIANTS:
        for name, frames, roi, expected in build_scenarios(ox, oy, s):
            fired = run_case(add_noise(frames, rng), roi, confirm)
            for r in RULES:
                exp, got = r in expected, r in fired
                if exp and got:
                    conf_mat[r]["tp"] += 1
                elif not exp and got:
                    conf_mat[r]["fp"] += 1
                elif exp and not got:
                    conf_mat[r]["fn"] += 1
                else:
                    conf_mat[r]["tn"] += 1
            ok = fired == expected
            exact += ok
            cases.append({"scenario": name, "variant": f"({ox},{oy},x{s})",
                          "expected": sorted(expected), "fired": sorted(fired),
                          "ok": ok})
    return conf_mat, cases, exact


def metrics(cm):
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f1, 3)


def perf_benchmark():
    """Do FPS va thoi gian tung tang tren video thuc (pan qua anh co nguoi)."""
    import urllib.request

    import cv2

    from alert import AlertManager
    from detection import PersonTracker

    img_path = "data/videos/bus.jpg"
    if not os.path.exists(img_path):
        urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", img_path)
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    cw = w - 360
    vid = "data/videos/_eval_demo.mp4"
    out = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 30, (cw, h))
    for i in range(90):
        out.write(img[:, i * 4:i * 4 + cw])
    out.release()

    tracker = PersonTracker("models/yolov8n.pt", 0.5)
    analyzer = BehaviorAnalyzer(roi=[(50, 50), (400, 50), (400, 600), (50, 600)],
                                fps=30)
    mgr = AlertManager(cooldown=30, save_snapshots=False)
    cap = cv2.VideoCapture(vid)
    t_det = t_ana = t_alert = 0.0
    n = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = time.time(); tracks = tracker.track(frame); t_det += time.time() - t
        t = time.time(); events = analyzer.analyze(tracks); t_ana += time.time() - t
        t = time.time(); mgr.process(events, frame); t_alert += time.time() - t
        n += 1
    cap.release()
    total = time.time() - t0
    os.remove(vid)
    perf = {
        "frames": n,
        "resolution": f"{cw}x{h}",
        "fps_end_to_end": round(n / total, 1),
        "ms_detect_track": round(t_det / n * 1000, 2),
        "ms_analyze": round(t_ana / n * 1000, 2),
        "ms_alert": round(t_alert / n * 1000, 3),
    }

    # Do tre end-to-end tu luc hanh vi bat dau den luc phat canh bao (video 30fps):
    # = so frame xac nhan x chu ky frame + thoi gian xu ly 1 frame.
    # Track moi xuat hien can them MIN_HISTORY frame khoi tao lich su.
    import config
    frame_ms = 1000 / 30
    proc_ms = perf["ms_detect_track"] + perf["ms_analyze"]
    perf["alert_latency_ms"] = {
        rule: round(cf * frame_ms + proc_ms)
        for rule, cf in config.CONFIRM_FRAMES.items()}
    perf["new_track_warmup_ms"] = round(config.MIN_HISTORY * frame_ms)
    return perf


def main():
    print("=" * 64)
    print("DANH GIA HE THONG CAMERA AI — chay doc lap")
    print("=" * 64)

    # [A] Do chinh xac luat voi co che chong nhieu mac dinh
    print("\n[A] Do chinh xac 4 luat tren kich ban tong hop (co nhieu bbox)")
    conf_mat, cases, exact = evaluate_rules()
    n_cases = len(cases)
    for r in RULES:
        p, rc, f1 = metrics(conf_mat[r])
        cm = conf_mat[r]
        print(f"  {r:<10} TP={cm['tp']:<3} FP={cm['fp']:<3} FN={cm['fn']:<3} "
              f"TN={cm['tn']:<3} | P={p} R={rc} F1={f1}")
    print(f"  Case-level exact match: {exact}/{n_cases} "
          f"({exact / n_cases * 100:.1f}%)")
    for c in cases:
        if not c["ok"]:
            print(f"    SAI: {c['scenario']} {c['variant']} "
                  f"expected={c['expected']} fired={c['fired']}")

    # [B] Ablation: tat xac nhan nhieu frame
    print("\n[B] Ablation: tat co che xac nhan nhieu frame (confirm=1)")
    cm_off, cases_off, exact_off = evaluate_rules(
        confirm={r: 1 for r in RULES})
    fp_on = sum(conf_mat[r]["fp"] for r in RULES)
    fp_off = sum(cm_off[r]["fp"] for r in RULES)
    print(f"  Bao nham (FP) khi BAT xac nhan : {fp_on}")
    print(f"  Bao nham (FP) khi TAT xac nhan : {fp_off}")
    print(f"  Exact match khi TAT            : {exact_off}/{n_cases}")
    fp_detail_off = {r: cm_off[r]["fp"] for r in RULES if cm_off[r]["fp"]}
    if fp_detail_off:
        print(f"  FP theo luat khi TAT           : {fp_detail_off}")

    # [C] Hieu nang
    print("\n[C] Benchmark hieu nang (YOLOv8n, video thuc, CPU)")
    perf = perf_benchmark()
    for k, v in perf.items():
        print(f"  {k}: {v}")

    results = {
        "meta": {"date": datetime.now().isoformat(timespec="seconds"),
                 "seed": SEED, "noise_sigma_px": NOISE_SIGMA,
                 "n_scenarios": n_cases // len(VARIANTS),
                 "n_cases": n_cases, "variants": len(VARIANTS)},
        "rule_metrics": {r: dict(conf_mat[r],
                                 precision=metrics(conf_mat[r])[0],
                                 recall=metrics(conf_mat[r])[1],
                                 f1=metrics(conf_mat[r])[2]) for r in RULES},
        "case_exact_match": {"passed": exact, "total": n_cases},
        "ablation_confirm_off": {
            "fp_with_confirm": fp_on, "fp_without_confirm": fp_off,
            "exact_match_without": exact_off,
            "fp_by_rule_without": {r: cm_off[r]["fp"] for r in RULES}},
        "performance": perf,
        "cases": cases,
    }
    os.makedirs("data/outputs", exist_ok=True)
    out_path = "data/outputs/evaluation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu ket qua chi tiet: {out_path}")


if __name__ == "__main__":
    main()
