"""Smoke test: chay thu toan bo pipeline khong can Streamlit.

Chay:  venv/Scripts/python.exe smoke_test.py
"""
import os
import sys

sys.path.insert(0, "app")

import numpy as np

from alert import AlertManager
from analyzer import BehaviorAnalyzer
from detection import PersonTracker

failures = []


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    if not cond:
        failures.append(name)


def fake_track(tid, cx, cy, w, h):
    return {"id": tid, "bbox": (int(cx - w / 2), int(cy - h / 2),
                                int(cx + w / 2), int(cy + h / 2)), "conf": 0.9}


# --- 1. Detection + tracking tren anh that (bus.jpg co nguoi that) ---
print("[1] PersonTracker (YOLOv8 + ByteTrack)")
import urllib.request
import cv2

img_path = "data/videos/bus.jpg"
if not os.path.exists(img_path):
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", img_path)
frame = cv2.imread(img_path)
tracker = PersonTracker("models/yolov8n.pt", conf_thres=0.5)
tracks = None
for _ in range(3):  # vai frame de tracker gan ID on dinh
    tracks = tracker.track(frame)
check("phat hien it nhat 3 nguoi", len(tracks) >= 3)
check("moi track co ID", all(isinstance(t["id"], int) for t in tracks))
check("bbox la tuple 4 so int", all(len(t["bbox"]) == 4 for t in tracks))
print(f"      -> {len(tracks)} nguoi, IDs: {[t['id'] for t in tracks]}")

# --- 2. BehaviorAnalyzer: 4 luat + co che xac nhan nhieu frame ---
print("[2] BehaviorAnalyzer")

ROI = [(100, 100), (300, 100), (300, 300), (100, 300)]

# 2a. Xam nhap: phai duy tri du 3 frame lien tiep moi bao
an = BehaviorAnalyzer(roi=ROI, fps=30)
ev1 = an.analyze([fake_track(1, 200, 150, 40, 100)])   # frame 1 trong ROI
check("1 frame trong ROI chua bao (chong nhieu)",
      not any(e["type"] == "intrusion" for e in ev1))
an.analyze([fake_track(1, 200, 150, 40, 100)])          # frame 2
ev3 = an.analyze([fake_track(1, 200, 150, 40, 100)])   # frame 3 -> bao
check("3 frame lien tiep trong ROI thi bao xam nhap",
      any(e["type"] == "intrusion" for e in ev3))

# 2b. Ra khoi ROI lam reset bo dem xac nhan
an = BehaviorAnalyzer(roi=ROI, fps=30)
an.analyze([fake_track(1, 200, 150, 40, 100)])   # trong
an.analyze([fake_track(1, 500, 150, 40, 100)])   # ngoai -> reset
an.analyze([fake_track(1, 200, 150, 40, 100)])   # trong (dem lai tu 1)
ev = an.analyze([fake_track(1, 200, 150, 40, 100)])  # moi 2 frame lien tiep
check("ra khoi ROI reset bo dem xac nhan",
      not any(e["type"] == "intrusion" for e in ev))

# 2c. Te nga: dung (h/w=2.5) roi nam (h/w=0.5) duy tri 2 frame
an = BehaviorAnalyzer(fps=30)
for _ in range(10):
    an.analyze([fake_track(2, 500, 200, 40, 100)])       # dung
an.analyze([fake_track(2, 500, 240, 100, 50)])           # nam frame 1
ev = an.analyze([fake_track(2, 500, 240, 100, 50)])      # nam frame 2 -> bao
check("te nga (sup aspect duy tri 2 frame)", any(e["type"] == "fall" for e in ev))

# 2d. Khong bao te nga khi chi dung yen
an = BehaviorAnalyzer(fps=30)
ev_all = []
for _ in range(15):
    ev_all += an.analyze([fake_track(3, 500, 200, 40, 100)])
check("khong bao nham te nga khi dung yen",
      not any(e["type"] == "fall" for e in ev_all))

# 2e. Chay: 20px/frame, h=100, fps=30 -> 6 h/s > nguong 1.8
an = BehaviorAnalyzer(fps=30, run_speed_thresh=1.8)
ev_all = []
for i in range(12):
    ev_all += an.analyze([fake_track(4, 100 + i * 20, 200, 40, 100)])
check("chay bat thuong", any(e["type"] == "running" for e in ev_all))

# 2f. Di bo cham (2px/frame -> 0.6 h/s) khong bao chay
an = BehaviorAnalyzer(fps=30, run_speed_thresh=1.8)
ev_all = []
for i in range(12):
    ev_all += an.analyze([fake_track(5, 100 + i * 2, 200, 40, 100)])
check("khong bao nham khi di bo", not any(e["type"] == "running" for e in ev_all))

# 2g. Buoc nhay dot bien (ID switch/teleport) khong bi tinh la chay
an = BehaviorAnalyzer(fps=30, run_speed_thresh=1.8)
ev_all = []
for _ in range(6):
    ev_all += an.analyze([fake_track(6, 100, 200, 40, 100)])
for _ in range(6):
    ev_all += an.analyze([fake_track(6, 900, 200, 40, 100)])  # nhay 800px 1 lan
check("teleport (ID switch) khong bao chay",
      not any(e["type"] == "running" for e in ev_all))

# 2h. Tu tap: 5 nguoi duy tri 10 frame
an = BehaviorAnalyzer(fps=30, crowd_thresh=5)
ev_all = []
for _ in range(10):
    ev_all += an.analyze([fake_track(i, 100 + i * 80, 200, 40, 100)
                          for i in range(5)])
check("tu tap dong nguoi (duy tri 10 frame)",
      any(e["type"] == "crowd" for e in ev_all))

# 2i. Su kien co severity
check("su kien mang muc do nghiem trong",
      all("severity" in e for e in ev_all))

# 2j. Ke thua lich su khi ID switch luc te nga: dung (ID 1) -> detector mat
# dau 5 frame -> nam xuat hien lai voi ID MOI gan vi tri cu -> van bao te nga
an = BehaviorAnalyzer(fps=30)
for _ in range(10):
    an.analyze([fake_track(1, 500, 200, 40, 100)])   # dung, ID 1
for _ in range(5):
    an.analyze([])                                    # mat dau khi dang nga
ev_all = []
for _ in range(3):
    ev_all += an.analyze([fake_track(7, 510, 240, 100, 50)])  # nam, ID 7
check("ke thua lich su qua ID switch -> van bat te nga",
      any(e["type"] == "fall" for e in ev_all))

# 2k. ID moi xuat hien XA vi tri track cu khong duoc ke thua
an = BehaviorAnalyzer(fps=30)
for _ in range(10):
    an.analyze([fake_track(1, 500, 200, 40, 100)])
for _ in range(5):
    an.analyze([])
ev_all = []
for _ in range(3):
    ev_all += an.analyze([fake_track(8, 900, 240, 100, 50)])  # nam nhung o xa
check("nguoi nam moi o xa khong ke thua nham lich su",
      not any(e["type"] == "fall" for e in ev_all))

# 2l. Don dep lich su + bo dem cua track chet
an = BehaviorAnalyzer(fps=30)
an.analyze([fake_track(9, 100, 100, 40, 100)])
for _ in range(70):
    an.analyze([])
check("don dep track het han", 9 not in an.history
      and not any(k[1] == 9 for k in an.counters))

# --- 3. AlertManager: cooldown + log ---
print("[3] AlertManager")
mgr = AlertManager(cooldown=30, output_dir="data/outputs", save_snapshots=False)
evs = [{"type": "running", "track_id": 4, "bbox": None,
        "msg": "test", "severity": "medium"}]
first = mgr.process(evs)
second = mgr.process(evs)  # ngay lap tuc -> bi cooldown chan
check("canh bao dau tien di qua", len(first) == 1)
check("canh bao lap lai bi chan boi cooldown", len(second) == 0)
check("log CSV duoc tao", os.path.exists("data/outputs/alerts.csv"))

print()
if failures:
    print(f"THAT BAI: {len(failures)} test loi: {failures}")
    sys.exit(1)
print("TAT CA TEST PASS")
