"""Phan tich hanh vi tu ket qua tracking bang cac luat (rule-based).

4 luat: xam nhap vung cam, te nga, chay bat thuong, tu tap dong nguoi.

Cac co che chong bao nham:
- Moi luat phai thoa man lien tuc du CONFIRM_FRAMES frame moi phat su kien
  (loai bo nhieu 1-frame do bbox rung hoac detection chap chon).
- Toc do tinh trung binh tren nhieu buoc va chuan hoa theo chieu cao bbox.
- Buoc di chuyen dot bien (> 2 lan chieu cao nguoi) bi loai khoi tinh toan
  toc do — thuong la do tracker gan nham ID (ID switch), khong phai chay.
- Te nga yeu cau: truoc do o tu the dung (aspect trung binh > 1.2) VA aspect
  sup xuong duoi nguong VA giam manh so voi trung binh lich su.
"""
from collections import deque

import cv2
import numpy as np

import config

TELEPORT_FACTOR = 2.0  # buoc nhay > 2 lan chieu cao bbox => coi la ID switch, bo qua
STANDING_ASPECT_MIN = 1.5  # DINH aspect gan day phai vuot nguong nay (ro rang tung dung thang)

# Ke thua lich su khi tracker cap ID moi: detector thuong MAT DAU nguoi dung
# luc te nga (mo chuyen dong + tu the la), nguoi nam xuat hien lai voi ID moi
# khong co qua khu "dang dung" — neu khong ke thua thi luat te nga cam mu.
REACQUIRE_FRAMES = 45   # ID cu bien mat toi da bao nhieu frame van cho ke thua (~1.5s)
REACQUIRE_DIST = 1.5    # khoang cach toi da = 1.5 lan chieu cao bbox cuoi cua ID cu


class BehaviorAnalyzer:
    def __init__(self, roi=None, fps=30,
                 run_speed_thresh=config.RUN_SPEED_THRESH,
                 fall_aspect_max=config.FALL_ASPECT_MAX,
                 fall_drop_ratio=config.FALL_DROP_RATIO,
                 crowd_thresh=config.CROWD_THRESH,
                 confirm_frames=None):
        self.roi = np.array(roi, np.int32) if roi else None
        self.fps = max(fps, 1)
        self.run_speed_thresh = run_speed_thresh
        self.fall_aspect_max = fall_aspect_max
        self.fall_drop_ratio = fall_drop_ratio
        self.crowd_thresh = crowd_thresh
        self.confirm_frames = dict(config.CONFIRM_FRAMES)
        if confirm_frames:
            self.confirm_frames.update(confirm_frames)
        self.history = {}    # track_id -> deque[(foot_x, foot_y, h, w)]
        self.last_seen = {}  # track_id -> frame_idx
        self.counters = {}   # (rule, track_id) -> so frame lien tiep thoa dieu kien
        self.frame_idx = 0

    def is_inside_roi(self, x, y):
        if self.roi is None:
            return False
        return cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0

    def analyze(self, tracks):
        """Cap nhat lich su va tra ve danh sach su kien bat thuong cua frame nay."""
        self.frame_idx += 1
        events = []

        for tr in tracks:
            tid = tr["id"]
            x1, y1, x2, y2 = tr["bbox"]
            cx = (x1 + x2) / 2
            h, w = y2 - y1, x2 - x1

            # ID moi xuat hien gan vi tri track vua bien mat -> ke thua lich su
            if tid not in self.history:
                self._try_adopt(tid, cx, y2)

            # Luu DIEM CHAN thay vi tam bbox: khi te nga, tam bbox tut xuong
            # dot ngot (do chieu cao giam mot nua) du nguoi khong di chuyen —
            # dung diem chan de thay doi tu the khong bi doc nham thanh toc do
            hist = self.history.setdefault(tid, deque(maxlen=config.HISTORY_LEN))
            hist.append((cx, y2, h, w))
            self.last_seen[tid] = self.frame_idx

            # 1) Xam nhap: diem chan (giua canh duoi bbox) nam trong vung cam
            if self._confirm("intrusion", tid, self.is_inside_roi(cx, y2)):
                events.append(self._event("intrusion", tid, tr["bbox"]))

            fall_cond = False
            run_cond = False
            speed = 0.0
            if len(hist) >= config.MIN_HISTORY:
                aspect = h / w if w > 0 else 10.0

                # 2) Te nga: so voi DINH aspect trong ~1.5s gan nhat (khong dung
                # trung binh cua so ngan — nga cham lam trung binh tut theo va
                # cu nga bi bo sot; dinh thi van giu duoc tu the dung truoc do)
                past_aspects = [ph / pw for _, _, ph, pw in list(hist)[:-3] if pw > 0]
                if past_aspects:
                    peak = max(past_aspects)
                    fall_cond = (aspect < self.fall_aspect_max
                                 and peak > STANDING_ASPECT_MIN
                                 and aspect < peak * self.fall_drop_ratio)

                # 3) Chay bat thuong
                speed = self._speed(hist)
                run_cond = speed > self.run_speed_thresh

            if self._confirm("fall", tid, fall_cond):
                events.append(self._event("fall", tid, tr["bbox"]))
            if self._confirm("running", tid, run_cond):
                events.append(self._event("running", tid, tr["bbox"],
                                          {"speed": round(speed, 1)}))

        # 4) Tu tap dong nguoi (phai duy tri du lau, tranh dem nham luc ID nhay)
        if self._confirm("crowd", None, len(tracks) >= self.crowd_thresh):
            events.append(self._event("crowd", None, None,
                                      {"count": len(tracks)}))

        self._cleanup()
        return events

    def _try_adopt(self, tid, fx, fy):
        """Tim track vua bien mat gan (fx, fy) nhat va chuyen lich su sang ID moi."""
        best, best_d = None, None
        for old, seen in self.last_seen.items():
            gap = self.frame_idx - seen
            if old == tid or old not in self.history or not 1 <= gap <= REACQUIRE_FRAMES:
                continue
            ox, oy, oh, _ = self.history[old][-1]
            d = float(np.hypot(fx - ox, fy - oy))
            if d <= oh * REACQUIRE_DIST and (best is None or d < best_d):
                best, best_d = old, d
        if best is not None:
            self.history[tid] = self.history.pop(best)
            self.last_seen.pop(best, None)
            for rule in ("intrusion", "fall", "running"):
                c = self.counters.pop((rule, best), None)
                if c:
                    self.counters[(rule, tid)] = c

    def _confirm(self, rule, tid, condition):
        """Chi tra ve True khi dieu kien da duy tri lien tuc du CONFIRM_FRAMES frame."""
        key = (rule, tid)
        if condition:
            self.counters[key] = self.counters.get(key, 0) + 1
        else:
            self.counters.pop(key, None)
        return self.counters.get(key, 0) >= self.confirm_frames[rule]

    def _speed(self, hist):
        """Toc do tren cua so toi da 5 buoc gan nhat.

        Don vi: chieu-cao-bbox / giay — chuan hoa theo kich thuoc nguoi trong
        anh de bot phu thuoc do phan giai va khoang cach camera.

        Dung DO DOI RONG (vi tri cuoi tru vi tri dau cua so) thay vi tong
        cac buoc: nhieu bbox rung ngau nhien gan nhu triet tieu nhau trong
        do doi rong, trong khi chuyen dong that thi cong don — tranh bao
        "chay" nham cho nguoi dung yen/nam co bbox nho bi rung.
        """
        pts = list(hist)[-6:]
        if len(pts) < 2:
            return 0.0
        avg_h = float(np.mean([p[2] for p in pts])) or 1.0
        # Co buoc nhay dot bien => tracker gan nham ID, bo qua cua so nay
        for (ax, ay, _, _), (bx, by, _, _) in zip(pts, pts[1:]):
            if float(np.hypot(bx - ax, by - ay)) > avg_h * TELEPORT_FACTOR:
                return 0.0
        net = float(np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]))
        px_per_frame = net / (len(pts) - 1)
        return px_per_frame * self.fps / avg_h

    def _cleanup(self):
        """Xoa lich su va bo dem cua cac track da bien mat de tranh ro ri bo nho."""
        expired = [tid for tid, seen in self.last_seen.items()
                   if self.frame_idx - seen > config.TRACK_EXPIRE_FRAMES]
        for tid in expired:
            self.history.pop(tid, None)
            self.last_seen.pop(tid, None)
            for rule in ("intrusion", "fall", "running"):
                self.counters.pop((rule, tid), None)

    @staticmethod
    def _event(etype, tid, bbox, data=None):
        """Su kien mang du lieu co cau truc; thong diep hien thi duoc dich
        o tang UI theo ngon ngu nguoi dung chon."""
        return {"type": etype, "track_id": tid, "bbox": bbox,
                "data": data or {},
                "severity": config.SEVERITY.get(etype, "medium")}
