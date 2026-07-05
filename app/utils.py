"""Ham ho tro: parse ROI, ve bbox va vung cam len frame."""
import cv2
import numpy as np

# Mau BGR theo loai su kien
ALERT_COLORS = {
    "intrusion": (0, 0, 255),
    "fall": (0, 100, 255),
    "running": (0, 200, 255),
    "crowd": (255, 0, 255),
}
TRACK_COLOR = (0, 255, 0)
ROI_COLOR = (0, 0, 255)


def parse_roi(text):
    """Parse chuoi 'x,y; x,y; ...' thanh list toa do polygon.

    Tra ve None neu khong hop le hoac it hon 3 diem.
    """
    try:
        pts = []
        for pair in text.split(";"):
            pair = pair.strip()
            if not pair:
                continue
            x, y = pair.split(",")
            pts.append((int(float(x)), int(float(y))))
        return pts if len(pts) >= 3 else None
    except ValueError:
        return None


def draw_tracks(frame, tracks, alerted_ids=None):
    """Ve bbox cho moi track; track dang co su kien duoc to mau theo loai.

    Nhan ID duoc ve tren nen dac de doc duoc tren moi phong nen.
    """
    alerted_ids = alerted_ids or {}
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        color = ALERT_COLORS.get(alerted_ids.get(tr["id"]), TRACK_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tr['id']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ly = max(y1, th + 8)
        cv2.rectangle(frame, (x1, ly - th - 8), (x1 + tw + 8, ly), color, -1)
        cv2.putText(frame, label, (x1 + 4, ly - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_roi(frame, roi):
    """Ve vung cam: vien do + to mo ben trong de nhin ro pham vi."""
    if roi:
        pts = np.array(roi, np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], ROI_COLOR)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [pts], True, ROI_COLOR, 2)
        cv2.putText(frame, "RESTRICTED", tuple(pts[0] + np.array([4, 20])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ROI_COLOR, 2, cv2.LINE_AA)
    return frame


def fit_width(frame, max_w):
    """Thu nho frame ve chieu rong toi da de hien thi (giam tai truyen websocket)."""
    h, w = frame.shape[:2]
    if w <= max_w:
        return frame
    scale = max_w / w
    return cv2.resize(frame, (max_w, int(h * scale)))
