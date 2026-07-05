"""Phat hien + theo doi nguoi bang YOLOv8 va ByteTrack tich hop san cua Ultralytics."""
import os

from ultralytics import YOLO

import config

PERSON_CLASS = 0  # class "person" trong COCO


class PersonTracker:
    def __init__(self, model_path="models/yolov8n.pt", conf_thres=0.5,
                 min_box_h=config.MIN_BBOX_HEIGHT):
        # Neu file model chua ton tai, dung ten chuan de Ultralytics tu tai ve
        if not os.path.exists(model_path):
            model_path = os.path.basename(model_path)
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.min_box_h = min_box_h  # bo qua bbox qua nho — thuong la nhieu

    def track(self, frame):
        """Chay detect + track tren 1 frame.

        Returns:
            list[dict]: moi phan tu gom {id, bbox: (x1, y1, x2, y2), conf}
        """
        result = self.model.track(
            frame,
            conf=self.conf_thres,
            classes=[PERSON_CLASS],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

        tracks = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, conf in zip(xyxy, ids, confs):
                if y2 - y1 < self.min_box_h:
                    continue
                tracks.append({
                    "id": int(tid),
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "conf": float(conf),
                })
        return tracks

    def reset(self):
        """Reset trang thai tracker khi doi sang video khac."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()
