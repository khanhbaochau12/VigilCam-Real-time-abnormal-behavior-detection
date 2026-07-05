"""Cau hinh trung tam cua he thong. Cac gia tri nhay cam doc tu .env."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Model ---
MODEL_PATH = os.getenv("MODEL_PATH", "models/yolov8n.pt")
CONF_THRES = float(os.getenv("CONF_THRES", "0.5"))
MIN_BBOX_HEIGHT = int(os.getenv("MIN_BBOX_HEIGHT", "24"))  # bo qua detection qua nho (nhieu)

# --- Phan tich hanh vi ---
HISTORY_LEN = 45             # so frame lich su (~1.5s @30fps) — phai du dai de con
                             # thay tu the DUNG truoc khi nga voi ca cu nga cham
MIN_HISTORY = 5              # can toi thieu bao nhieu frame moi bat dau phan tich
TRACK_EXPIRE_FRAMES = 60     # xoa lich su track neu vang mat qua so frame nay

# Toc do chuan hoa theo chieu cao bbox (don vi: chieu-cao-bbox / giay)
# de bot phu thuoc do phan giai va khoang cach toi camera
RUN_SPEED_THRESH = float(os.getenv("RUN_SPEED_THRESH", "1.8"))
FALL_ASPECT_MAX = float(os.getenv("FALL_ASPECT_MAX", "0.85"))   # h/w duoi nguong nay => tu the nam ro rang
FALL_DROP_RATIO = float(os.getenv("FALL_DROP_RATIO", "0.6"))    # aspect < 60% DINH aspect gan day => da sup xuong
CROWD_THRESH = int(os.getenv("CROWD_THRESH", "5"))              # so nguoi trong khung hinh => tu tap

# Dieu kien phai duy tri lien tuc du so frame nay moi phat canh bao (chong nhieu 1-frame)
CONFIRM_FRAMES = {
    "intrusion": 3,
    "fall": 2,
    "running": 3,
    "crowd": 10,
}

# Muc do nghiem trong theo loai su kien (dung cho UI va log)
SEVERITY = {
    "fall": "critical",
    "intrusion": "high",
    "running": "medium",
    "crowd": "medium",
}

# --- Canh bao ---
ALERT_COOLDOWN = float(os.getenv("ALERT_COOLDOWN", "30"))  # giay giua 2 canh bao cung loai/cung track
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "data/outputs")

# --- ROI mac dinh (polygon vung cam, toa do pixel "x,y; x,y; ...") ---
DEFAULT_ROI = "200,200; 400,200; 400,400; 200,400"

# --- Email (SMTP) ---
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL")

# --- Twilio (tuy chon) ---
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM")
RECIPIENT_PHONE = os.getenv("RECIPIENT_PHONE")
