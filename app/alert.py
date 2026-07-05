"""Quan ly canh bao: loc trung lap (cooldown), log CSV, luu anh, gui email/SMS."""
import csv
import os
import smtplib
import threading
import time
from datetime import datetime
from email.mime.text import MIMEText

import cv2

import config


def send_email_alert(subject, body):
    """Gui email canh bao qua SMTP. Duoc goi trong thread rieng."""
    if not (config.SENDER_EMAIL and config.SENDER_PASSWORD and config.RECIPIENT_EMAIL):
        print("[alert] Thieu cau hinh SMTP trong .env, bo qua gui email")
        return
    try:
        msg = MIMEText(body, "plain", "utf-8")
        msg["From"] = config.SENDER_EMAIL
        msg["To"] = config.RECIPIENT_EMAIL
        msg["Subject"] = subject
        with smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT, timeout=15) as server:
            server.starttls()
            server.login(config.SENDER_EMAIL, config.SENDER_PASSWORD)
            server.send_message(msg)
    except Exception as e:
        print(f"[alert] Gui email that bai: {e}")


def send_sms_alert(message):
    """Gui SMS qua Twilio (tuy chon). Duoc goi trong thread rieng."""
    if not (config.TWILIO_ACCOUNT_SID and config.TWILIO_AUTH_TOKEN
            and config.TWILIO_FROM and config.RECIPIENT_PHONE):
        print("[alert] Thieu cau hinh Twilio trong .env, bo qua gui SMS")
        return
    try:
        from twilio.rest import Client
        client = Client(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN)
        client.messages.create(body=message, from_=config.TWILIO_FROM,
                               to=config.RECIPIENT_PHONE)
    except Exception as e:
        print(f"[alert] Gui SMS that bai: {e}")


class AlertManager:
    def __init__(self, cooldown=config.ALERT_COOLDOWN, output_dir=config.OUTPUT_DIR,
                 email_enabled=False, sms_enabled=False, save_snapshots=True):
        self.cooldown = cooldown
        self.output_dir = output_dir
        self.email_enabled = email_enabled
        self.sms_enabled = sms_enabled
        self.save_snapshots = save_snapshots
        self.last_fired = {}  # (type, track_id) -> timestamp
        os.makedirs(output_dir, exist_ok=True)
        self.log_path = os.path.join(output_dir, "alerts.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["time", "type", "severity", "track_id", "message"])

    def process(self, events, frame=None):
        """Nhan events tho tu analyzer, tra ve cac canh bao moi da qua cooldown."""
        fired = []
        now = time.time()
        for ev in events:
            key = (ev["type"], ev["track_id"])
            if now - self.last_fired.get(key, 0) < self.cooldown:
                continue
            self.last_fired[key] = now
            ev = dict(ev, time=datetime.now().strftime("%H:%M:%S"))
            fired.append(ev)
            self._dispatch(ev, frame)
        return fired

    def _dispatch(self, ev, frame):
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                    ev["type"], ev.get("severity", "medium"),
                                    ev["track_id"], ev.get("msg", "")])
        if self.save_snapshots and frame is not None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # den ms, tranh trung ten
            name = f"{ts}_{ev['type']}_id{ev['track_id']}.jpg"
            cv2.imwrite(os.path.join(self.output_dir, name), frame)
        # Gui email/SMS trong thread rieng de khong chan vong lap xu ly frame
        if self.email_enabled:
            threading.Thread(
                target=send_email_alert,
                args=(f"[Camera AI] {ev['type']}", ev.get("msg", "")),
                daemon=True,
            ).start()
        if self.sms_enabled:
            threading.Thread(target=send_sms_alert, args=(ev.get("msg", ""),),
                             daemon=True).start()
