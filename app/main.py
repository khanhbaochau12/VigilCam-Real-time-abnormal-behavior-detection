"""Dashboard Streamlit: giam sat truc tiep + lich su canh bao.

- Giao dien thuan chu (khong icon), ho tro tieng Viet / English.
- 3 tuy chon mau nen: den, trang, xanh navy (ap qua CSS).
- Thong diep canh bao duoc dich tai tang UI tu du lieu co cau truc
  cua analyzer, nen doi ngon ngu khong can sua logic phan tich.
"""
import glob
import os
import tempfile
import time
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st

import config
from alert import AlertManager
from analyzer import BehaviorAnalyzer
from detection import PersonTracker
from utils import draw_roi, draw_tracks, fit_width, parse_roi

MAX_LOG_ROWS = 200      # gioi han so canh bao giu trong session
SHOWN_ALERTS = 12       # so canh bao hien thi tren panel
DISPLAY_MAX_W = 960     # chieu rong toi da cua frame hien thi

# ---------------- Ngon ngu ----------------
STRINGS = {
    "vi": {
        "title": "Camera AI — Giám sát hành vi bất thường",
        "badge_live": "ĐANG GIÁM SÁT", "badge_idle": "CHỜ KHỞI ĐỘNG",
        "settings": "Cấu hình", "display": "Giao diện",
        "language": "Ngôn ngữ", "background": "Màu nền",
        "theme_black": "Đen", "theme_white": "Trắng", "theme_navy": "Xanh navy",
        "source_model": "Nguồn và mô hình", "video_source": "Nguồn video",
        "src_upload": "Tải file lên", "src_webcam": "Webcam", "src_rtsp": "RTSP/URL",
        "upload_label": "Video giám sát", "url_label": "RTSP/HTTP URL",
        "model": "Model YOLO", "model_help": "yolov8n nhanh hơn, yolov8s chính xác hơn",
        "conf": "Ngưỡng confidence",
        "skip": "Xử lý 1 frame mỗi N frame",
        "skip_help": "Tăng để chạy nhanh hơn trên máy yếu",
        "rules": "Luật phát hiện",
        "run_thresh": "Ngưỡng tốc độ chạy (chiều cao bbox/giây)",
        "crowd_thresh": "Số người coi là tụ tập",
        "roi": "Vùng cấm (x,y; x,y; ...)",
        "roi_help": "Để trống nếu không dùng. Tối thiểu 3 điểm.",
        "roi_err": "ROI không hợp lệ — cần ít nhất 3 điểm dạng 'x,y' cách nhau bởi ';'",
        "confirm_note": "Cảnh báo chỉ phát khi hành vi duy trì liên tục đủ số frame "
                        "xác nhận (chống báo nhầm do nhiễu).",
        "alerts_cfg": "Cảnh báo",
        "email": "Gửi email (cấu hình trong .env)",
        "sms": "Gửi SMS Twilio (cấu hình trong .env)",
        "cooldown": "Cooldown cảnh báo (giây)",
        "tab_live": "Giám sát trực tiếp", "tab_history": "Lịch sử cảnh báo",
        "start": "Bắt đầu", "stop": "Dừng",
        "m_people": "Người trong khung", "m_fps": "FPS xử lý",
        "m_alerts": "Cảnh báo phiên này", "m_time": "Thời gian chạy",
        "recent_alerts": "Cảnh báo gần nhất", "no_alerts": "Chưa có cảnh báo nào.",
        "filter_type": "Lọc theo loại", "total_alerts": "Tổng cảnh báo",
        "no_history": "Chưa có cảnh báo nào được ghi nhận.",
        "download_csv": "Tải CSV", "clear_history": "Xóa toàn bộ lịch sử",
        "snapshots": "Ảnh chụp khoảnh khắc gần nhất",
        "preview_caption": "Khung hình đầu tiên — vùng đỏ là khu vực cấm. "
                           "Chỉnh ROI ở sidebar rồi nhấn Bắt đầu.",
        "open_fail": "Không mở được nguồn video. Kiểm tra lại file/URL/webcam.",
        "reconnecting": "Mất kết nối nguồn video — đang thử kết nối lại ({i}/{n})...",
        "stream_lost": "Mất kết nối nguồn video sau {n} lần thử lại. Kiểm tra camera/mạng rồi nhấn Bắt đầu.",
        "prompt": "Chọn nguồn video ở sidebar rồi nhấn Bắt đầu. "
                  "Log và ảnh chụp được lưu tại `{dir}/`.",
        "finished": "Kết thúc lúc {t} — đã xử lý {n} frame, {a} cảnh báo.",
        "frame_progress": "Frame {i}/{n}",
        "type_intrusion": "Xâm nhập vùng cấm", "type_fall": "Té ngã",
        "type_running": "Chạy bất thường", "type_crowd": "Tụ tập đông người",
        "sev_critical": "NGHIÊM TRỌNG", "sev_high": "CAO", "sev_medium": "TRUNG BÌNH",
        "msg_intrusion": "ID {id} xâm nhập khu vực cấm",
        "msg_fall": "ID {id} có dấu hiệu té ngã",
        "msg_running": "ID {id} chạy bất thường (tốc độ {speed})",
        "msg_crowd": "Tụ tập đông người: {n} người trong khung hình",
    },
    "en": {
        "title": "Camera AI — Abnormal Behavior Monitoring",
        "badge_live": "MONITORING", "badge_idle": "STANDBY",
        "settings": "Settings", "display": "Display",
        "language": "Language", "background": "Background",
        "theme_black": "Black", "theme_white": "White", "theme_navy": "Navy",
        "source_model": "Source and model", "video_source": "Video source",
        "src_upload": "Upload file", "src_webcam": "Webcam", "src_rtsp": "RTSP/URL",
        "upload_label": "Surveillance video", "url_label": "RTSP/HTTP URL",
        "model": "YOLO model", "model_help": "yolov8n is faster, yolov8s is more accurate",
        "conf": "Confidence threshold",
        "skip": "Process 1 of every N frames",
        "skip_help": "Increase to run faster on weak hardware",
        "rules": "Detection rules",
        "run_thresh": "Running speed threshold (bbox heights/second)",
        "crowd_thresh": "People count considered crowding",
        "roi": "Restricted zone (x,y; x,y; ...)",
        "roi_help": "Leave empty to disable. At least 3 points.",
        "roi_err": "Invalid ROI — need at least 3 'x,y' points separated by ';'",
        "confirm_note": "Alerts fire only when a behavior persists for the required "
                        "number of consecutive frames (noise suppression).",
        "alerts_cfg": "Alerts",
        "email": "Send email (configure in .env)",
        "sms": "Send SMS via Twilio (configure in .env)",
        "cooldown": "Alert cooldown (seconds)",
        "tab_live": "Live monitoring", "tab_history": "Alert history",
        "start": "Start", "stop": "Stop",
        "m_people": "People in frame", "m_fps": "Processing FPS",
        "m_alerts": "Alerts this session", "m_time": "Elapsed time",
        "recent_alerts": "Recent alerts", "no_alerts": "No alerts yet.",
        "filter_type": "Filter by type", "total_alerts": "Total alerts",
        "no_history": "No alerts recorded yet.",
        "download_csv": "Download CSV", "clear_history": "Clear all history",
        "snapshots": "Recent snapshots",
        "preview_caption": "First frame — the red area is the restricted zone. "
                           "Adjust the ROI in the sidebar, then press Start.",
        "open_fail": "Could not open the video source. Check the file/URL/webcam.",
        "reconnecting": "Video source lost — reconnecting ({i}/{n})...",
        "stream_lost": "Video source lost after {n} retries. Check the camera/network, then press Start.",
        "prompt": "Pick a video source in the sidebar, then press Start. "
                  "Logs and snapshots are saved to `{dir}/`.",
        "finished": "Finished at {t} — processed {n} frames, {a} alerts.",
        "frame_progress": "Frame {i}/{n}",
        "type_intrusion": "Restricted zone intrusion", "type_fall": "Fall",
        "type_running": "Abnormal running", "type_crowd": "Crowding",
        "sev_critical": "CRITICAL", "sev_high": "HIGH", "sev_medium": "MEDIUM",
        "msg_intrusion": "ID {id} entered the restricted zone",
        "msg_fall": "ID {id} possible fall detected",
        "msg_running": "ID {id} running abnormally (speed {speed})",
        "msg_crowd": "Crowding: {n} people in frame",
    },
}

# ---------------- Theme nen ----------------
THEMES = {
    "black": dict(bg="#0d0d0f", panel="#17171c", text="#e8e8e8",
                  muted="#9a9aa0", border="rgba(255,255,255,0.14)"),
    "white": dict(bg="#ffffff", panel="#f3f4f7", text="#20242c",
                  muted="#6b7280", border="rgba(0,0,0,0.15)"),
    "navy": dict(bg="#0b1f3a", panel="#13294b", text="#e8edf5",
                 muted="#9fb0c9", border="rgba(255,255,255,0.16)"),
}
SEV_COLOR = {"critical": "#e5484d", "high": "#e8871e", "medium": "#d4a72c"}

lang = st.session_state.get("lang_sel", "vi")
theme = st.session_state.get("theme_sel", "black")
T = STRINGS[lang]
C = THEMES[theme]

st.set_page_config(page_title=T["title"], layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(f"""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ visibility: hidden; }}
.block-container {{ padding-top: 1.2rem; }}
.stApp {{ background: {C['bg']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapsedControl"] button {{ color: {C['muted']}; }}
[data-testid="stSidebar"] {{ background: {C['panel']}; border-right: 1px solid {C['border']}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] summary {{ color: {C['text']}; }}
[data-testid="stCaptionContainer"], .stApp small {{ color: {C['muted']} !important; }}
div[data-testid="stMetric"] {{
  background: {C['panel']}; border: 1px solid {C['border']};
  border-radius: 8px; padding: 10px 14px;
}}
div[data-testid="stMetric"] label p {{ color: {C['muted']} !important; }}
div[data-testid="stMetricValue"] {{ color: {C['text']} !important; }}
button[data-baseweb="tab"] p {{ color: {C['muted']}; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: {C['text']}; }}
.alert-card {{
  border: 1px solid {C['border']}; border-left: 4px solid #999;
  border-radius: 6px; padding: 8px 12px; margin-bottom: 8px;
  font-size: .88rem; background: {C['panel']}; color: {C['text']};
}}
.alert-card .meta {{ color: {C['muted']}; font-size: .74rem; }}
.badge {{
  display: inline-block; padding: 3px 14px; border-radius: 4px;
  font-weight: 600; font-size: .82rem; letter-spacing: .04em; white-space: nowrap;
}}
.badge-live {{ background: rgba(229,72,77,.12); color: #e5484d; border: 1px solid #e5484d; }}
.badge-idle {{ background: transparent; color: {C['muted']}; border: 1px solid {C['border']}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_tracker(model_path):
    return PersonTracker(model_path)


def event_message(ev):
    """Dich su kien co cau truc cua analyzer sang thong diep theo ngon ngu UI."""
    d = ev.get("data", {})
    if ev["type"] == "intrusion":
        return T["msg_intrusion"].format(id=ev["track_id"])
    if ev["type"] == "fall":
        return T["msg_fall"].format(id=ev["track_id"])
    if ev["type"] == "running":
        return T["msg_running"].format(id=ev["track_id"], speed=d.get("speed", "?"))
    return T["msg_crowd"].format(n=d.get("count", "?"))


# ---------------- Trang thai session ----------------
if "running" not in st.session_state:
    st.session_state.running = False
    st.session_state.alert_log = []
    st.session_state.last_status = ""
    st.session_state.upload_key = None
    st.session_state.upload_path = None

# ---------------- Header ----------------
h_left, h_right = st.columns([6, 1.6])
h_left.markdown(f"## {T['title']}")
badge = (f'<span class="badge badge-live">{T["badge_live"]}</span>'
         if st.session_state.running
         else f'<span class="badge badge-idle">{T["badge_idle"]}</span>')
h_right.markdown(f'<div style="text-align:right;padding-top:14px">{badge}</div>',
                 unsafe_allow_html=True)

# ---------------- Sidebar: cau hinh ----------------
with st.sidebar:
    st.header(T["settings"])

    with st.expander(T["display"], expanded=True):
        st.selectbox(T["language"], ["vi", "en"], key="lang_sel",
                     format_func=lambda v: "Tiếng Việt" if v == "vi" else "English")
        st.selectbox(T["background"], list(THEMES), key="theme_sel",
                     format_func=lambda v: T[f"theme_{v}"])

    with st.expander(T["source_model"], expanded=True):
        source_type = st.radio(T["video_source"], ["upload", "webcam", "rtsp"],
                               format_func=lambda v: T[f"src_{v}"])
        video_source = None
        if source_type == "upload":
            uploaded = st.file_uploader(T["upload_label"],
                                        type=["mp4", "avi", "mov", "mkv"])
            if uploaded:
                key = f"{uploaded.name}-{uploaded.size}"
                if st.session_state.upload_key != key:
                    if st.session_state.upload_path and os.path.exists(st.session_state.upload_path):
                        os.unlink(st.session_state.upload_path)
                    tfile = tempfile.NamedTemporaryFile(
                        delete=False, suffix=os.path.splitext(uploaded.name)[1])
                    tfile.write(uploaded.read())
                    tfile.close()
                    st.session_state.upload_key = key
                    st.session_state.upload_path = tfile.name
                video_source = st.session_state.upload_path
        elif source_type == "webcam":
            video_source = 0
        else:
            url = st.text_input(T["url_label"],
                                placeholder="rtsp://user:pass@192.168.1.10:554/stream")
            if url.strip():
                video_source = url.strip()

        model_name = st.selectbox(T["model"], ["yolov8n.pt", "yolov8s.pt"],
                                  help=T["model_help"])
        conf_thres = st.slider(T["conf"], 0.1, 0.9, config.CONF_THRES, 0.05)
        frame_skip = st.slider(T["skip"], 1, 5, 1, help=T["skip_help"])

    with st.expander(T["rules"]):
        run_thresh = st.slider(T["run_thresh"], 0.5, 5.0,
                               config.RUN_SPEED_THRESH, 0.1)
        crowd_thresh = st.slider(T["crowd_thresh"], 2, 20, config.CROWD_THRESH)
        roi_text = st.text_input(T["roi"], config.DEFAULT_ROI, help=T["roi_help"])
        roi = parse_roi(roi_text)
        if roi_text.strip() and roi is None:
            st.error(T["roi_err"])
        st.caption(T["confirm_note"])

    with st.expander(T["alerts_cfg"]):
        email_enabled = st.checkbox(T["email"])
        sms_enabled = st.checkbox(T["sms"])
        cooldown = st.number_input(T["cooldown"], 5, 600,
                                   int(config.ALERT_COOLDOWN))

# ---------------- Tabs ----------------
tab_live, tab_history = st.tabs([T["tab_live"], T["tab_history"]])

with tab_live:
    c_start, c_stop, c_status = st.columns([1, 1, 4])
    if c_start.button(T["start"], type="primary", use_container_width=True,
                      disabled=video_source is None or st.session_state.running):
        st.session_state.running = True
        st.rerun()
    if c_stop.button(T["stop"], use_container_width=True,
                     disabled=not st.session_state.running):
        st.session_state.running = False
        st.rerun()
    if st.session_state.last_status and not st.session_state.running:
        c_status.caption(st.session_state.last_status)

    m1, m2, m3, m4 = st.columns(4)
    ph_people = m1.empty()
    ph_fps = m2.empty()
    ph_alerts = m3.empty()
    ph_time = m4.empty()

    col_video, col_alerts = st.columns([3, 1], gap="medium")
    frame_ph = col_video.empty()
    progress_ph = col_video.empty()
    col_alerts.markdown(f"#### {T['recent_alerts']}")
    alerts_ph = col_alerts.empty()


def set_metrics(people="—", fps="—", n_alerts="—", elapsed="—"):
    ph_people.metric(T["m_people"], people)
    ph_fps.metric(T["m_fps"], fps)
    ph_alerts.metric(T["m_alerts"], n_alerts)
    ph_time.metric(T["m_time"], elapsed)


def render_alerts():
    log = st.session_state.alert_log[-SHOWN_ALERTS:]
    if not log:
        alerts_ph.markdown(f"<div class='alert-card'>{T['no_alerts']}</div>",
                           unsafe_allow_html=True)
        return
    cards = []
    for a in reversed(log):
        color = SEV_COLOR.get(a["severity"], "#999")
        cards.append(
            f"<div class='alert-card' style='border-left-color:{color}'>"
            f"<b>{T.get('type_' + a['type'], a['type'])}</b> "
            f"<span style='color:{color};font-size:.72rem;font-weight:700'>"
            f"{T.get('sev_' + a['severity'], '')}</span><br>{event_message(a)}<br>"
            f"<span class='meta'>{a['time']}</span></div>")
    alerts_ph.markdown("".join(cards), unsafe_allow_html=True)


set_metrics()
render_alerts()

# ---------------- Tab lich su ----------------
with tab_history:
    log_path = os.path.join(config.OUTPUT_DIR, "alerts.csv")
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        if df.empty:
            st.info(T["no_history"])
        else:
            f1, f2 = st.columns([2, 1])
            sel_types = f1.multiselect(T["filter_type"],
                                       options=sorted(df["type"].unique()),
                                       format_func=lambda t: T.get(f"type_{t}", t))
            view = df[df["type"].isin(sel_types)] if sel_types else df
            view = view.sort_values("time", ascending=False)
            f2.metric(T["total_alerts"], len(view))
            st.dataframe(view, use_container_width=True, height=320, hide_index=True)
            d1, d2 = st.columns([1, 5])
            d1.download_button(T["download_csv"],
                               view.to_csv(index=False).encode("utf-8-sig"),
                               "alerts.csv", "text/csv", use_container_width=True)
            if d2.button(T["clear_history"]):
                os.remove(log_path)
                for p in glob.glob(os.path.join(config.OUTPUT_DIR, "*.jpg")):
                    os.remove(p)
                st.rerun()

            snaps = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "*.jpg")),
                           key=os.path.getmtime, reverse=True)[:8]
            if snaps:
                with st.expander(f"{T['snapshots']} ({len(snaps)})"):
                    for row_start in range(0, len(snaps), 4):
                        for c, p in zip(st.columns(4), snaps[row_start:row_start + 4]):
                            c.image(p, caption=os.path.basename(p),
                                    use_container_width=True)
    else:
        st.info(T["no_history"])

# ---------------- Xem truoc ROI khi chua chay ----------------
if (not st.session_state.running and video_source is not None
        and source_type == "upload"):
    cap = cv2.VideoCapture(video_source)
    ok, first = cap.read()
    cap.release()
    if ok:
        draw_roi(first, roi)
        frame_ph.image(cv2.cvtColor(fit_width(first, DISPLAY_MAX_W), cv2.COLOR_BGR2RGB),
                       caption=T["preview_caption"])

# ---------------- Vong lap xu ly ----------------
if st.session_state.running and video_source is not None:
    tracker = load_tracker(f"models/{model_name}")
    tracker.conf_thres = conf_thres
    tracker.reset()

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        st.session_state.running = False
        st.error(T["open_fail"])
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 120 else 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # fps hieu dung cua analyzer = fps / frame_skip vi chi xu ly 1/N frame
        analyzer = BehaviorAnalyzer(roi=roi, fps=fps / frame_skip,
                                    run_speed_thresh=run_thresh,
                                    crowd_thresh=crowd_thresh)
        alert_mgr = AlertManager(cooldown=cooldown, email_enabled=email_enabled,
                                 sms_enabled=sms_enabled)

        # Nguon stream (webcam/RTSP) duoc tu dong ket noi lai khi rot;
        # file thi het frame nghia la het video
        is_stream = source_type != "upload"
        RECONNECT_TRIES = 5
        RECONNECT_WAIT_S = 2

        frame_idx = 0
        processed = 0
        session_alerts = 0
        fail_count = 0
        t_start = time.time()
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                if not is_stream:
                    break
                fail_count += 1
                if fail_count > RECONNECT_TRIES:
                    st.error(T["stream_lost"].format(n=RECONNECT_TRIES))
                    break
                progress_ph.warning(T["reconnecting"].format(i=fail_count,
                                                             n=RECONNECT_TRIES))
                cap.release()
                time.sleep(RECONNECT_WAIT_S)
                cap = cv2.VideoCapture(video_source)
                continue
            fail_count = 0
            frame_idx += 1
            if frame_idx % frame_skip:
                continue

            tracks = tracker.track(frame)
            events = analyzer.analyze(tracks)
            for ev in events:
                ev["msg"] = event_message(ev)

            alerted = {ev["track_id"]: ev["type"]
                       for ev in events if ev["track_id"] is not None}
            draw_tracks(frame, tracks, alerted)
            draw_roi(frame, roi)

            new_alerts = alert_mgr.process(events, frame)
            if new_alerts:
                session_alerts += len(new_alerts)
                st.session_state.alert_log.extend(new_alerts)
                del st.session_state.alert_log[:-MAX_LOG_ROWS]
                render_alerts()

            frame_ph.image(cv2.cvtColor(fit_width(frame, DISPLAY_MAX_W),
                                        cv2.COLOR_BGR2RGB),
                           use_container_width=True)
            if total_frames > 0:
                progress_ph.progress(
                    min(frame_idx / total_frames, 1.0),
                    text=T["frame_progress"].format(i=frame_idx, n=total_frames))

            processed += 1
            elapsed = time.time() - t_start
            set_metrics(len(tracks), f"{processed / max(elapsed, 1e-6):.1f}",
                        session_alerts, f"{int(elapsed // 60)}:{int(elapsed % 60):02d}")

        cap.release()
        st.session_state.running = False
        st.session_state.last_status = T["finished"].format(
            t=datetime.now().strftime("%H:%M:%S"), n=frame_idx, a=session_alerts)
        st.rerun()

if not st.session_state.running and video_source is None:
    frame_ph.info(T["prompt"].format(dir=config.OUTPUT_DIR))
