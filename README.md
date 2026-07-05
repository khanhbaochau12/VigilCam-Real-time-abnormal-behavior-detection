# Camera AI — Giám sát hành vi bất thường

> Hệ thống thị giác máy tính phát hiện **realtime trên CPU** bốn loại hành vi bất thường từ camera giám sát: té ngã, xâm nhập vùng cấm, chạy bất thường, tụ tập đông người. Kèm dashboard song ngữ Việt/Anh, cảnh báo đa kênh, và bộ đánh giá định lượng trên benchmark công khai.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![License](https://img.shields.io/badge/License-MIT-green)

---

## Tính năng

| Hành vi | Cách phát hiện | Độ trễ cảnh báo |
|---------|----------------|-----------------|
| Té ngã | Tỷ lệ h/w bbox sụp so với **đỉnh** 1,5s gần nhất + đang ở tư thế nằm | ~100 ms |
| Xâm nhập vùng cấm | Điểm chân nằm trong polygon ROI | ~130 ms |
| Chạy bất thường | Tốc độ chuẩn hóa theo chiều cao bbox vượt ngưỡng | ~130 ms |
| Tụ tập đông người | Số người trong khung hình vượt ngưỡng | ~360 ms |

**Điểm nhấn kỹ thuật:**

- **~30 FPS trên CPU** (yolov8n) — không cần GPU; tầng phân tích tự xây chiếm <1% chi phí
- **Chống báo nhầm nhiều lớp**: xác nhận nhiều frame liên tiếp, kế thừa lịch sử track khi ID switch, tốc độ theo độ dời ròng (nhiễu bbox tự triệt tiêu), cooldown chống spam — ablation study cho thấy loại **10/10 false positive** không mất recall
- **Đánh giá trên 2 benchmark thật** (177 video, chỉ 1 báo nhầm): UR Fall **P 0.94 / F1 0.71**, Le2i **P 1.00 / F1 0.69** (môi trường góc camera thuận đạt **F1 0.88**); kiểm tra độ bền vững dưới ánh sáng yếu / phân giải thấp / che khuất
- **Sẵn sàng vận hành**: tự kết nối lại khi RTSP rớt, Docker healthcheck + auto-restart, cảnh báo email/SMS chạy thread riêng

## Kiến trúc

```
Nguồn video ──► YOLOv8 ──► ByteTrack ──► BehaviorAnalyzer ──► AlertManager
(file/webcam/    phát       gán ID        4 luật + chống       cooldown + log CSV
 RTSP)           hiện       theo dõi      nhiễu đa lớp         + snapshot + email/SMS
                                                │
                                          Dashboard Streamlit
                                    (song ngữ VI/EN · 3 theme nền)
```

## Cài đặt

Yêu cầu: Python 3.9+ (đã test trên 3.13), ~2GB đĩa cho dependencies.

```bash
git clone <repo-url>
cd camera-ai
python -m venv venv
venv\Scripts\activate          # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Chạy

```bash
streamlit run app/main.py
```

Mở http://localhost:8501. Model `yolov8n.pt` (~6MB) tự tải về lần chạy đầu.

## Hướng dẫn sử dụng

### 1. Chọn nguồn video

Sidebar → **Nguồn và mô hình**:

- **Tải file lên** — video `.mp4/.avi/.mov/.mkv` (tối đa 200MB)
- **Webcam** — camera mặc định của máy
- **RTSP/URL** — camera IP, ví dụ `rtsp://user:pass@192.168.1.10:554/stream`. Tự kết nối lại tối đa 5 lần khi rớt mạng

Chọn model (`yolov8n` nhanh / `yolov8s` chính xác hơn), ngưỡng confidence, và mức bỏ frame (máy yếu đặt 2–3).

### 2. Ngôn ngữ và giao diện

Sidebar → **Giao diện**: chọn Tiếng Việt / English và màu nền (Đen / Trắng / Xanh navy). Đổi ngôn ngữ áp dụng cho toàn bộ UI kể cả nội dung cảnh báo.

### 3. Vẽ vùng cấm (ROI)

Sidebar → **Luật phát hiện** → ô "Vùng cấm": nhập các đỉnh polygon theo định dạng `x,y; x,y; x,y` (tối thiểu 3 điểm, tọa độ pixel).

**Mẹo:** với video file, khung hình đầu tiên hiện ngay khi chọn file với vùng cấm tô đỏ — chỉnh tọa độ và xem kết quả trước khi nhấn Bắt đầu. Để trống nếu không dùng luật xâm nhập.

### 4. Bắt đầu giám sát

Nhấn **Bắt đầu**. Tab *Giám sát trực tiếp* hiển thị:

- 4 thẻ số liệu: người trong khung, FPS xử lý, số cảnh báo, thời gian chạy
- Video có khung màu quanh mỗi người (đổi màu khi có sự kiện) và vùng cấm tô đỏ
- Panel **Cảnh báo gần nhất** bên phải, phân mức: đỏ = nghiêm trọng (té ngã), cam = cao (xâm nhập), vàng = trung bình (chạy/tụ tập)

Mỗi cảnh báo tự động: ghi vào `data/outputs/alerts.csv` + lưu ảnh chụp khoảnh khắc + gửi email/SMS (nếu bật). Cảnh báo cùng loại trên cùng người chỉ lặp lại sau thời gian cooldown (mặc định 30s).

### 5. Xem lịch sử

Tab *Lịch sử cảnh báo*: bảng toàn bộ cảnh báo (lọc theo loại), nút **Tải CSV**, thư viện ảnh chụp, nút xóa lịch sử.

### 6. Cấu hình cảnh báo email / SMS

```bash
copy .env.example .env       # rồi điền thông tin thật
```

- **Gmail**: bật xác thực 2 bước → tạo [App Password](https://myaccount.google.com/apppasswords) → dán vào `SENDER_PASSWORD`
- **Twilio SMS** (tùy chọn): bỏ comment `twilio` trong `requirements.txt`, điền SID/token
- Bật từng kênh bằng checkbox trong sidebar → **Cảnh báo**. Thiếu cấu hình thì kênh đó tự bỏ qua, không làm dừng hệ thống

> Không commit file `.env` — đã có trong `.gitignore`.

## Tinh chỉnh ngưỡng

Chỉnh realtime trên sidebar, hoặc đặt mặc định trong `.env`:

| Biến | Mặc định | Ý nghĩa |
|------|----------|---------|
| `CONF_THRES` | 0.5 | Ngưỡng confidence YOLO |
| `RUN_SPEED_THRESH` | 1.8 | Tốc độ coi là chạy (chiều-cao-bbox/giây; đi bộ ~0.7–1.0) |
| `FALL_ASPECT_MAX` | 0.85 | h/w dưới ngưỡng → tư thế nằm |
| `FALL_DROP_RATIO` | 0.6 | Mức sụp so với đỉnh aspect 1,5s gần nhất |
| `CROWD_THRESH` | 5 | Số người coi là tụ tập |
| `ALERT_COOLDOWN` | 30 | Giây giữa 2 cảnh báo cùng loại/cùng người |

## Kiểm thử & đánh giá

```bash
venv\Scripts\python.exe smoke_test.py           # 19 test chức năng
venv\Scripts\python.exe evaluate.py             # 48 kịch bản có nhãn + ablation + benchmark + latency
venv\Scripts\python.exe evaluate_dataset.py     # UR Fall Detection — 70 video thật (~150MB lần đầu)
venv\Scripts\python.exe evaluate_conditions.py  # độ bền vững: tối / mờ / che khuất
venv\Scripts\python.exe evaluate_le2i.py        # Le2i đa môi trường (~9.4GB, cần ~20GB trống)
```

Kết quả chính (chi tiết trong [docs/BAO_CAO_DANH_GIA.md](docs/BAO_CAO_DANH_GIA.md), JSON gốc của các lần chạy tại [docs/results/](docs/results/)):

| Đánh giá | Kết quả |
|----------|---------|
| 48 kịch bản tổng hợp có nhiễu | F1 = 1.0 cả 4 luật |
| Ablation cơ chế xác nhận | 0 FP (bật) so với 10 FP (tắt), recall không đổi |
| UR Fall Detection (70 video) | Precision 0.944 · Recall 0.567 · F1 0.708 |
| Le2i (107 video, 2 môi trường) | Precision 1.000 · F1 0.688 (Coffee room: **F1 0.881**) |
| Ánh sáng yếu / mờ / che khuất | Precision giữ 0.93–1.0, recall giảm còn 0.40–0.53 |
| Hiệu năng | ~30 FPS CPU · latency cảnh báo 100–390 ms |

## Docker

```bash
docker compose up -d    # healthcheck + tự khởi động lại khi crash/reboot
```

## Cấu trúc dự án

```
app/
├── main.py       # Dashboard Streamlit (i18n, theme, vòng lặp xử lý)
├── detection.py  # YOLOv8 + ByteTrack (PersonTracker)
├── analyzer.py   # 4 luật hành vi + chống nhiễu + kế thừa track (BehaviorAnalyzer)
├── alert.py      # Cooldown, log CSV, snapshot, email/SMS (AlertManager)
├── utils.py      # Parse ROI, vẽ chú thích
└── config.py     # Tham số trung tâm, đọc .env
docs/
├── BAO_CAO_KY_THUAT.md   # Kiến trúc, thuật toán, triển khai
└── BAO_CAO_DANH_GIA.md   # Phương pháp + kết quả đánh giá đầy đủ
smoke_test.py / evaluate*.py   # Kiểm thử & đánh giá tái chạy được
```

## Hạn chế & lộ trình

- Recall té ngã bị giới hạn bởi detector (người nằm ở xa khó phát hiện) → hướng nâng cấp: **YOLOv8-pose**, fine-tune ảnh người nằm, camera IR cho ban đêm
- Té ngã dựa trên hình học bbox nên kém với camera gắn trần nhìn thẳng xuống
- Một phiên xử lý một nguồn video; đa camera cần tách worker + message queue
- ROI nhập tọa độ số; kế hoạch: vẽ bằng chuột (streamlit-drawable-canvas)

## Dataset & trích dẫn

Đánh giá sử dụng các bộ dữ liệu công khai (không kèm trong repo, script tự tải):

- **UR Fall Detection** — B. Kwolek, M. Kepski, *Human fall detection on embedded platform using depth maps and wireless accelerometer*, CMPB 2014
- **Le2i Fall Detection** — I. Charfi et al., *Optimised spatio-temporal descriptors for real-time fall detection*, JEI 2013

## Giấy phép

MIT — xem [LICENSE](LICENSE).
