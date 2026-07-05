# BÁO CÁO KỸ THUẬT

## Hệ thống Camera AI giám sát hành vi bất thường

**Ngày hoàn thành:** 04/07/2026
**Công nghệ chính:** Python · YOLOv8 · ByteTrack · OpenCV · Streamlit

---

## 1. Giới thiệu

### 1.1. Bài toán

Xây dựng hệ thống thị giác máy tính phát hiện **tự động, thời gian thực** bốn loại hành vi bất thường từ camera giám sát:

1. **Xâm nhập khu vực cấm** — người đi vào vùng được đánh dấu (ROI)
2. **Té ngã** — người đột ngột chuyển từ tư thế đứng sang nằm
3. **Chạy bất thường** — di chuyển với tốc độ vượt ngưỡng
4. **Tụ tập đông người** — số người trong khung hình vượt ngưỡng

### 1.2. Phạm vi

Sản phẩm gồm: pipeline xử lý video (phát hiện → theo dõi → phân tích), dashboard giám sát trực quan, và cơ chế cảnh báo đa kênh (giao diện, log CSV, ảnh chụp, email, SMS). Hệ thống chạy được trên CPU máy tính phổ thông, hỗ trợ ba nguồn video: file, webcam, luồng RTSP.

---

## 2. Kiến trúc hệ thống

### 2.1. Pipeline xử lý

```
Nguồn video ──► Phát hiện người ──► Theo dõi (gán ID) ──► Phân tích hành vi ──► Quản lý cảnh báo
(file/webcam/     YOLOv8n            ByteTrack             4 luật + chống nhiễu    cooldown + phân phối
 RTSP)            (Ultralytics)      (tích hợp sẵn)        (BehaviorAnalyzer)      (AlertManager)
                                                                                        │
                                          ┌─────────────────────────────┬──────────────┼──────────┐
                                          ▼                             ▼              ▼          ▼
                                    Dashboard Streamlit           Log CSV        Ảnh chụp     Email/SMS
                                    (hiển thị + điều khiển)    (alerts.csv)    (snapshot)   (thread riêng)
```

### 2.2. Cấu trúc mã nguồn

| Module | Lớp/hàm chính | Trách nhiệm |
|--------|---------------|-------------|
| `app/detection.py` | `PersonTracker` | Phát hiện người (YOLOv8, lớp COCO 0) + gán ID theo dõi (ByteTrack) |
| `app/analyzer.py` | `BehaviorAnalyzer` | 4 luật phân tích hành vi trên lịch sử chuyển động của từng track |
| `app/alert.py` | `AlertManager` | Lọc trùng lặp (cooldown), ghi log, lưu ảnh, gửi email/SMS |
| `app/utils.py` | `parse_roi`, `draw_*` | Parse polygon ROI, vẽ chú thích lên frame |
| `app/config.py` | — | Tham số tập trung; giá trị nhạy cảm đọc từ `.env` |
| `app/main.py` | — | Dashboard Streamlit, vòng lặp xử lý chính |

Mỗi module độc lập, giao tiếp qua cấu trúc dữ liệu thuần (list/dict), nên có thể kiểm thử riêng lẻ không cần giao diện (xem `smoke_test.py`).

---

## 3. Lựa chọn công nghệ

| Thành phần | Lựa chọn | Lý do |
|------------|----------|-------|
| Phát hiện đối tượng | YOLOv8n (Ultralytics) | Cân bằng tốc độ/độ chính xác tốt nhất cho CPU; 6 MB; API ổn định |
| Theo dõi đối tượng | ByteTrack **tích hợp sẵn trong Ultralytics** | `model.track(persist=True)` — không cần thư viện tracking ngoài (boxmot), tránh xung đột phiên bản và sai lệch API |
| Giao diện | Streamlit | Dashboard web nhanh, không cần frontend riêng |
| Xử lý video | OpenCV | Chuẩn công nghiệp, hỗ trợ file/webcam/RTSP cùng một API |
| Cảnh báo | SMTP + Twilio (tùy chọn) | Email phổ biến, không tốn phí; SMS cho tình huống khẩn |

**Quyết định thiết kế đáng chú ý:** phương án ban đầu dùng thư viện `boxmot` cho ByteTrack đã bị loại bỏ vì API không tương thích (yêu cầu frame thật thay vì shape, định dạng input/output 6–8 cột khác tài liệu tham khảo). Dùng tracking tích hợp sẵn của Ultralytics loại bỏ hoàn toàn lớp rủi ro này.

---

## 4. Thuật toán phân tích hành vi

Mỗi người được theo dõi qua `track_id` với lịch sử tối đa 20 frame gần nhất: `(cx, cy, h, w)` — tâm bbox, chiều cao, chiều rộng. Phân tích chỉ bắt đầu khi track có ≥ 5 frame lịch sử.

### 4.1. Chuẩn hóa tốc độ

Tốc độ pixel/frame phụ thuộc độ phân giải và khoảng cách tới camera, không dùng trực tiếp được. Hệ thống chuẩn hóa theo **chiều cao bbox của chính người đó**:

```
v = (trung bình quãng đường 5 bước gần nhất) × FPS / (chiều cao bbox trung bình)
```

Đơn vị kết quả: *chiều-cao-thân-người / giây*. Người cao 1,7 m đi bộ ~1,4 m/s tương đương ~0,8 h/s; chạy vượt ~2 h/s. Ngưỡng mặc định **1,8 h/s** nằm giữa hai vùng này và bất biến với độ phân giải video.

Khi bật chế độ bỏ frame (xử lý 1/N frame), FPS hiệu dụng truyền vào analyzer là `FPS/N` để công thức tốc độ vẫn đúng.

### 4.2. Bốn luật phát hiện

| Luật | Điều kiện | Mức độ |
|------|-----------|--------|
| **Xâm nhập** | Điểm chân (trung điểm cạnh dưới bbox) nằm trong polygon ROI — kiểm tra bằng `cv2.pointPolygonTest`. Dùng điểm chân thay vì tâm bbox để tránh báo nhầm khi người đứng *sau* vùng cấm nhưng bbox đè lên | Cao |
| **Té ngã** | Đồng thời: (a) tỷ lệ `h/w < 0,85` (tư thế nằm rõ ràng); (b) **đỉnh** `h/w` trong ~1,5 giây gần nhất `> 1,5` (vừa mới đứng thẳng); (c) tỷ lệ hiện tại `< 60%` đỉnh đó (đã sụp xuống). Dùng đỉnh thay vì trung bình cửa sổ ngắn để bắt được cả cú **ngã chậm** (~1,3s) — trung bình sẽ tụt theo cú ngã và bỏ sót | Nghiêm trọng |
| **Chạy** | Tốc độ chuẩn hóa `v > 1,8` h/s | Trung bình |
| **Tụ tập** | Số người trong khung hình `≥ 5` | Trung bình |

### 4.3. Cơ chế chống báo nhầm (false positive)

Đây là phần được thiết kế kỹ nhất vì hệ thống giám sát báo nhầm nhiều sẽ bị người vận hành bỏ qua:

1. **Xác nhận nhiều frame liên tiếp** — mỗi luật phải thỏa mãn liên tục đủ số frame quy định mới phát sự kiện: xâm nhập 3 frame, té ngã 2, chạy 3, tụ tập 10. Điều kiện gián đoạn dù chỉ 1 frame sẽ reset bộ đếm. Cơ chế này loại bỏ nhiễu 1-frame do bbox rung hoặc detection chập chờn.
2. **Loại bước nhảy "teleport"** — khi tracker gán nhầm ID (ID switch), vị trí "di chuyển" hàng trăm pixel trong 1 frame. Bước di chuyển > 2 lần chiều cao bbox bị loại khỏi tính toán tốc độ, tránh báo "chạy" giả.
3. **Lọc detection nhiễu** — bbox có chiều cao < 24 px bị bỏ qua ngay từ tầng phát hiện.
4. **Điều kiện té ngã kép** — yêu cầu cả "đang nằm" VÀ "trước đó đứng" VÀ "sụp đột ngột" nên người ngồi xổm, người bị che khuất một nửa, hoặc người vốn nằm sẵn không kích hoạt cảnh báo.
5. **Cooldown cảnh báo** — cùng loại sự kiện trên cùng một người chỉ báo lại sau 30 giây (cấu hình được), chặn spam khi hành vi kéo dài (ví dụ người nằm sau té ngã).
6. **Tự dọn bộ nhớ** — lịch sử và bộ đếm của track vắng mặt > 60 frame bị xóa, hệ thống chạy dài ngày không rò rỉ bộ nhớ.

### 4.4. Kế thừa lịch sử track (chống bỏ sót)

Phát hiện quan trọng khi đánh giá trên dữ liệu thật (UR Fall Detection): detector thường **mất dấu người đúng lúc té ngã** (mờ chuyển động + tư thế lạ), người nằm xuất hiện lại với **ID track mới** không có quá khứ "đang đứng" — luật té ngã thành ra mù. Giải pháp: khi ID mới xuất hiện trong vòng 1,5 giây và cách vị trí một track vừa biến mất dưới 1,5 lần chiều cao bbox, analyzer **chuyển toàn bộ lịch sử của track cũ sang ID mới**. ID mới xuất hiện ở xa thì không kế thừa (tránh nhận nhầm người khác).

### 4.5. Quản lý cảnh báo

`AlertManager` nhận sự kiện thô từ analyzer và:

- Ghi mọi cảnh báo (đã qua cooldown) vào `data/outputs/alerts.csv` với timestamp, loại, mức độ, track ID
- Lưu ảnh chụp khung hình tại thời điểm cảnh báo (tên file có mili-giây, không đụng độ)
- Gửi email/SMS trong **thread riêng** — việc gửi mạng chậm (SMTP có thể mất vài giây) không làm khựng vòng lặp xử lý video
- Thiếu cấu hình SMTP/Twilio thì bỏ qua kênh đó kèm log, không làm hệ thống dừng

---

## 5. Giao diện Dashboard

### 5.1. Nguyên tắc thiết kế

- **Thuần chữ, không icon/emoji** — phong cách chuyên nghiệp, phù hợp môi trường vận hành
- **Song ngữ Việt/Anh** — chuyển đổi tức thì bằng selectbox. Toàn bộ chuỗi giao diện nằm trong từ điển `STRINGS`; sự kiện từ analyzer mang **dữ liệu có cấu trúc** (loại, ID, tốc độ, số người) thay vì chuỗi cứng, nên thông điệp cảnh báo được dịch tại tầng hiển thị — kể cả cảnh báo cũ cũng hiển thị lại theo ngôn ngữ mới
- **3 tùy chọn màu nền**: Đen (`#0d0d0f`), Trắng (`#ffffff`), Xanh navy (`#0b1f3a`) — áp qua CSS injection, mỗi theme định nghĩa đủ bộ màu nền/panel/chữ/viền đảm bảo tương phản

### 5.2. Bố cục

- **Header** có badge trạng thái dạng chữ (ĐANG GIÁM SÁT / CHỜ KHỞI ĐỘNG)
- **Sidebar** gom cấu hình theo 4 nhóm: Giao diện (ngôn ngữ, màu nền), Nguồn và mô hình, Luật phát hiện, Cảnh báo — mọi ngưỡng chỉnh được ngay khi chạy
- **Tab "Giám sát trực tiếp"**: 4 thẻ metric realtime (số người, FPS xử lý, số cảnh báo, thời gian chạy), khung video có chú thích, thanh tiến độ với video file, panel cảnh báo dạng thẻ có viền màu theo mức độ (đỏ = nghiêm trọng, cam = cao, vàng = trung bình) kèm nhãn chữ
- **Tab "Lịch sử cảnh báo"**: bảng toàn bộ cảnh báo có lọc theo loại, nút tải CSV, thư viện ảnh chụp khoảnh khắc, nút xóa lịch sử
- **Xem trước ROI**: khi chọn video file, khung hình đầu tiên hiển thị ngay với vùng cấm tô đỏ mờ — người dùng căn chỉnh tọa độ ROI *trước khi* chạy
- Frame hiển thị được thu về tối đa 960 px chiều rộng để giảm tải truyền qua websocket; menu mặc định của Streamlit bị ẩn
- Model YOLO được cache bằng `@st.cache_resource` — không nạp lại khi người dùng thao tác giao diện

---

## 6. Kiểm thử

### 6.1. Kiểm thử chức năng (`smoke_test.py` — 19/19 PASS)

| Nhóm | Test | Kết quả |
|------|------|---------|
| Detection + Tracking | Phát hiện ≥3 người trong ảnh thật (bus.jpg); mỗi track có ID; bbox đúng định dạng | 3/3 PASS |
| Xâm nhập | 3 frame liên tiếp trong ROI → báo; 1 frame → **không** báo; ra khỏi ROI → reset bộ đếm | 3/3 PASS |
| Té ngã | Đứng→nằm đột ngột 2 frame → báo; đứng yên 15 frame → **không** báo | 2/2 PASS |
| Chạy | 6 h/s → báo; đi bộ 0,6 h/s → **không** báo; teleport 800px (ID switch) → **không** báo | 3/3 PASS |
| Tụ tập | 5 người duy trì 10 frame → báo | 1/1 PASS |
| Kế thừa track | ID mới gần vị trí track vừa mất → vẫn bắt té ngã; ID mới ở xa → không kế thừa nhầm | 2/2 PASS |
| Hạ tầng | Sự kiện mang mức độ; dọn track hết hạn; cooldown chặn cảnh báo lặp; log CSV được tạo | 5/5 PASS |

Đáng chú ý: 7/19 test là test **âm tính** (kiểm tra hệ thống *không* báo nhầm) — phản ánh trọng tâm thiết kế chống false positive.

### 6.2. Hiệu năng

Đo trên video 90 frame (giả lập chuyển động bằng cách pan qua ảnh có người thật), CPU máy phổ thông, model yolov8n:

| Chỉ số | Kết quả |
|--------|---------|
| Tốc độ xử lý end-to-end (detect + track + analyze + alert) | **~31 FPS** |
| Cảnh báo giả trên video giả lập | 0 (phiên bản trước cơ chế xác nhận: 1) |
| Kích thước model | 6,2 MB |

31 FPS > 30 FPS của video chuẩn → hệ thống chạy **realtime trên CPU**, chưa cần GPU. Với camera độ phân giải cao hoặc nhiều camera, có thể dùng tùy chọn "xử lý 1/N frame" hoặc chuyển sang GPU/TensorRT.

### 6.3. Kiểm thử giao diện

Dashboard được kiểm tra bằng thao tác thật trên trình duyệt:

- Render đầy đủ 2 tab, 4 metric, nút điều khiển, panel cảnh báo; bảng lịch sử đọc đúng CSV; không phát sinh lỗi console
- Quét toàn bộ nút/tiêu đề/nhãn bằng regex Unicode xác nhận **không còn ký tự icon/emoji**
- Chuyển ngôn ngữ Việt → Anh: badge, tab, nút đổi đúng ("CHỜ KHỞI ĐỘNG" → "STANDBY", "Giám sát trực tiếp" → "Live monitoring")
- Cả 3 theme xác nhận qua computed style: nền đen `rgb(13,13,15)`, trắng `rgb(255,255,255)` (sidebar `rgb(243,244,247)`), navy `rgb(11,31,58)` với chữ sáng `rgb(232,237,245)`

---

## 7. Triển khai

### 7.1. Chạy trực tiếp

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/main.py        # mở http://localhost:8501
```

### 7.2. Docker

```bash
docker compose up -d      # khuyến nghị: kèm healthcheck + tự khởi động lại
# hoặc thủ công:
docker build -t camera-ai . && docker run -p 8501:8501 --env-file .env camera-ai
```

Image nền `python:3.11-slim` bổ sung `libgl1`, `libglib2.0-0` (bắt buộc cho OpenCV trên môi trường không GUI).

### 7.3. Khả năng chịu lỗi (failover)

- **Mất kết nối camera**: nguồn stream (webcam/RTSP) được tự động kết nối lại tối đa 5 lần, mỗi lần cách 2 giây, có thông báo trạng thái trên dashboard; quá 5 lần thì dừng kèm hướng dẫn. Video file thì hết frame nghĩa là hết video (không thử lại)
- **Tiến trình crash / máy reboot**: `docker-compose.yml` đặt `restart: unless-stopped`; Docker `HEALTHCHECK` gọi endpoint `/_stcore/health` của Streamlit mỗi 30 giây để orchestrator phát hiện treo
- **Kênh cảnh báo lỗi**: thiếu cấu hình SMTP/Twilio hoặc gửi thất bại chỉ ghi log và bỏ qua kênh đó — không làm dừng pipeline giám sát; log cảnh báo CSV và ảnh chụp được mount ra ngoài container nên không mất khi khởi động lại

### 7.3. Cấu hình bảo mật

Toàn bộ thông tin nhạy cảm (mật khẩu SMTP, token Twilio) đặt trong `.env` (có mẫu `.env.example`), không hard-code, không commit. Gmail yêu cầu App Password (bật 2FA).

---

## 8. Hạn chế và hướng phát triển

### 8.1. Hạn chế hiện tại

- **Rule-based có giới hạn bản chất**: té ngã dựa trên tỷ lệ bbox sẽ kém chính xác với camera gắn trần nhìn thẳng xuống (người đứng và nằm có aspect tương đương); hành vi phức tạp (ẩu đả, trộm cắp) không mô tả được bằng luật hình học
- Ngưỡng cần tinh chỉnh theo từng góc camera thực tế (đã hỗ trợ chỉnh realtime trên sidebar)
- ROI nhập bằng tọa độ số, chưa vẽ được bằng chuột
- Một phiên xử lý một nguồn video; chưa hỗ trợ đa camera đồng thời

### 8.2. Hướng phát triển

1. **YOLOv8-pose**: dùng keypoints (vai, hông, đầu gối) thay tỷ lệ bbox → phát hiện té ngã chính xác hơn nhiều, ít phụ thuộc góc camera
2. **CNN-LSTM / Spatial-Temporal Autoencoder** huấn luyện trên UCF-Crime: phân loại hành vi phức tạp từ chuỗi frame, thay thế dần các luật
3. **TensorRT/ONNX**: tăng tốc inference 2–4 lần, mở đường cho đa camera trên một máy
4. **Vẽ ROI bằng chuột** (streamlit-drawable-canvas) và lưu cấu hình ROI theo từng camera
5. **Kiến trúc đa camera**: tách worker xử lý (mỗi camera một process) khỏi dashboard, giao tiếp qua message queue

---

## Phụ lục A — Tham số cấu hình chính

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `CONF_THRES` | 0.5 | Ngưỡng confidence YOLO |
| `MIN_BBOX_HEIGHT` | 24 px | Bỏ qua detection nhỏ hơn |
| `RUN_SPEED_THRESH` | 1.8 h/s | Ngưỡng tốc độ chạy (chuẩn hóa) |
| `FALL_ASPECT_MAX` | 0.85 | h/w dưới ngưỡng → tư thế nằm rõ ràng |
| `FALL_DROP_RATIO` | 0.6 | Mức sụp so với đỉnh aspect gần đây |
| `CROWD_THRESH` | 5 người | Ngưỡng tụ tập |
| `CONFIRM_FRAMES` | 3/2/3/10 | Số frame xác nhận (xâm nhập/té ngã/chạy/tụ tập) |
| `ALERT_COOLDOWN` | 30 s | Khoảng lặng giữa 2 cảnh báo cùng loại/cùng người |
| `HISTORY_LEN` | 45 frame (~1,5s) | Độ dài lịch sử mỗi track |
| `REACQUIRE_FRAMES / DIST` | 45 frame / 1.5×h | Cửa sổ kế thừa lịch sử khi ID mới xuất hiện |
| `TRACK_EXPIRE_FRAMES` | 60 frame | Hạn dọn track biến mất |
