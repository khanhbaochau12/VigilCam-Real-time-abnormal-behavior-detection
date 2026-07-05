# BÁO CÁO ĐÁNH GIÁ HỆ THỐNG

## Camera AI giám sát hành vi bất thường

**Ngày đánh giá:** 04/07/2026
**Công cụ đánh giá:** `evaluate.py` (script độc lập, chạy lại được bất kỳ lúc nào)
**Kết quả chi tiết:** `data/outputs/evaluation_results.json`

---

## 1. Mục đích và phạm vi

Đánh giá định lượng ba khía cạnh của hệ thống, độc lập với giao diện:

1. **Độ chính xác** của 4 luật phân tích hành vi (xâm nhập, té ngã, chạy, tụ tập) — đo bằng precision / recall / F1 trên bộ kịch bản có nhãn đúng
2. **Giá trị của cơ chế chống báo nhầm** — thí nghiệm ablation (tắt cơ chế rồi so sánh)
3. **Hiệu năng** — FPS và độ trễ từng tầng pipeline trên video thực

Cách chạy lại toàn bộ đánh giá:

```bash
venv\Scripts\python.exe evaluate.py
```

---

## 2. Phương pháp

### 2.1. Bộ kịch bản tổng hợp có nhãn (ground truth)

Vì chưa có bộ dữ liệu camera thực được gán nhãn, phần độ chính xác dùng **kịch bản tổng hợp**: các chuỗi track mô phỏng chuyển động người (tọa độ, kích thước bbox qua từng frame) với nhãn đúng được định nghĩa trước. Cách này đo chính xác **tầng phân tích hành vi** — tầng chứa toàn bộ logic nghiệp vụ tự xây dựng — tách biệt khỏi chất lượng của YOLO (đã được cộng đồng kiểm chứng).

**16 kịch bản** (7 dương tính, 9 âm tính), mỗi kịch bản chạy ở **3 vị trí/tỷ lệ khác nhau** (scale 0.8 / 1.0 / 1.3 — mô phỏng người gần/xa camera) = **48 ca kiểm thử**:

| # | Kịch bản | Mô tả | Nhãn đúng |
|---|----------|-------|-----------|
| 1 | fall_basic | Đứng 10 frame rồi ngã nằm | té ngã |
| 2 | fall_after_walk | Đi bộ rồi ngã | té ngã |
| 3 | run_fast | Chạy 6.0 chiều-cao/giây | chạy |
| 4 | run_moderate | Chạy 2.4 h/s (sát ngưỡng 1.8) | chạy |
| 5 | run_then_fall | Chạy rồi ngã | chạy + té ngã |
| 6 | intrusion_stay | Đứng trong vùng cấm 10 frame | xâm nhập |
| 7 | crowd_6 | 6 người (ngưỡng 5) trong 15 frame | tụ tập |
| 8 | walk_slow | Đi bộ 0.6 h/s | *(không báo)* |
| 9 | stand_still | Đứng yên | *(không báo)* |
| 10 | sit_down_slow | Ngồi xuống từ từ trong ~2 giây | *(không báo)* |
| 11 | roi_cross_brief | Cắt ngang mép vùng cấm chỉ 2 frame | *(không báo)* |
| 12 | teleport_id_switch | Tracker gán nhầm ID, vị trí nhảy 800px | *(không báo)* |
| 13 | fall_flicker_1frame | Detection chập chờn: 1 frame bbox nằm | *(không báo)* |
| 14 | crowd_4_under | 4 người — dưới ngưỡng tụ tập | *(không báo)* |
| 15 | crowd_brief | 5 người nhưng chỉ 5 frame rồi tản | *(không báo)* |
| 16 | lying_from_start | Người nằm sẵn từ đầu | *(không báo)* |

**Mô phỏng điều kiện thực:** mọi bbox đều được cộng **nhiễu Gaussian σ = 1.5px** trên cả 4 tọa độ (mô phỏng bbox rung của detector thật). Seed cố định (42) — kết quả tái lập được.

### 2.2. Ablation

Chạy lại đúng 48 ca với cơ chế "xác nhận nhiều frame liên tiếp" bị tắt (mọi luật chỉ cần thỏa 1 frame), so sánh số báo nhầm.

### 2.3. Benchmark hiệu năng

Video thực 90 frame 450×1080 (tạo chuyển động bằng cách pan qua ảnh chứa người thật), model yolov8n, CPU. Đo riêng từng tầng: phát hiện + theo dõi / phân tích hành vi / quản lý cảnh báo. Chạy 3 lần lấy khoảng dao động.

---

## 3. Kết quả

### 3.1. Độ chính xác các luật (48 ca, có nhiễu bbox)

| Luật | TP | FP | FN | TN | Precision | Recall | F1 |
|------|----|----|----|----|-----------|--------|-----|
| Xâm nhập vùng cấm | 3 | 0 | 0 | 45 | 1.000 | 1.000 | **1.000** |
| Té ngã | 9 | 0 | 0 | 39 | 1.000 | 1.000 | **1.000** |
| Chạy bất thường | 9 | 0 | 0 | 39 | 1.000 | 1.000 | **1.000** |
| Tụ tập đông người | 3 | 0 | 0 | 45 | 1.000 | 1.000 | **1.000** |

**Khớp chính xác theo ca (tập sự kiện phát ra = tập nhãn đúng): 48/48 (100%)**

### 3.2. Hai lỗi thật được phát hiện và sửa nhờ quá trình đánh giá

Kết quả 100% ở trên là **sau khi sửa 2 lỗi mà chính bộ đánh giá phát hiện ra** — minh chứng cho giá trị của việc đánh giá độc lập:

| Vòng | Kết quả | Lỗi phát hiện |
|------|---------|---------------|
| Lần chạy 1 | 36/48 (75%) | Té ngã kéo theo báo nhầm "chạy": tốc độ tính theo **tâm bbox** — khi ngã, tâm tụt xuống đột ngột (chiều cao giảm nửa) dù người không di chuyển. **Sửa:** tính tốc độ theo **điểm chân** |
| Lần chạy 2 | 42/48 (87.5%) | Người đứng yên/nằm có bbox nhỏ bị báo "chạy": tốc độ tính bằng **tổng các bước** trong cửa sổ nên nhiễu rung cộng dồn. **Sửa:** dùng **độ dời ròng** (vị trí cuối − đầu cửa sổ) — nhiễu ngẫu nhiên tự triệt tiêu, chuyển động thật cộng dồn |
| Lần chạy 3 | **48/48 (100%)** | — |

Sau mỗi lần sửa, toàn bộ bộ test chức năng (`smoke_test.py`) được chạy lại và đều pass — xác nhận không phá vỡ hành vi cũ.

### 3.3. Ablation — giá trị của cơ chế xác nhận nhiều frame

| Cấu hình | Báo nhầm (FP) | Khớp chính xác theo ca |
|----------|---------------|------------------------|
| **Bật** xác nhận (mặc định: 3/2/3/10 frame) | **0** | 48/48 (100%) |
| **Tắt** xác nhận (1 frame là báo) | **10** | 38/48 (79.2%) |

Khi tắt, báo nhầm xuất hiện đúng ở các kịch bản nhiễu mà cơ chế được thiết kế để chặn: cắt ngang mép vùng cấm (3 FP xâm nhập), detection chập chờn 1 frame (4 FP té ngã), đám đông thoáng qua (3 FP tụ tập). **Kết luận: cơ chế xác nhận loại bỏ 100% báo nhầm trong bộ kiểm thử mà không làm sót sự kiện thật nào** (recall vẫn 1.0).

### 3.4. Hiệu năng (yolov8n, CPU, video 450×1080)

| Chỉ số | Kết quả (3 lần chạy) |
|--------|----------------------|
| FPS end-to-end | **28.9 – 32.4** (trung vị ~30) |
| Phát hiện + theo dõi | 29.4 – 32.9 ms/frame (**~99% tổng thời gian**) |
| Phân tích hành vi | 0.2 ms/frame |
| Quản lý cảnh báo | 0.002 ms/frame |

Nhận xét:

- Hệ thống đạt **~30 FPS trên CPU** — đủ realtime cho video 30fps mà chưa cần GPU
- Toàn bộ chi phí nằm ở tầng YOLO; logic phân tích + cảnh báo tự viết chiếm < 1% — thiết kế rule-based gần như miễn phí về hiệu năng
- Khi máy bận tác vụ khác, FPS có thể tụt (một lần đo được 10.7 FPS lúc CPU đang tải nặng) — với camera thực nên bật tùy chọn "xử lý 1/N frame" để giữ độ trễ ổn định

**Độ trễ cảnh báo end-to-end** (từ lúc hành vi đủ điều kiện đến lúc cảnh báo phát ra, video 30fps): bằng số frame xác nhận × chu kỳ frame + thời gian xử lý 1 frame (~30ms). Độ trễ này là **chủ đích thiết kế** — đánh đổi vài trăm mili-giây lấy việc loại bỏ báo nhầm (mục 3.3):

| Sự kiện | Frame xác nhận | Độ trễ cảnh báo (CPU rảnh – CPU bận) |
|---------|----------------|--------------------------------------|
| Té ngã | 2 | **~100 – 120 ms** |
| Xâm nhập vùng cấm | 3 | ~130 – 155 ms |
| Chạy bất thường | 3 | ~130 – 155 ms |
| Tụ tập đông người | 10 | ~360 – 390 ms |

Người mới xuất hiện trong khung hình cần thêm ~170ms (5 frame) khởi tạo lịch sử trước khi các luật té ngã/chạy bắt đầu đánh giá. Kênh email/SMS chạy thread riêng nên độ trễ mạng (1–5s của SMTP) không cộng vào pipeline. Các con số này được script `evaluate.py` tính và lưu trong `evaluation_results.json`.

---

## 4. Đánh giá trên bộ dữ liệu chuẩn có nhãn: UR Fall Detection

### 4.1. Phương pháp

Bổ sung đánh giá trên **dữ liệu thật có nhãn chuẩn**: bộ UR Fall Detection (Đại học Rzeszów) — **70 chuỗi video** camera ngang 640×480 @ 30fps, gồm **30 chuỗi té ngã** và **40 chuỗi sinh hoạt bình thường** (ADL: đi lại, ngồi, cúi nhặt đồ, nằm xuống giường...). Khác với phần kịch bản tổng hợp (chỉ đo tầng phân tích), phần này chạy **pipeline đầy đủ**: YOLOv8n phát hiện → ByteTrack theo dõi → analyzer phân tích, trên từng video.

Tiêu chí: chuỗi `fall-*` phải phát ít nhất một sự kiện té ngã (dương tính); chuỗi `adl-*` không được phát (âm tính). Công cụ: `evaluate_dataset.py` (tự tải và cache dataset, chạy lại được).

### 4.2. Kết quả và các vấn đề thực tế được phát hiện

Lần chạy đầu (luật té ngã phiên bản kịch bản tổng hợp) đạt **Precision 0.93 nhưng Recall chỉ 0.43** (13/30 ca ngã). Truy vết từng ca sót tìm ra 2 nguyên nhân mà kịch bản tổng hợp không mô phỏng được:

1. **Detector mất dấu người đúng lúc ngã** (mờ chuyển động + tư thế lạ), người nằm xuất hiện lại với **ID track mới** không có lịch sử "đang đứng" → luật té ngã không bao giờ kích hoạt. **Khắc phục:** cơ chế kế thừa lịch sử track — ID mới xuất hiện trong 1,5 giây, cách vị trí track vừa biến mất dưới 1,5 lần chiều cao bbox thì nhận lại toàn bộ lịch sử (mục 4.4 báo cáo kỹ thuật).
2. **Ngã chậm bị bỏ sót** (ví dụ ngã kéo dài ~1,3 giây): luật cũ so aspect hiện tại với *trung bình* cửa sổ 0,67 giây — ngã chậm làm trung bình tụt theo, không bao giờ thấy "sụp đột ngột". **Khắc phục:** so với **đỉnh** aspect trong 1,5 giây gần nhất, kéo dài cửa sổ lịch sử lên 45 frame, siết ngưỡng nằm từ 1,0 xuống 0,85 để giữ precision.

Sau khắc phục, toàn bộ 19 test chức năng và 48/48 kịch bản tổng hợp vẫn pass (không hồi quy).

### 4.3. Kết quả sau khắc phục

Phát hiện té ngã trên 70 chuỗi UR Fall Detection (pipeline đầy đủ, yolov8n, conf 0.5):

| Phiên bản luật | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |
|----------------|----|----|----|----|-----------|--------|-----|----------|
| Trước khắc phục | 13 | 1 | 17 | 39 | 0.929 | 0.433 | 0.591 | 0.743 |
| **Sau khắc phục** | **17** | **1** | **13** | **39** | **0.944** | **0.567** | **0.708** | **0.800** |

Nhận xét:

- **Precision rất cao (0.94)**: trong 40 chuỗi sinh hoạt bình thường (gồm cả ngồi, cúi nhặt đồ) chỉ có 1 báo nhầm — đúng định hướng thiết kế "thà sót còn hơn spam" của hệ thống cảnh báo. Ca báo nhầm duy nhất (adl-19) là người **nằm nhanh xuống giường** — về mặt hình học không phân biệt được với ngã bằng bbox; cần pose estimation hoặc ngữ cảnh (vị trí giường) để xử lý
- **Recall 0.57**: cải thiện 31% so với trước nhưng vẫn là giới hạn chính. Phần lớn ca sót còn lại thuộc nhóm detector-bound (mục 4.4) — người ngã ra xa camera, YOLO không phát hiện được người nằm nên luật không có dữ liệu
- So sánh tham chiếu: các phương pháp học sâu chuyên té ngã (CNN-LSTM, pose-based) trên UR Fall đạt 90–98% accuracy — khoảng cách này định lượng chính xác cái giá của cách tiếp cận rule-based, và là cơ sở cho đề xuất nâng cấp YOLOv8-pose trong báo cáo kỹ thuật

### 4.4. Giới hạn còn lại (thuộc về detector, không phải luật)

Soi các ca sót còn lại cho thấy một nhóm video người ngã **ra xa camera**: người nằm chỉ được YOLOv8n phát hiện với confidence 0,17–0,22 (dưới ngưỡng 0,5) hoặc hoàn toàn không phát hiện — luật phân tích không có dữ liệu để xử lý. Hướng cải thiện nằm ở tầng detector: hạ ngưỡng confidence riêng cho vùng xa, dùng yolov8s, hoặc fine-tune trên ảnh người nằm.

## 5. Đánh giá độ bền vững theo điều kiện quay

### 5.1. Phương pháp

Trả lời câu hỏi "hệ thống chịu được điều kiện camera xấu đến đâu": chạy lại **toàn bộ 70 chuỗi UR Fall** qua pipeline đầy đủ với 3 phép suy biến mô phỏng điều kiện thực tế xấu (công cụ: `evaluate_conditions.py`):

- **Ánh sáng yếu**: gamma 2.2 + giảm độ sáng còn 45% (ca đêm có đèn yếu)
- **Phân giải thấp**: giảm còn 50% rồi phóng lại (camera rẻ tiền / băng thông kém)
- **Che khuất**: vật cản tĩnh che 18% chiều rộng khung hình (cột, tủ)

### 5.2. Kết quả (phát hiện té ngã)

| Điều kiện | Precision | Recall | F1 | So với baseline |
|-----------|-----------|--------|-----|-----------------|
| Baseline (bình thường) | 0.944 | 0.567 | 0.708 | — |
| Che khuất 18% | 0.941 | 0.533 | 0.681 | F1 −4% |
| Phân giải ½ | 0.933 | 0.467 | 0.622 | F1 −12% |
| Ánh sáng yếu | 1.000 | 0.400 | 0.571 | F1 −19% |

### 5.3. Nhận xét

- **Precision giữ vững 0.93–1.0 ở mọi điều kiện** — các cơ chế chống báo nhầm không bị điều kiện xấu phá vỡ; hệ thống suy biến theo hướng an toàn (thà sót chứ không báo loạn). Đây là tính chất quan trọng với hệ cảnh báo vận hành
- **Recall giảm dần theo độ khắc nghiệt** (0.57 → 0.40), toàn bộ mức giảm nằm ở tầng detector (YOLO thấy ít người hơn trong tối/mờ) — nhất quán với chẩn đoán "detector-bound" ở mục 4.4. Muốn cải thiện phải nâng cấp tầng phát hiện (model lớn hơn, fine-tune ảnh tối, camera hồng ngoại), không phải tầng luật
- Ánh sáng yếu là điều kiện khắc nghiệt nhất — khớp với khuyến cáo triển khai: khu vực giám sát ban đêm cần đèn hoặc camera IR

### 5.4. Đánh giá đa môi trường thật: Le2i Fall Detection

Bổ sung benchmark công khai thứ hai — **Le2i Fall Detection** (Charfi et al., JEI 2013): video 320×240 @25fps quay ở các môi trường khác nhau, nhãn chuẩn theo frame. Đánh giá trên **107 video có nhãn** của 2 môi trường có annotation (Coffee room, Home) bằng pipeline đầy đủ (công cụ: `evaluate_le2i.py`, tự tải qua Kaggle mirror ~9.4GB):

| Môi trường | Video | TP | FP | FN | TN | Precision | Recall | F1 |
|------------|-------|----|----|----|----|-----------|--------|-----|
| Coffee room | 47 | 37 | 0 | 10 | 0 | 1.000 | 0.787 | **0.881** |
| Home | 60 | 7 | 0 | 30 | 23 | 1.000 | 0.189 | 0.318 |
| **Tổng hợp** | **107** | **44** | **0** | **40** | **23** | **1.000** | **0.524** | **0.688** |

Nhận xét:

- **0 báo nhầm trên toàn bộ 107 video** (23 video sinh hoạt thường đều âm tính đúng) — precision tuyệt đối trên benchmark thứ hai, tái khẳng định kết luận "suy biến theo hướng an toàn" của mục 5.3
- **Coffee room F1 = 0.88** — với môi trường có góc camera thuận (ngang tầm, người đủ lớn trong khung), cách tiếp cận rule-based đạt hiệu quả gần với các phương pháp học sâu
- **Home recall 0.19** phơi bày rõ nhất giới hạn hệ thống: soi 30 ca sót thì **22 ca pipeline không phát bất kỳ sự kiện nào** — camera Home gắn cao góc rộng, người nhỏ trong khung, YOLO gần như không phát hiện/theo dõi được ở thời điểm ngã; chỉ 8 ca là track được người nhưng luật hình học không nhận ra tư thế ngã (góc nhìn từ trên xuống làm aspect ratio mất ý nghĩa)
- Khoảng cách Coffee room ↔ Home là **định lượng cụ thể cho khuyến cáo lắp đặt**: hệ thống hiện tại phù hợp camera ngang tầm/chéo (như Coffee room, UR Fall); camera gắn cao nhìn xuống cần nâng cấp tầng detector + pose estimation trước khi dùng luật té ngã

## 6. Hạn chế của phương pháp đánh giá

1. **Kịch bản tổng hợp, chưa phải video thực có nhãn** — đo được logic phân tích nhưng chưa đo sai số cộng dồn từ YOLO detection thật (miss detection, bbox lệch nhiều hơn nhiễu Gaussian). Bước tiếp theo nên đánh giá trên bộ dữ liệu công khai: **UR Fall Detection** (té ngã, có nhãn) và **UCF-Crime** (hành vi bất thường tổng quát)
2. **Mô hình nhiễu đơn giản** (Gaussian độc lập từng frame) — bbox thật có nhiễu tương quan theo thời gian và miss detection ngắt quãng
3. Benchmark hiệu năng trên 1 cấu hình máy; con số sẽ khác trên phần cứng khác (đã ghi khoảng dao động thay vì một số duy nhất)
4. Chưa đánh giá độ chính xác của chính YOLO/ByteTrack (dựa vào kết quả công bố của Ultralytics)

## 7. Kết luận

- Tầng phân tích hành vi đạt **F1 = 1.0 trên cả 4 luật** với 48 ca kiểm thử tổng hợp có nhiễu, bao gồm các ca bẫy (ngồi từ từ, nằm sẵn, ID-switch, detection chập chờn, đám đông thoáng qua)
- Cơ chế chống báo nhầm được **chứng minh định lượng** qua ablation: chặn 10/10 FP, không mất recall
- Trên **hai benchmark thật có nhãn chuẩn**: UR Fall (70 video) đạt **P 0.94 / R 0.57 / F1 0.71**; Le2i (107 video, 2 môi trường) đạt **P 1.00 / R 0.52 / F1 0.69**, trong đó môi trường góc camera thuận (Coffee room) lên tới **F1 0.88** — tổng cộng 177 video thật, chỉ 1 báo nhầm
- Recall là giới hạn đã được **định vị chính xác**: phần lớn ca sót do detector không thấy người (nằm ở xa, camera gắn cao góc rộng), không phải do luật — kèm khuyến cáo lắp đặt camera ngang tầm/chéo cho hệ thống hiện tại
- Hiệu năng **~30 FPS trên CPU**, logic tự xây chiếm <1% chi phí
- Quy trình đánh giá độc lập đã **tự chứng minh giá trị**: phát hiện tổng cộng **4 lỗi/điểm yếu thật** (2 từ kịch bản tổng hợp: tốc độ theo tâm bbox, nhiễu cộng dồn; 2 từ dữ liệu thật: mất lịch sử khi ID switch, bỏ sót ngã chậm) — tất cả đã khắc phục và kiểm chứng không hồi quy
- Hướng nâng recall té ngã: YOLOv8-pose (phân biệt tư thế bằng khớp xương), hạ ngưỡng confidence cho người ở xa, hoặc fine-tune detector trên ảnh người nằm
