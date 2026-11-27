# WildTrack Web — Mô tả và kiến trúc

## Web đang chạy

WildTrack có **một web chính**. `run.ps1 app` khởi chạy Uvicorn với FastAPI; FastAPI vừa cung cấp API vừa phục vụ giao diện tĩnh trong `web/`. Trình duyệt và API dùng cùng địa chỉ `http://127.0.0.1:8502`, không có frontend server riêng.

Web chính có bốn khu vực:

- **Image Lab** — tải ảnh, chỉnh filter, xem ảnh trước/sau và yêu cầu phân loại.
- **Video Lab** — xử lý MP4, xem tiến trình và tải video kết quả.
- **Live Stream** — kết nối nguồn công khai, xem frame và kết quả phân loại được lấy mẫu.
- **Analytics** — xem lịch sử hoạt động và báo cáo model.

`app/main.py` là mã Streamlit thử nghiệm còn sót lại. `run.ps1 app` không chạy file này; nó không phải web thứ hai của sản phẩm.

## Sơ đồ kiến trúc

```text
Trình duyệt
  ├── web/index.html, CSS, JavaScript
  │     ├── app.js          điều hướng và Image Lab
  │     ├── video.js        Video Lab
  │     ├── live.js         Live Stream
  │     └── analytics.js    Analytics
  │
  └── HTTP / fetch tới cùng origin
           │
           ▼
FastAPI + Uvicorn  (src/wildtrack/api.py)
  ├── /api/image
  ├── /api/video và /api/video-session
  ├── /api/live
  ├── /api/analytics
  └── phục vụ web/ tại đường dẫn /
           │
           ├── processing/filters.py
           ├── processing/video.py
           ├── processing/live.py
           ├── classification/model.py
           ├── classification/detection.py
           └── analytics.py ── SQLite cục bộ
```

## Các phần chính

| Thành phần | Trách nhiệm |
| --- | --- |
| `run.ps1` | Thiết lập `PYTHONPATH`, chạy Uvicorn và bật reload khi phát triển. |
| `src/wildtrack/api.py` | Khởi tạo FastAPI, phục vụ file web, kiểm tra request và điều phối xử lý ảnh, video, live, analytics. |
| `web/index.html` | Khung giao diện và các trang Image, Video, Live, Analytics. |
| `web/app.js` | Điều hướng, điều khiển Image Lab, gửi ảnh và filter tới API. |
| `web/video.js` | Tạo phiên xem video, gửi frame cần phân tích, theo dõi job và tải kết quả. |
| `web/live.js` | Bắt đầu/dừng live session, nhận preview và cập nhật các frame đã phân tích. |
| `web/analytics.js`, `web/charts.js` | Lấy dữ liệu Analytics và vẽ biểu đồ bằng ECharts. |
| `src/wildtrack/processing/filters.py` | Áp dụng filter lên ảnh/frame. |
| `src/wildtrack/processing/video.py` | Đọc video, xử lý từng frame, ghép nhánh gốc/đã xử lý và tổng hợp timeline. |
| `src/wildtrack/processing/live.py` | Đọc nguồn live, lấy frame, phân loại và tạo luồng preview. |
| `src/wildtrack/classification/model.py` | Nạp checkpoint PyTorch và dự đoán nhãn/xác suất. |
| `src/wildtrack/classification/detection.py` | Tìm vùng động vật bằng detector, phân loại từng crop và tạo kết quả tổng hợp. |
| `src/wildtrack/analytics.py` | Ghi lần chạy và các dự đoán vào SQLite, tạo thống kê và dữ liệu xuất. |

## Luồng xử lý

### Ảnh

1. Trình duyệt gửi ảnh, filter và chế độ xử lý đến `POST /api/image`.
2. API kiểm tra file, chuyển ảnh sang RGB và áp dụng filter.
3. Nếu yêu cầu phân loại, model tạo dự đoán; detector có thể tìm các vùng động vật trước khi phân loại crop.
4. API trả ảnh gốc/đã xử lý, box, dự đoán và thời gian xử lý. Nếu có dự đoán, lần chạy được ghi vào Analytics.

### Video

Video Lab có hai luồng:

- Khi xem video, trình duyệt gửi các frame cần phân tích qua `/api/video-session`; có thể phân loại lại frame sau khi chỉnh filter.
- Khi xuất video, `POST /api/video` tạo job nền. Backend đọc video, xử lý frame, cập nhật tiến trình để trình duyệt truy vấn, rồi cung cấp file MP4 để tải. Âm thanh không được đưa vào file xuất.

File đầu vào và đầu ra tạm nằm trong `data/video_jobs/`; file đầu vào được xóa sau khi job kết thúc.

### Live Stream

1. Trình duyệt gửi URL đến `POST /api/live`.
2. Backend tạo một `LiveSession` để đọc nguồn và xử lý frame; trạng thái được lấy qua `/api/live/{id}`.
3. Preview được truyền qua `/api/live/{id}/preview`; trình duyệt hiển thị các frame có kết quả phân loại và cho phép dừng session.

Live Stream lấy mẫu theo khả năng xử lý. Preview có thể chạy nhanh hơn inference; box hiển thị không đồng nghĩa với theo dõi hoặc nhận diện đầy đủ mọi con vật.

### Analytics

Sau các lần phân loại, API ghi metadata phiên và quan sát vào `data/analytics/wildtrack.sqlite3`. Giao diện đọc dữ liệu qua `/api/analytics` và các endpoint export. Lịch sử dự đoán không có nhãn chuẩn mặc định nên số lần xuất hiện và confidence không phải độ chính xác.

## Dữ liệu chạy và model

- Checkpoint classifier và MegaDetector được nạp từ `models/`; thiếu weights thì web vẫn có thể mở nhưng không chạy inference.
- SQLite và file tạm được lưu cục bộ trong `data/`.
- Model chính và detector được lưu bằng Git LFS; chạy `git lfs pull` sau khi clone. Dữ liệu đầu vào và kết quả sinh ra được giữ cục bộ, không đưa lên Git.

## Chạy web

Tại thư mục gốc, tạo môi trường và cài dependencies theo [README chính](../README.md), sau đó chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 app
```

Mở `http://127.0.0.1:8502`. Trong chế độ phát triển, thay đổi Python trong `src/` làm Uvicorn reload; thay đổi giao diện trong `web/` được trình duyệt tải lại. Reload sẽ kết thúc session live/video đang chạy.
