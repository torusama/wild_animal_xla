# WildTrack Vision · Analytics Studio

Ứng dụng chỉ phục vụ một model: **WildTrack Vision** (`wildtrack`). Classifier hiện tại nằm tại `models/wildtrack-vision.pt`, kết hợp detector `models/detection/MDV6-yolov10-e-1280.pt`. Theo yêu cầu dọn phiên bản, 17 checkpoint cũ hoặc bản sao được xóa, giải phóng 1.124.897.351 byte, khoảng 1,05 GiB. Danh sách cụ thể: `results/model_cleanup_20261126/completed.json`. Các dataset, gói đầu vào huấn luyện, lịch sử và số liệu đánh giá không bị xóa. Không còn checkpoint baseline để chạy lại các script so sánh cũ; các kết quả đã đo vẫn được giữ để trích dẫn.

## Lưu lịch sử

SQLite: `data/analytics/wildtrack.sqlite3`. Mỗi lần phân tích có ID, chức năng, tên nguồn, version model, thời gian, trạng thái, cấu hình filter và metadata. Mỗi dự đoán lưu vị trí frame, nhánh gốc/sau xử lý, nhãn chính, trạng thái, confidence, độ trễ, các xác suất, tên lớp và bounding boxes. Khóa `(run_id, sample_key, branch)` ngăn ghi trùng khi frontend hỏi trạng thái nhiều lần. Luồng live ghi dữ liệu trong worker, không phụ thuộc việc mở tab Analytics.

Ảnh/frame chỉnh riêng có `context` để thống kê đúng tab. Video lưu từng mẫu suy luận, không chỉ nhãn tổng hợp theo cửa sổ. Phân loại hai nhánh được đếm riêng; mặc định dashboard chỉ đếm nhánh gốc để tránh nhân đôi. Chế độ chỉ xử lý cũng có lịch sử, nhưng không tạo mẫu dự đoán. Các phiên đang chạy khi server khởi động lại được đánh dấu gián đoạn; dữ liệu đã ghi vẫn còn. Video đầu vào tạm được xóa sau xử lý như trước; cơ sở dữ liệu lưu thông tin phân tích, không lưu toàn bộ ảnh/video nguồn.

## Biểu đồ từng chức năng

Image Lab, Video Lab và Live Stream đều có bảng phân tích bên dưới workspace: xác suất mẫu gần nhất, phân bố loài dự đoán, histogram confidence, dòng thời gian, độ trễ, trạng thái nhận diện và so sánh trước/sau filter. Có lọc theo thời gian, nhánh và lần chạy. Với một video đã chọn, trục thời gian dùng giây trong video; với lịch sử nhiều lần chạy/live dùng thời gian địa phương của trình duyệt. Biểu đồ dài được lấy tối đa khoảng 400 điểm, kèm thông báo bước lấy mẫu; CSV và JSON xuất đủ dữ liệu phù hợp bộ lọc.

Bấm cột loài để lọc biểu đồ thời gian, kéo chọn vùng để zoom, bấm đúp để reset trục, bấm legend để ẩn/hiện series. Nút PNG tải hình raster 3200 × 2000; SVG phục vụ report vector. CSV xuất bảng từng dự đoán; JSON có đầy đủ xác suất, box, cấu hình và thông tin lần chạy. Các chuỗi đầu vào có thể bị spreadsheet hiểu như công thức được xuất dưới dạng văn bản.

## Chỉ số model

Tab Analytics Studio dùng `models/model_report.json`, được đóng băng từ số liệu thực đã lưu của ứng viên được chọn. Bao gồm accuracy và macro-F1 validation, precision/recall/F1 từng lớp, confusion matrix 19 × 19 (18 lớp thật và cột Unknown), calibration/reliability và ECE, tỷ lệ từ chối Unknown, phân bố dữ liệu nguồn train/validation và lịch sử bước tối ưu đầu phân lớp theo seed.

Confusion matrix và ECE được tính lại từ logits validation đã lưu, áp dụng đúng độ dịch logit Unknown của checkpoint hiện tại. Tổng confusion matrix là 329 crop, accuracy khớp 318/329 và macro-F1 khớp báo cáo đã chấp nhận. So sánh định vị toàn cảnh là kết quả đã đo trên 72 ảnh, không cần giữ file model cũ. Lịch sử linear-head training không được ghi nhãn là loss hoặc epoch fine-tune backbone khi dữ liệu đó không tồn tại.

Các chỉ số này thuộc validation đã dùng chọn/hiệu chỉnh model, chưa phải test độc lập. Bộ bổ sung 51 ảnh đã review AI và có sửa nhãn sau dự đoán; không coi là kiểm tra mù. Confidence và số lần xuất hiện nhãn trong lịch sử sử dụng không được gọi là accuracy vì chưa có nhãn thật cho mỗi ảnh/video mới. Các giới hạn được hiển thị trong dashboard và đi kèm file báo cáo tải về.

## API

- `GET /api/analytics?kind=image|video|live|all&branch=original|processed|all&days=0&run_id=...`: tổng hợp theo bộ lọc; `days=0` là toàn lịch sử.
- `GET /api/analytics/export?...&format=csv|json`: tải toàn bộ quan sát theo bộ lọc.
- `GET /api/analytics/model`: báo cáo model hiện tại.
- `GET /api/analytics/model/export`: tải báo cáo model JSON.
- `/api/image`, `/api/video`, `/api/live` trả thêm `analysis_run_id` để mở đúng thống kê lần chạy.

Biểu đồ dùng bản Plotly.js 4.1.1 lưu tại `web/vendor`, không cần CDN khi chạy ứng dụng. License được lưu cùng file. Cách tương tác và xuất ảnh dựa trên [tài liệu Plotly](https://plotly.com/javascript/plotlyjs-function-reference/) và [tài liệu xuất hình](https://plotly.com/javascript/static-image-export/).

## Kiểm tra

`python -m unittest discover -s tests` kiểm tra API, SQLite, tách nhánh, không ghi trùng, ghi đồng thời, xuất dữ liệu và các luồng xử lý hiện có. `tests/browser_dashboard_smoke.py` dùng Playwright + Chrome để chạy model thật, mở dashboard, chuẩn hóa ma trận, tải PNG/SVG/CSV, tải lại trang và kiểm tra mobile không tràn ngang. Playwright chỉ phục vụ kiểm tra, không là dependency chạy ứng dụng. Kết quả browser và screenshot: `results/dashboard_browser_20261126`.
