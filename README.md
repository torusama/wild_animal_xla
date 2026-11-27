# WildTrack AI

### Khám phá động vật hoang dã qua ảnh, video và livestream

WildTrack AI kết hợp xử lý ảnh, nhận diện vùng động vật và phân loại loài trong một không gian làm việc trực quan. Ứng dụng được thực hiện cho Lab 03 môn Xử lý ảnh và video số tại HCMUS.

**Image Lab** · **Video Lab** · **Live Stream** · **Analytics**

Python · FastAPI · OpenCV · PyTorch · ConvNeXt Tiny · MegaDetector · ECharts

[Khám phá giao diện](#giao-diện-ứng-dụng) · [Cài đặt](#cài-đặt) · [Chạy ứng dụng](#chạy-ứng-dụng) · [Model](#model-và-phương-pháp) · [Kiểm thử](#kiểm-thử)

![Tổng quan Analytics Studio với biểu đồ chất lượng model của WildTrack](docs/images/analytics.png)

## Tổng quan

Từ một bức ảnh đến một video hay camera trực tiếp, WildTrack tạo dự đoán cho từng mẫu và lưu kết quả vào backend. Người dùng có thể điều chỉnh filter, xem frame, đối chiếu nhãn và xuất dữ liệu để làm báo cáo.

| Không gian | Công việc chính |
| --- | --- |
| **Image Lab** | Xử lý ảnh, phân loại và so sánh trước và sau filter |
| **Video Lab** | Phát video, lấy frame mỗi giây và theo dõi dự đoán |
| **Live Stream** | Kết nối camera động vật và xem các frame đã phân loại |
| **Analytics** | Khám phá dữ liệu sử dụng và kết quả đánh giá model |

## Giao diện ứng dụng

Các hình dưới đây được chụp trực tiếp từ ứng dụng. Kết quả hiển thị phụ thuộc ảnh đầu vào, model và thời điểm chụp livestream.

### Phân loại ảnh

Kết quả dự đoán và bounding box trên ảnh gốc cùng ảnh sau xử lý.

![Image Lab với ảnh báo săn, nhãn dự đoán và bounding box](docs/images/image-lab.png)

### Phân tích video

Video mẫu được phát trong trình duyệt. Mỗi mốc giây đã phát được đưa vào hàng chờ phân loại.

![Video Lab đang phát video sư tử với nhãn của frame](docs/images/video-lab.png)

Danh sách frame cho thấy cả những frame đã nhận nhãn và những frame đang chờ model xử lý.

![Các frame sư tử được lấy mỗi giây trong Video Lab](docs/images/video-frames.png)

### Theo dõi livestream

Chọn camera gợi ý hoặc nhập đường dẫn luồng để xem video và các frame phân tích. Hình chụp dưới đây là một thời điểm từ camera hươu cao cổ của Zoos Victoria, khi khu vực chưa có động vật xuất hiện.

![Live Stream với camera hươu cao cổ của Zoos Victoria](docs/images/live-stream.png)

### Biểu đồ và báo cáo

Analytics Studio hiển thị số liệu model, biểu đồ theo lớp và ma trận nhầm lẫn. Biểu đồ có thể tương tác và tải về để đưa vào báo cáo.

![Ma trận nhầm lẫn của model trong Analytics Studio](docs/images/confusion-matrix.png)

## Chức năng

### Image Lab

- Tải ảnh JPG hoặc PNG và chọn ảnh mẫu có sẵn.
- Điều chỉnh độ sáng, độ tương phản, độ bão hòa, phép biến đổi hình học và bộ lọc làm mịn.
- Chọn chỉ xử lý ảnh, phân loại ảnh gốc hoặc phân loại ảnh gốc cùng ảnh sau xử lý.
- Xem nhãn, độ tin cậy, xác suất các lớp và bounding box của vùng động vật.
- Tải ảnh và kết quả phân loại.

### Video Lab

- Tải video MP4 hoặc chọn video mẫu. Video phát liên tục trong trình duyệt.
- Lấy một frame tại mỗi mốc giây đã phát và đưa vào hàng chờ phân loại. Frame mới xuất hiện trước khi model xử lý xong.
- Xem tối đa 12 frame gần nhất, chọn frame để xem chi tiết và tải ảnh.
- Xem trước filter và bấm **Phân loại frame đã chỉnh** khi muốn phân loại lại ảnh sau filter.
- Quá trình phân loại có thể tiếp tục sau khi video phát xong. Nếu model xử lý chậm, nhãn và video có độ trễ khác nhau. Bounding box trên video chỉ hiện khi kết quả còn gần thời điểm phát.

### Live Stream

- Nhập URL YouTube công khai, HTTP, HTTPS hoặc RTSP, hoặc chọn một livestream gợi ý.
- Xem luồng nguồn và các frame được phân loại theo khả năng xử lý của máy.
- Chọn frame để xem, chỉnh filter, phân loại lại và tải snapshot.
- Trạng thái phát, quyền nhúng, codec và khả năng truy cập phụ thuộc vào nguồn livestream và mạng.

### Analytics

- Xem biểu đồ và bảng dữ liệu thực được backend ghi từ các lần phân loại ảnh, video và livestream.
- Lọc theo chức năng, thời gian, nhánh xử lý và lần chạy.
- Tải biểu đồ PNG hoặc SVG và xuất dữ liệu CSV hoặc JSON.
- Xem báo cáo đánh giá của model hiện tại từ `models/model_report.json`.

Confidence là độ tin cậy dự đoán của model, không phải accuracy. Lịch sử sử dụng không có nhãn thật mặc định nên không thể dùng trực tiếp để tính độ chính xác.

## Model và phương pháp

Ứng dụng dùng **WildTrack Vision**, kết hợp hai thành phần.

1. **MegaDetector v6 YOLOv10 Extra** tìm các vùng có khả năng chứa động vật.
2. **ConvNeXt Tiny** phân loại từng vùng được tìm thấy. Model có 18 lớp động vật và nhãn từ chối `Unknown`.

```mermaid
flowchart LR
    A[Ảnh hoặc frame] --> B[Tiền xử lý và filter]
    B --> C[MegaDetector]
    C --> D[Crop vùng động vật]
    C --> I[Không phát hiện]
    D --> E[ConvNeXt Tiny]
    E --> F[Nhãn có độ tin cậy cao nhất]
    E --> G[Unknown]
    F --> H[Hiển thị và lưu kết quả]
    G --> H
    I --> H
```

Với ảnh có nhiều động vật, app chọn vùng đã được phân loại có độ tin cậy cao nhất làm nhãn chính của ảnh. Nếu detector không tìm thấy vùng phù hợp hoặc model không đủ tự tin, kết quả có thể là không phát hiện hoặc `Unknown`.

Các lớp mục tiêu gồm `antelope`, `camel`, `cheetah`, `crocodile`, `deer`, `dolphin`, `elephant`, `giraffe`, `leopard`, `lion`, `lizard`, `monkey`, `penguin`, `rabbit`, `snake`, `squirrel`, `tiger` và `whale`.

Classifier hiện tại sử dụng backbone ConvNeXt Tiny khởi tạo từ ImageNet và giữ cố định khi học đầu phân lớp 19 đầu ra. Logit `Unknown` được hiệu chỉnh trên validation. Ảnh crop được đưa về kích thước 224 × 224 bằng letterbox và chuẩn hóa theo ImageNet.

| Chỉ số | Kết quả | Phạm vi đánh giá |
| --- | --- | --- |
| Accuracy | 96,7% | 329 crop validation |
| Macro F1 | 0,968 | 18 lớp trên tập validation |
| Định vị và phân loại đúng | 54 trên 72 ảnh | Ảnh toàn cảnh validation |

Các tập validation đã được dùng để lựa chọn và hiệu chỉnh model nên không phải bộ test độc lập. Kết quả trên livestream, động vật ở xa, loài ngoài tập lớp hoặc cảnh phức tạp có thể khác đáng kể. Số liệu và thông tin đánh giá được lưu trong `models/model_report.json`.

## Cài đặt

Hướng dẫn dưới đây dành cho Windows và PowerShell. Cần Python, kết nối mạng để cài thư viện và Node.js khi một số nguồn YouTube yêu cầu `yt-dlp` xử lý JavaScript.

Tại thư mục gốc của dự án, tạo môi trường và cài thư viện.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\run.ps1 setup
```

`requirements-app.txt` bao gồm FastAPI, Uvicorn, OpenCV, PyTorch, torchvision, Ultralytics và các thư viện dữ liệu. Nếu dùng GPU, cài phiên bản PyTorch phù hợp với môi trường CUDA của máy.

## Chuẩn bị model

Các file weights không được đưa vào phiên bản repo hiện tại. Để chạy phân loại trên một máy mới, đặt đúng hai file sau vào thư mục dự án.

```text
models/
├── wildtrack-vision.pt
└── detection/
    └── MDV6-yolov10-e-1280.pt
```

`wildtrack-vision.pt` là checkpoint WildTrack Vision đã huấn luyện của dự án. Lấy file này từ bản lưu riêng của nhóm. File detector là MegaDetector v6 và thông tin nguồn nằm trong `models/detection/MDV6-yolov10-e-1280.json`.

`models/scene_selection.json` chứa đường dẫn và SHA256 của hai weights được chấp nhận. `models/acceptance.json` chứa kết quả kiểm tra lựa chọn model. App kiểm tra tính toàn vẹn khi nạp model. Thiếu weights thì web vẫn có thể mở và xử lý filter nhưng không thể phân loại.

## Chạy ứng dụng

Trong PowerShell tại thư mục dự án, chạy.

```powershell
.\run.ps1
```

Mở `http://127.0.0.1:8502`. Bấm `Ctrl + C` trong cửa sổ server để dừng.

Nếu cổng 8502 đang được ứng dụng khác sử dụng, có thể chạy trên cổng khác.

```powershell
.\run.ps1 app --port 8503
```

Khi đó mở `http://127.0.0.1:8503`. Ở chế độ phát triển, server tự tải lại khi mã Python thay đổi và trình duyệt tải lại khi các file giao diện được cập nhật. Phiên video hoặc livestream đang chạy có thể bị dừng khi reload.

## Dữ liệu và file mẫu

- `web/samples/` chứa ảnh, video mẫu và manifest ghi nguồn, tác giả cùng giấy phép. Các mẫu này được dùng trực tiếp trong giao diện.
- `data/analytics/wildtrack.sqlite3` lưu lịch sử phân tích trên máy.
- `data/` và `results/` được Git bỏ qua. Chúng có thể chứa dữ liệu huấn luyện, file tạm và kết quả thử nghiệm cục bộ.
- Model weights được giữ trên máy và không nằm trong phiên bản repo hiện tại.

## Cấu trúc dự án

```text
wild_animal_xla/
├── src/wildtrack/
│   ├── api.py                 API và phục vụ giao diện
│   ├── analytics.py           Lưu và tổng hợp kết quả
│   ├── classification/        Model, detector và lựa chọn checkpoint
│   ├── processing/            Filter, video và livestream
│   └── dataset.py             Công cụ chuẩn bị dữ liệu
├── web/                       Giao diện, biểu đồ và file mẫu
├── models/                    Cấu hình model, báo cáo và weights cục bộ
├── configs/                   Cấu hình dữ liệu
├── kaggle_job/                Các script thử nghiệm và huấn luyện Kaggle
├── notebooks/                 Notebook chuẩn bị dữ liệu
├── tests/                     Kiểm thử
├── tools/                     Công cụ chuẩn bị ảnh và video mẫu
├── run.ps1                    Lệnh cài đặt, chạy và kiểm thử
└── requirements-app.txt       Thư viện chạy ứng dụng
```

Thư mục `app/` chứa giao diện Streamlit thử nghiệm cũ. Giao diện chính hiện tại được phục vụ từ `web/` qua FastAPI.

## Kiểm thử

Chạy bộ kiểm thử Python.

```powershell
.\run.ps1 test
```

Bài kiểm tra trình duyệt `tests/browser_video_sampling.py` cần Playwright, Chrome và server đang chạy tại cổng 8502. Bài này kiểm tra lấy frame mỗi giây khi giả lập model xử lý chậm.

```powershell
.\.venv\Scripts\python.exe tests/browser_video_sampling.py
```

## Chuẩn bị dữ liệu và huấn luyện

`run.ps1` còn hỗ trợ các tác vụ `plan`, `download`, `review`, `finalize`, `train` và `evaluate` cho pipeline dữ liệu. Các tác vụ này cần metadata và dữ liệu cục bộ tương ứng, không được cung cấp sẵn trong Git. Các script trong `kaggle_job/` bao gồm nhiều thử nghiệm khác nhau và không tự thay thế model hiện tại của ứng dụng.
