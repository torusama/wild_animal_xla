<div align="center">

# WildTrack AI

### Không gian phân loại động vật và xử lý ảnh

Ứng dụng web khám phá nhận diện động vật trên ảnh, video và livestream, kết hợp điều chỉnh filter và phân tích dữ liệu trực quan.

[![English](https://img.shields.io/badge/Language-English-2563eb?style=for-the-badge)](README.md)
[![Vietnamese](https://img.shields.io/badge/Ngôn_ngữ-Tiếng_Việt-245c48?style=for-the-badge)](README.vi.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![ECharts](https://img.shields.io/badge/ECharts-AA344D?logo=apacheecharts&logoColor=white)

**Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM · Xử lý ảnh và video số · Lab 03**

[Tổng quan](#tổng-quan) · [Chức năng](#chức-năng) · [Minh họa](#minh-họa) · [Kiến trúc](#kiến-trúc) · [Chạy ứng dụng](#chạy-ứng-dụng) · [Đánh giá](#đánh-giá) · [Tài liệu](#tài-liệu)

</div>

---

## Tổng quan

WildTrack kết hợp xử lý ảnh, phát hiện vùng động vật và phân loại loài trong cùng một không gian làm việc. Người dùng có thể so sánh ảnh trước và sau filter, xem frame video, kết nối camera động vật và xuất kết quả để làm báo cáo.

Ứng dụng sử dụng một model đang được chọn là **WildTrack Vision**. MegaDetector đề xuất vùng động vật, sau đó ConvNeXt Tiny phân loại từng crop. Với ảnh nhiều động vật, vùng được chấp nhận có độ tin cậy cao nhất cung cấp nhãn chính cho ảnh.

## Chức năng

| Không gian | Khả năng |
| --- | --- |
| **Image Lab** | Ảnh JPG và PNG, filter, bounding box, nhãn trước và sau xử lý, tải ảnh và JSON |
| **Video Lab** | Phát MP4 liên tục, lấy một frame mỗi giây, xem frame ngay, hàng chờ phân loại và phân loại thủ công sau filter |
| **Live Stream** | Nguồn YouTube công khai, HTTP, HTTPS và RTSP, frame nhận diện gần nhất, snapshot và điều chỉnh frame |
| **Analytics** | Dữ liệu backend, lọc lần chạy và nhánh xử lý, xác suất, timeline, ma trận nhầm lẫn, xuất PNG, SVG, CSV và JSON |

Thư viện demo có 16 ảnh, 8 video ngắn và 9 livestream gợi ý. Nguồn và giấy phép của các file mẫu nằm trong [manifest](web/samples/manifest.json). Livestream có thể thay đổi trạng thái theo thời gian.

## Minh họa

### Phân loại ảnh

Khung kết quả và ảnh nhận diện được chụp riêng từ app với ảnh mẫu hổ, giúp tập trung vào nhãn và bounding box.

<table>
<tr><th width="50%">Kết quả phân loại</th><th width="50%">Ảnh gốc và ảnh sau xử lý</th></tr>
<tr>
<td><a href="docs/images/image-results.png"><img src="docs/images/image-results.png" width="440" alt="Kết quả phân loại ảnh hổ"></a></td>
<td><a href="docs/images/image-compare.png"><img src="docs/images/image-compare.png" width="440" alt="Ảnh hổ với bounding box nhận diện"></a></td>
</tr>
</table>

### Demo video và livestream

Bấm ảnh động để mở bản MP4. Video livestream do tác giả dự án cung cấp, ghi lại camera Tembe cùng các khung nhận diện động vật. Demo Video Lab ghi lại quá trình phát video và lấy frame trong ứng dụng.

<table>
<tr><th width="50%">Video Lab</th><th width="50%">Live Stream</th></tr>
<tr>
<td><a href="docs/images/video-demo.mp4"><img src="docs/images/video-demo.gif" width="440" alt="Demo phát video và phân loại frame"></a></td>
<td><a href="docs/images/livestream-user.mp4"><img src="docs/images/livestream-user.gif" width="440" alt="Livestream Tembe có khung nhận diện"></a></td>
</tr>
<tr><td><a href="docs/images/video-demo.mp4">Xem demo video</a></td><td><a href="docs/images/livestream-user.mp4">Xem demo livestream</a></td></tr>
</table>

### Biểu đồ đánh giá model

<table>
<tr><th width="50%">Precision, recall và F1</th><th width="50%">Ma trận nhầm lẫn</th></tr>
<tr>
<td><a href="docs/images/chart-quality.png"><img src="docs/images/chart-quality.png" width="440" alt="Chỉ số validation theo từng lớp"></a></td>
<td><a href="docs/images/chart-confusion.png"><img src="docs/images/chart-confusion.png" width="440" alt="Ma trận nhầm lẫn trên validation"></a></td>
</tr>
</table>

Bấm ảnh tĩnh để xem kích thước đầy đủ. Confidence trong demo là độ tin cậy dự đoán của model, không phải độ chính xác trên dữ liệu mới.

## Kiến trúc

```mermaid
flowchart LR
    A[Ảnh hoặc frame mẫu] --> B[Filter và tiền xử lý]
    B --> C[MegaDetector đề xuất vùng]
    C --> D[Crop động vật]
    C --> E[Không phát hiện]
    D --> F[ConvNeXt Tiny]
    F --> G[Loài hoặc Unknown]
    G --> H[Nhãn ảnh tự tin nhất]
    H --> I[FastAPI và SQLite]
    E --> I
    I --> J[Trình duyệt và biểu đồ]
```

**Backend** sử dụng FastAPI, PyTorch, torchvision, Ultralytics, OpenCV và Pillow. **Frontend** sử dụng HTML, CSS, JavaScript và Apache ECharts. FastAPI phục vụ cả giao diện và REST API trên cùng địa chỉ.

Classifier hiện tại sử dụng backbone ConvNeXt Tiny từ ImageNet được giữ cố định khi học đầu phân lớp 19 đầu ra. Logit Unknown được hiệu chỉnh trên validation. Crop được letterbox về 224 × 224 và chuẩn hóa theo ImageNet.

**Các lớp mục tiêu:** `antelope`, `camel`, `cheetah`, `crocodile`, `deer`, `dolphin`, `elephant`, `giraffe`, `leopard`, `lion`, `lizard`, `monkey`, `penguin`, `rabbit`, `snake`, `squirrel`, `tiger`, `whale`.

`Unknown` là nhãn từ chối. Khi detector không tìm thấy vùng phù hợp, app trả trạng thái không phát hiện riêng.

## Chạy ứng dụng

### 1. Cài thư viện

Chạy PowerShell tại thư mục gốc dự án. Cần Python và mạng để cài thư viện. Một số nguồn YouTube cần Node.js để yt-dlp xử lý JavaScript.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\run.ps1 setup
```

Nếu chạy bằng GPU, cài bản PyTorch phù hợp với môi trường CUDA của máy.

### 2. Đặt model cục bộ

Weights không nằm trong phiên bản repo hiện tại. Lấy hai weights được chấp nhận từ bản lưu riêng của nhóm và đặt đúng đường dẫn.

```text
models/
├── wildtrack-vision.pt
└── detection/
    └── MDV6-yolov10-e-1280.pt
```

[scene_selection.json](models/scene_selection.json) lưu đường dẫn và SHA256 dự kiến. [acceptance.json](models/acceptance.json) lưu kết quả kiểm tra model. App kiểm tra weights khi nạp. Nếu thiếu weights, chức năng filter vẫn hoạt động nhưng không chạy được phân loại.

### 3. Khởi động server

```powershell
.\run.ps1
```

Mở **http://127.0.0.1:8502**. Bấm `Ctrl + C` để dừng server. Nếu cổng đang được sử dụng, chạy `.\run.ps1 app --port 8503` và mở cổng 8503.

Chế độ phát triển tự khởi động lại backend khi mã Python thay đổi và tải lại trang khi giao diện thay đổi. Phiên video và livestream có thể kết thúc khi reload.

## Đánh giá

| Chỉ số | Kết quả | Phạm vi |
| --- | --- | --- |
| Accuracy | 96,7% | 329 crop validation |
| Macro F1 | 0,968 | 18 lớp mục tiêu trên validation |
| Định vị và phân loại đúng | 54 / 72 | Ảnh toàn cảnh validation |

Các số liệu lấy từ [báo cáo model đã lưu](models/model_report.json). Validation đã được dùng để chọn và hiệu chỉnh model, nên đây không phải kết quả test độc lập. Livestream, động vật ở xa, loài ngoài tập lớp và cảnh phức tạp có thể cho kết quả khác.

Video lấy một frame mỗi giây phát. Phân loại có thể chậm hơn và tiếp tục sau khi video phát xong. Livestream lấy mẫu theo khả năng xử lý của máy. Khung nhận diện chỉ hiện trên video khi kết quả còn đủ gần thời điểm phát.

## Cấu trúc dự án

```text
src/wildtrack/       API, phân tích dữ liệu, model, xử lý ảnh và công cụ dataset
web/                Giao diện, biểu đồ và file mẫu
models/             Metadata model và weights cục bộ
configs/            Cấu hình dữ liệu
kaggle_job/         Các thử nghiệm huấn luyện và đánh giá
notebooks/          Notebook chuẩn bị dữ liệu
tests/              Kiểm thử Python và trình duyệt
tools/              Công cụ chuẩn bị file mẫu
docs/               Mô tả kiến trúc và hình ảnh demo
run.ps1             Lệnh cài đặt, chạy và kiểm thử
```

`app/` chứa bản thử nghiệm Streamlit trước đây. Web hiện tại được FastAPI phục vụ từ `web/`.

## Kiểm thử

```powershell
.\run.ps1 test
```

Bài kiểm tra lấy frame trên trình duyệt cần Playwright, Chrome và server chạy ở cổng 8502.

```powershell
.\.venv\Scripts\python.exe tests/browser_video_sampling.py
```

## Tài liệu

- [README tiếng Anh](README.md)
- [Kiến trúc ứng dụng](docs/README.md)
- [Nguồn ảnh và video mẫu](web/samples/manifest.json)
- [Báo cáo model](models/model_report.json)
- [Lựa chọn model](models/scene_selection.json)

Lịch sử phân tích được lưu tại `data/analytics/wildtrack.sqlite3`. Dataset, kết quả sinh ra và weights được Git bỏ qua. Các tác vụ `plan`, `download`, `review`, `finalize`, `train` và `evaluate` cần dữ liệu cùng metadata cục bộ tương ứng. Các thử nghiệm Kaggle không tự thay thế model đang được chọn trong app.
