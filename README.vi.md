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
    A[Ảnh / frame video / livestream] --> B[Ảnh RGB]
    B --> C[Nhánh gốc]
    B --> D[Màu sắc / hình học / làm mịn]
    C --> E[MegaDetector tìm vùng động vật]
    D --> F[Nhánh đã xử lý]
    F --> E
    E --> G[Crop động vật]
    E --> H[Không phát hiện]
    G --> I[ConvNeXt Tiny: 18 loài + Unknown]
    I --> J[Vùng được chấp nhận tự tin nhất]
    J --> K[FastAPI: nhãn, xác suất, thời gian]
    H --> K
    K --> L[Trình duyệt: ảnh trước sau và biểu đồ]
    K --> M[SQLite analytics / xuất ảnh, video, dữ liệu]
```

**Backend** sử dụng FastAPI, PyTorch, torchvision, Ultralytics, OpenCV và Pillow. **Frontend** sử dụng HTML, CSS, JavaScript và Apache ECharts. FastAPI phục vụ cả giao diện và REST API trên cùng địa chỉ.

Classifier hiện tại sử dụng backbone ConvNeXt Tiny từ ImageNet được giữ cố định khi học đầu phân lớp 19 đầu ra. Logit Unknown được hiệu chỉnh trên validation. Crop được letterbox về 224 × 224 và chuẩn hóa theo ImageNet.

**Các lớp mục tiêu:** `antelope`, `camel`, `cheetah`, `crocodile`, `deer`, `dolphin`, `elephant`, `giraffe`, `leopard`, `lion`, `lizard`, `monkey`, `penguin`, `rabbit`, `snake`, `squirrel`, `tiger`, `whale`.

`Unknown` là nhãn từ chối. Khi detector không tìm thấy vùng phù hợp, app trả trạng thái không phát hiện riêng.

Xử lý ảnh và AI có thể chạy riêng hoặc kết hợp so sánh hai nhánh. Với chỉnh màu/làm mịn, hệ thống có thể giữ box từ ảnh gốc và phân loại lại pixel đã xử lý. Biến đổi hình học chạy lại detector. Brightness, contrast, logarithm và cân bằng histogram CDF ảnh xám dùng công thức Lab01; phép giảm sáng dùng số có dấu. Hình học và làm mịn dùng OpenCV.

## Chạy ứng dụng

Cần Python 3.11+ trên Windows và internet cho lần chạy đầu. Tại thư mục gốc repo:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Launcher tự tạo `.venv` nếu chưa có và kiểm tra thư viện đã cài bằng pip ở chế độ offline, kể cả phiên bản và các thư viện phụ thuộc trong [requirements.txt](requirements.txt). Nếu đã đủ thì bỏ qua cài đặt; chỉ chạy pip install khi còn thiếu hoặc sai phiên bản, giữ lại các gói đã phù hợp. Không cần file đánh dấu lần cài trước. Khi server khởi động, tài nguyên thiếu hoặc sai hash được tải từ Kaggle public và kiểm tra SHA256:

| Tài nguyên | Nguồn | Version cố định |
| --- | --- | --- |
| Classifier ConvNeXt và MegaDetector, khoảng 228 MiB | [Model weights](https://www.kaggle.com/datasets/vtan2405/wildtrack-ai-lab03-model-weights) | 1 |
| 16 ảnh, 8 video và 8 poster, khoảng 8,7 MiB | [Demo media](https://www.kaggle.com/datasets/vtan2405/wildtrack-ai-lab03-demo-media) | 2 |

Không cần đăng nhập Kaggle để tải các tài nguyên public này. Những lần chạy sau dùng lại file hợp lệ trên máy. Dataset training không được tải khi mở web. Các URL livestream YouTube giữ trong `web/samples.js` và kết nối trực tiếp đến nguồn.

Chờ log **Application startup complete** rồi mở **http://127.0.0.1:8502**. Lần đầu cài PyTorch và các thư viện có thể mất vài phút; dòng `Installing collected packages` vẫn là bước cài, chưa chạy web. `Using cached` nghĩa là dùng lại file tải sẵn nhưng vẫn cần giải nén/cài. Nếu dừng giữa chừng, chạy lại cùng lệnh để cài tiếp các gói còn thiếu. Clone hoặc giải nén sang thư mục mới cần cài lần đầu vì `.venv` không được đưa vào Git; các thư viện cài bằng Python ngoài `.venv` không thuộc môi trường này.

Dừng server bằng `Ctrl + C`. Dùng `.\run.ps1 app --port 8503` để đổi cổng. Một số nguồn YouTube cần Node.js cài riêng. Chạy GPU cần bản PyTorch phù hợp với CUDA của máy.

Cài thư viện thủ công cũng dùng cùng file:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PowerShell chặn `run.ps1` do chưa có chữ ký số

Nếu chạy `.\run.ps1` gặp `cannot be loaded`, `is not digitally signed`, `running scripts is disabled` hoặc `PSSecurityException` / `UnauthorizedAccess`, chính sách thực thi (Execution Policy) của PowerShell đã chặn launcher trước khi ứng dụng khởi động.

Mở PowerShell tại thư mục chứa `run.ps1` (thư mục gốc repo, hoặc `source` trong bản nộp). Với bản tải về từ nguồn tin cậy, bỏ đánh dấu chặn file tải xuống rồi chạy lại:

```powershell
Unblock-File -Path .\run.ps1
.\run.ps1
```

`Unblock-File` xử lý trường hợp `RemoteSigned` chặn file tải về; lệnh này không thay đổi Execution Policy. Nếu vẫn bị chặn, dùng lệnh ở phần hướng dẫn chạy ứng dụng để cho phép chạy trong tiến trình PowerShell đó:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Để chạy trực tiếp các lệnh `.\run.ps1` khác trong phiên terminal hiện tại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run.ps1 app --port 8503
```

Các thiết lập theo tiến trình tự hết hiệu lực khi đóng tiến trình PowerShell tương ứng và không cần quyền Administrator. Nếu máy của trường vẫn chặn, chạy `Get-ExecutionPolicy -List` và nhờ quản trị viên kiểm tra `MachinePolicy` / `UserPolicy` vì các chính sách này được ưu tiên hơn. Tham khảo [Execution Policy](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies/) và [Unblock-File](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.utility/unblock-file/) của Microsoft.

## Huấn luyện và dữ liệu

Model hiện tại được train trong notebook public [WildTrack ConvNeXt Open Pilot trên Kaggle](https://www.kaggle.com/code/vtan2405/wildtrack-convnext-open-pilot). Source train trong repo là [train_convnext_probe.py](kaggle_job/train_convnext_probe.py); [calibrate_convnext_unknown.py](kaggle_job/calibrate_convnext_unknown.py) thực hiện hiệu chỉnh bias Unknown sau train.

Pipeline sử dụng Open Images đã review cho 18 loài, kết hợp tight/context view, crop detector và mẫu Unknown:

| Dataset | Vai trò |
| --- | --- |
| [Paired Context](https://www.kaggle.com/datasets/vtan2405/wild-animals-18-context-20261126) | 1.150 nguồn train và 329 nguồn validation |
| [Detector Crops](https://www.kaggle.com/datasets/vtan2405/wildtrack-detector-crops-20261126) | Crop detector được chấp nhận và quyết định loại nguồn |
| [Reviewed Unknown](https://www.kaggle.com/datasets/vtan2405/wildtrack-reviewed-unknown-20261126) | Mẫu loài ngoài tập lớp và ảnh nền |
| [Diverse Unknown](https://www.kaggle.com/datasets/vtan2405/wildtrack-diverse-unknown-20261126) | Bổ sung mẫu loài ngoài tập lớp |

Dataset training giữ nguyên quyền truy cập hiện có. [training_provenance.json](configs/training_provenance.json) lưu hash model, nguồn train, phiên bản notebook và số mẫu dự kiến. Notebook train nằm trên Kaggle; không cần notebook local để dùng repo. Không có notebook Kaggle riêng để tải dataset đã chọn: [openimages_18_animals.py](src/wildtrack/openimages_18_animals.py) tải ứng viên gốc, [prepare_openimages_candidate.py](src/wildtrack/prepare_openimages_candidate.py) chuẩn bị crop cần review, còn [prepare_context_pilot.py](kaggle_job/prepare_context_pilot.py) tạo tight/context view từ ảnh đã chọn. Lệnh backup dưới đây khôi phục đúng dữ liệu được chọn, không chọn lại ứng viên hoặc tự chấp nhận nhãn.

Lệnh Python khôi phục backup đã chọn, kiểm tra hash ảnh và rò rỉ split, sau đó xuất manifest cùng thống kê các view dùng để train:

```powershell
.\run.ps1 dataset --backup ..\submission\24127318_dataset_backup.zip
```

Khi dữ liệu đã được khôi phục, dùng `.\run.ps1 dataset`. Kết quả nằm trong `results/dataset_current/`. Lệnh giữ nguyên nhãn và cách chia tập. Sau loại bảy nguồn train, còn 1.143 tight crop + 1.143 context view, kèm 68 crop detector train/22 validation và 283 mẫu Unknown train/126 validation. Các view cùng nguồn không phải ảnh độc lập.

Train lại trên máy cần GPU và dataset đã khôi phục:

```powershell
.\run.ps1 train --input-root data --output results/convnext_retrain
.\run.ps1 calibrate results/convnext_retrain/best.pt --output results/convnext_recalibration
```

Kết quả train lại không tự thay model đang được web sử dụng.

## Đánh giá

| Chỉ số | Kết quả | Phạm vi |
| --- | --- | --- |
| Accuracy | 96,7% | 329 crop validation |
| Macro F1 | 0,968 | 18 lớp mục tiêu trên validation |
| Định vị và phân loại đúng | 54 / 72 | Ảnh toàn cảnh validation |

Nguồn: [báo cáo model](models/model_report.json). Validation đã được dùng để chọn model và hiệu chỉnh, nên đây không phải kết quả test độc lập. Confidence trên ảnh mới không phải số đo accuracy. Động vật ở xa, loài ngoài tập lớp và cảnh khó có thể cho kết quả khác.

Khi phát video, app lấy một frame mỗi giây để đưa vào hàng chờ suy luận. Xuất MP4 xử lý mọi frame, tùy chọn lấy mẫu AI mỗi 15 frame và tổng hợp theo cửa sổ 5 giây. MP4 xuất không có âm thanh. Preview livestream và inference chạy với tốc độ khác nhau; box chỉ hiển thị khi còn khớp thời điểm phát.

## Cấu trúc dự án

```text
src/wildtrack/       API, analytics, model, filter và kiểm tra dataset
web/                Giao diện, biểu đồ và danh sách mẫu
models/             Metadata model và weights đã tải
configs/            Cấu hình tải tài nguyên và nguồn gốc training
kaggle_job/         Script huấn luyện và đánh giá
tests/              Kiểm thử Python và trình duyệt
tools/              Công cụ chuẩn bị mẫu và đóng gói
docs/               Số liệu model, kết quả kiểm tra và video demo
requirements.txt    Thư viện dùng chung
run.ps1             Lệnh cài đặt, chạy web, dataset và train
```

Dữ liệu chạy và lịch sử phân tích lưu cục bộ trong `data/`. Báo cáo sinh ra nằm trong `results/`; weights và media mẫu được tải khi cần. Các tài nguyên sinh ra này không đưa vào Git.

## Kiểm thử

Sau khi cài thư viện:

```powershell
.\run.ps1 samples
.\run.ps1 test
```

Kiểm tra trình duyệt cần Chrome và server ở cổng 8502:

```powershell
.\.venv\Scripts\python.exe tests/browser_video_sampling.py
.\.venv\Scripts\python.exe tests/browser_video_export.py
```

## Tài liệu

- [README tiếng Anh](README.md)
- [Nguồn gốc training](configs/training_provenance.json)
- [Notebook train trên Kaggle](https://www.kaggle.com/code/vtan2405/wildtrack-convnext-open-pilot)
- [Cấu hình train](docs/training/convnext_training_config.json)
- [Calibration Unknown](docs/training/unknown_calibration.json)
- [Nguồn và giấy phép ảnh/video mẫu](web/samples/manifest.json)
- [Báo cáo model](models/model_report.json)
- [Lựa chọn model](models/scene_selection.json)
