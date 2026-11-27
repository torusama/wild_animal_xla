# WildTrack AI

Ứng dụng phân loại động vật hoang dã trên ảnh, video và luồng trực tiếp. Dự án được thực hiện cho Lab 03 — Xử lý ảnh và video số, HCMUS.

Ứng dụng có một web chính, chạy bằng FastAPI với giao diện HTML/CSS/JavaScript: Image Lab, Video Lab, Live Stream và Analytics. `run.ps1 app` chỉ khởi chạy web này. Repo còn sót mã Streamlit thử nghiệm tại `app/main.py`; đây không phải giao diện thứ hai của sản phẩm. Video xuất không có âm thanh; live stream lấy mẫu frame theo tốc độ xử lý, không phân loại mọi frame.

## Yêu cầu

- Windows và PowerShell.
- Python 3 cùng `venv`.
- Để chạy phân loại: PyTorch/torchvision, Ultralytics và các weights tương ứng.

Dữ liệu và kết quả chạy không được lưu trong Git. Hai weights cần để chạy ứng dụng được lưu bằng Git LFS; sau khi clone, chạy `git lfs pull` để tải đủ model:

- Classifier chính: `models/wildtrack-vision.pt`
- MegaDetector: `models/detection/MDV6-yolov10-e-1280.pt`
- Báo cáo model dùng trong Analytics: `models/model_report.json`

Thiếu classifier hoặc detector thì giao diện vẫn có thể mở, nhưng các chức năng inference sẽ không sẵn sàng. Chọn lệnh cài PyTorch phù hợp với CPU/GPU trên máy trước khi cài dependencies huấn luyện nếu cần CUDA.

## Cài đặt và chạy ứng dụng

Chạy tại thư mục gốc `wild_animal_xla`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
powershell -ExecutionPolicy Bypass -File .\run.ps1 setup
```

`setup` cài dependencies của ứng dụng, gồm PyTorch, torchvision và Ultralytics. Để cài thêm thư viện huấn luyện:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-detection.txt
```

Khởi động server phát triển:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 app
```

Mở <http://127.0.0.1:8502>. Server tự reload khi mã Python trong `src` thay đổi; trình duyệt tự tải lại khi giao diện trong `web` thay đổi. Reload sẽ dừng phiên video/live đang chạy.

## Các lệnh `run.ps1`

| Lệnh | Tác dụng |
| --- | --- |
| `setup` | Cài dependencies cơ bản từ `requirements-app.txt`. |
| `app` | Chạy ứng dụng FastAPI trên `127.0.0.1:8502`. Có thể truyền thêm tùy chọn Uvicorn, ví dụ `app --port 8503`. |
| `plan` | Tạo kế hoạch tải ảnh sau khi đã chuẩn bị metadata/index. |
| `download` | Tải ảnh theo kế hoạch; tải có giới hạn và có thể tiếp tục sau gián đoạn. |
| `review` | Tạo/cập nhật dữ liệu review để người dùng kiểm tra ảnh trong app. |
| `finalize` | Kiểm tra dữ liệu đã review và tạo dataset cuối; dừng nếu thiếu quota hoặc vi phạm điều kiện. |
| `train` | Huấn luyện classifier từ dataset đã finalize; chọn checkpoint theo validation macro-F1. |
| `evaluate` | Đánh giá `models/best.pt` trên test split đã khóa. |
| `test` | Chạy unit tests bằng `unittest`. |

Dataset pipeline là tùy chọn, riêng với model đang dùng trong ứng dụng và cần metadata/index từ notebook. Trên checkout hiện tại chưa có `configs/classes.json`, `data/manifests/final_manifest.csv` hoặc `results/dataset/final_summary.json`, nên chưa thể train/evaluate dataset mới. Không cần pipeline này nếu chỉ chạy app với weights đã có.

Ví dụ quy trình chuẩn bị/review dữ liệu:

```powershell
# Tạo virtual environment và cài dependencies như phần trên.
# Mở notebooks/prepare_dataset.ipynb, chạy các bước tạo metadata/index và audit.
powershell -ExecutionPolicy Bypass -File .\run.ps1 plan

# Tùy chọn: giới hạn số ảnh trong lần tải này; workers nhận giá trị 1–8.
powershell -ExecutionPolicy Bypass -File .\run.ps1 download --limit 100 --workers 8
powershell -ExecutionPolicy Bypass -File .\run.ps1 review
```

`run.ps1 review` tạo/cập nhật danh sách `review.csv`; bước này cần quyết định nhận/loại ảnh trước khi finalize. Giao diện review trong `app/main.py` là mã Streamlit thử nghiệm còn sót, không thuộc web chính. Nếu không tiếp tục pipeline dataset cũ thì bỏ qua các lệnh chuẩn bị dữ liệu.

Sau khi review đủ dữ liệu, chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 finalize
```

Chỉ train sau khi review và finalize thành công:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 train --batch-size 64 --epochs 30 --patience 5
powershell -ExecutionPolicy Bypass -File .\run.ps1 evaluate
powershell -ExecutionPolicy Bypass -File .\run.ps1 test
```

`train` cũng nhận `--balanced-sampling`; giới hạn huấn luyện là tối đa 30 epochs. `evaluate` chỉ chạy một lần và không ghi đè kết quả test đã có. Nếu `models/best.pt` đã tồn tại, lệnh train sẽ dừng để bảo toàn checkpoint cũ.

Các stage dataset nhận `--root`; riêng `download` hỗ trợ thêm `--limit` và `--workers`. Lệnh train/evaluate cũng nhận `--root`. Dùng `-h` sau lệnh để xem tùy chọn, ví dụ:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 download -h
powershell -ExecutionPolicy Bypass -File .\run.ps1 train -h
```

## Kiểm tra và thử nghiệm bổ sung

Kiểm tra ảnh đã tải trước khi review:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m wildtrack.preprocess_audit
```

Thử nghiệm filter trên cấu hình đã chọn trước:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m wildtrack.evaluation.filter_study --config <duong-dan-file-json> --split val
```

Chỉ dùng `--split test` sau khi đã khóa cấu hình; không dùng test để chọn tham số.

## Model, dữ liệu và kết quả

- Checkpoint ứng dụng và detector được quản lý riêng, không commit vào Git. Đặt chúng vào đúng đường dẫn ở phần Yêu cầu.
- Quy trình dataset dùng metadata và ảnh đã tải/review tại `data/`; cần chuẩn bị index từ notebook trước khi chạy các stage dataset.
- `train` lưu checkpoint thử nghiệm riêng tại `models/best.pt`; checkpoint này không tự thay thế classifier ứng dụng `models/wildtrack-vision.pt`. Metrics và log lưu trong `results/`. Các thư mục này bị ignore để tránh đưa weights, ảnh hoặc dữ liệu cá nhân lên Git.
- Các chỉ số trong tài liệu Analytics là kết quả validation/kiểm toán đã nêu rõ giới hạn; không xem là test độc lập nếu chưa có báo cáo test tương ứng.

## Tài liệu dự án

Các tài liệu hướng dẫn, báo cáo, audit và ghi chú thử nghiệm trước đây đã được gộp tại [`docs/README.md`](docs/README.md). Trong đó có tài liệu Analytics, review dữ liệu, nguồn dataset, huấn luyện Kaggle, báo cáo pilot và các kiểm tra validation. Một số nội dung là ghi nhận lịch sử; luôn xem ngày và phần giới hạn trước khi trích dẫn.
