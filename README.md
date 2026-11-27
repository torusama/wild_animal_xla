# WildTrack AI — Interactive Wildlife Image & Video Classification

**Lab 03 — Digital Image & Video Processing, HCMUS.**

Ứng dụng hiện chỉ dùng **WildTrack Vision** (`wildtrack`): ConvNeXt Tiny với 18 nhãn động vật + `Unknown`, kết hợp MegaDetector lớn để chọn vùng phân lớp. Mỗi ảnh/frame có một nhãn chính lấy từ vùng được phân lớp có confidence cao nhất. Checkpoint hiện tại: `models/wildtrack-vision.pt`; các file model cũ và bản sao đã được xóa theo yêu cầu, giữ lại số liệu thử nghiệm để đối chiếu.

**Analytics Studio** có dashboard ở từng tab ảnh, video, live và trang tổng hợp. Kết quả được lưu SQLite, lọc theo phiên/thời gian/nhánh, có biểu đồ tương tác và nút tải PNG, SVG, CSV, JSON phục vụ report. Trang tổng hợp hiển thị số liệu đánh giá thật của model: precision/recall/F1 từng lớp, confusion matrix, calibration, phân bố dữ liệu và lịch sử học đầu phân lớp. Xem [hướng dẫn dashboard và cách đọc số liệu](docs/analytics-studio.md).

Model hiện tại có accuracy 318/329 crop validation (96,66%), macro-F1 0,96818; trên 72 ảnh toàn cảnh validation, 54 trường hợp vừa định vị vừa phân lớp đúng mục tiêu nguồn. Đây là validation đã tái sử dụng và review AI, chưa phải kết quả test độc lập. Confidence lịch sử sử dụng không phải accuracy. Các phần dữ liệu 30 nhóm và model ResNet bên dưới ghi lại lịch sử dự án; không phải cấu hình chạy hiện tại.

## Chạy bản hiện tại trên Windows

Mở PowerShell tại thư mục `wild_animal_xla`. Môi trường `.venv` của máy hiện tại đã cài dependency dataset/app. Trên máy mới chạy `python -m venv .venv`, sau đó `powershell -ExecutionPolicy Bypass -File .\run.ps1 setup`.

Giao diện chính dùng HTML/CSS/JavaScript và FastAPI REST, phục vụ trên `http://127.0.0.1:8502`. Sau khi chạy lệnh app bên dưới, mở địa chỉ đó trong trình duyệt. Chạy `setup` một lần nếu môi trường chưa có FastAPI. Giao diện Streamlit cũ còn trong `app/main.py` để tham khảo, không phải giao diện mặc định.

Lệnh `run.ps1 app` chạy chế độ phát triển: sửa file Python trong `src` sẽ tự khởi động lại server; sửa HTML/CSS/JS trong `web` sẽ tự tải lại trang sau vài giây. Việc tải lại trang hoặc server sẽ dừng phiên live/video hiện tại và mất trạng thái tạm trên giao diện.

Image Lab, Video Lab và Live Stream đều dùng **WildTrack Vision**. Với ảnh: chọn ảnh, chỉnh filter rồi bấm **Phân loại ảnh**. Với video: chọn MP4, bật **Phân loại hai nhánh** nếu cần so sánh filter rồi bấm **Xử lý video**; video xuất không giữ audio. Mỗi tab có dashboard và lịch sử riêng ở phía dưới. Tab **Analytics** tổng hợp hoạt động và số liệu đánh giá model, tải được báo cáo JSON cùng biểu đồ PNG/SVG. Môi trường trên máy mới cần dependency app, PyTorch/torchvision và ultralytics tương thích; các file weights hiện tại phải được khôi phục riêng vì không nằm trong Git.

Tab **Live Stream** nhận link YouTube công khai (video đã ghi hoặc đang live) hoặc URL luồng HTTP(S), RTSP của nguồn có quyền sử dụng, như MJPEG, HLS hoặc camera IP khi OpenCV/FFmpeg hỗ trợ codec và nguồn. Nhập link, chọn model, bấm **Bắt đầu**. Video nguồn hiển thị phía trên; bên dưới là tối đa 12 frame gần đây đã được phân loại. Chọn frame để giữ nguyên, chỉnh filter, rồi bấm **Phân loại frame đã chỉnh**; nút **Theo dõi frame mới** đưa màn hình về kết quả đang chạy. Tùy chọn **Áp dụng filter trực tiếp cho stream** cho phép so sánh frame gốc và frame đã xử lý liên tục. Ứng dụng lấy mẫu theo tốc độ máy, không phân loại mọi frame. Luồng trong app không phát âm thanh. YouTube cần `yt-dlp` (cài qua `run.ps1 setup`); tùy nguồn và phiên bản yt-dlp có thể cần Node.js để xử lý định dạng. Nội dung yêu cầu đăng nhập không được hỗ trợ. Kết nối có timeout và thử lại giới hạn; dừng khi rời tab hoặc mất kết nối với giao diện. Video và luồng cụ thể phụ thuộc quyền nhúng, codec và mạng.

Với video YouTube đã ghi, app lấy frame gần thời điểm đang phát trong trình phát và cập nhật khi tua; việc giải mã có thể chậm vài giây hoặc không được hỗ trợ với một số nguồn. Với livestream, thời gian trên frame là giờ máy nhận dữ liệu và video nhúng có thể trễ khác với pipeline xử lý. Nút trở về thời điểm trực tiếp chỉ hoạt động sau khi xác nhận stream đang live.

```powershell
# Tải theo plan; tối đa 8 request đồng thời, chạy lại để tiếp tục ảnh thiếu/lỗi.
powershell -ExecutionPolicy Bypass -File .\run.ps1 download

# Tùy chọn: giới hạn số ảnh tải thêm trong lần chạy này.
powershell -ExecutionPolicy Bypass -File .\run.ps1 download --limit 100

# Terminal khác: mở app và vào Review dữ liệu để xác nhận từng ảnh.
powershell -ExecutionPolicy Bypass -File .\run.ps1 app

# Chỉ finalize khi review đủ quota; thiếu thì báo lỗi, không tự đổi quota.
powershell -ExecutionPolicy Bypass -File .\run.ps1 finalize

# Kiểm thử fixture; không tạo metrics thật.
powershell -ExecutionPolicy Bypass -File .\run.ps1 test
```

Các tab hiện có: Image Lab (filter, hai ảnh, export PNG/JSON; inference cần checkpoint), Video Lab (preview/snapshot, ghép hai nhánh cùng timestamp, progress/cancel, MP4 bỏ audio; timeline khi có model), Live Stream (nguồn mạng HTTP(S)/RTSP), Review dữ liệu (quyết định từng ảnh theo ID/hash), Analytics (đọc file thật). Video giả định FPS cố định; codec `mp4v` có thể cần VLC để phát file tải về. Chưa có webcam, Video Library, ablation đã đo, so sánh thực nghiệm Lab 02, screenshots/video demo hay báo cáo nộp bài.

Đã kiểm tra 6 test cho filter, video/frame/FPS/timeline/cancel, và finalize từ chối ảnh chưa review, giữ nguồn nhãn sư tử. Bốn tab đã qua smoke test Streamlit; chưa kiểm thử thủ công trong trình duyệt hoặc inference thật.

Sau khi finalize, cài PyTorch/torchvision tương thích thiết bị và các gói `requirements-train.txt`, rồi chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 train --batch-size 64
powershell -ExecutionPolicy Bypass -File .\run.ps1 evaluate
```

Checkpoint chọn theo validation macro-F1, tối đa 30 epochs, early stopping patience 5. `evaluate` ghi test metrics/confusion matrix từ `best.pt`, không ghi đè kết quả test cũ. E3: với `PYTHONPATH=src`, chạy `python -m wildtrack.evaluation.filter_study --config <json> --split val` để thử cấu hình chọn trước; khóa cấu hình trước khi dùng `--split test`. Không có accuracy dự kiến hoặc checkpoint mẫu.

## 1. Quyết định phạm vi — Codex phải tuân thủ

- Một classifier duy nhất: ResNet-18 pretrained ImageNet, fine-tune cho bài toán multi-class trên ảnh toàn cảnh/frame. Mục tiêu 30 nhóm động vật + 1 Background/Empty, 31 logits; số lớp chỉ được khóa sau khi audit dữ liệu và người dùng duyệt. Không tự ý đổi kiến trúc hoặc dataset.
- Dữ liệu chính: Snapshot Safari 2024 Expansion. Mục tiêu 1.000 ảnh hợp lệ/lớp, 31.000 ảnh; không tải toàn bộ dữ liệu gốc. Không sử dụng YOLO, object detection, bounding box inference, tracking, counting, segmentation, MLP đa lớp thứ hai hoặc nhận diện người/xe.
- Classification là single-label: ảnh/frame nhiều loài vẫn chỉ dự đoán một lớp đại diện theo argmax; không khẳng định phát hiện hết động vật. Không gán nhãn train/test đa loài tùy tiện.
- Hai module xử lý ảnh và AI hoạt động độc lập hoặc kết hợp; chạy cùng model trên ảnh gốc và ảnh đã xử lý để so sánh. Video áp dụng filter từng frame, phân loại các frame và tổng hợp theo khoảng thời gian. Real-time phải thực hiện classification liên tục trên frame nhận được và chỉnh filter trực tiếp; nguồn streaming trực tuyến được thầy chấp nhận.
- P0: dataset, classifier, Image Lab, Video Lab, Analytics, báo cáo. P1: Video Library. P2: Live Camera / Real-time bonus. Không để bonus chặn phần bắt buộc.
- UI ưu tiên tiếng Việt; tên biến, hàm, class, comment code bằng tiếng Anh. Không tạo số liệu giả, không đánh dấu hoàn thành khi chưa kiểm thử. Không sửa README để tự mở rộng scope.
- Người dùng đã duyệt gộp nhãn sư tử và yêu cầu triển khai tiếp các chức năng. Có thể chuẩn bị code phase sau; chỉ chạy train/evaluate khi dataset đã review và finalize. Không coi code đã viết là thực nghiệm hoàn thành.

## 2. Nguồn yêu cầu

Đề `DIVP-CLC-LQN-P03-Lab03-v1.0.pdf` mục I–III: C >= 3, dataset mô tả + public Google Drive backup, nâng cấp classifier, đánh giá; upload JPG/PNG/MP4, real-time bonus; color/geometric/smoothing sliders, original vs processed; Top-1, confidence %, processing time, biểu đồ tất cả lớp, snapshot/export; phân tích binary vs multi-class (loss, gradient, weight updates, complexity), tác động OpenCV, confusion matrix, sơ đồ kiến trúc, screenshots, video demo public; báo cáo và source.

Phản hồi thầy: một lớp chính cho toàn ảnh là đủ; cả pipeline kết hợp và module độc lập đều phù hợp; video phân loại frame và tổng hợp theo khoảng thời gian; filter trên video phù hợp; real-time classification và filter trực tiếp, có thể dùng stream trực tuyến; được chuyển MLP sang CNN/ResNet và fine-tune pretrained weights, phải giải thích toán học/kỹ thuật. Không bắt buộc detection.

Lab 01: `24127318_Lab01.zip` → `source/24127318.py`. Kế thừa thuật toán xử lý ảnh, kiểm tra lại khi tích hợp RGB. Lab 02: `24127318_p02.zip` → `24127318_p02/source/24127318.ipynb`, binary MLP Fashion-MNIST; đối chiếu notebook thật khi viết báo cáo. Các file nguồn lab trước và PDF đề không được nhân bản vào skeleton này; giữ riêng để tham khảo.

## 3. Dataset và ground truth

- Trang chính thức: https://lila.science/datasets/snapshot-safari-2024-expansion/
- Metadata ZIP (link trực tiếp từ trang chính thức): https://storage.googleapis.com/public-datasets-lila/snapshot-safari-2024-expansion/snapshot_safari_2024_metadata.zip
- Image base URL: https://storage.googleapis.com/public-datasets-lila/snapshot-safari-2024-expansion/
- Azure mirror: https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshot-safari-2024-expansion/
- Cách truy cập ảnh riêng lẻ: https://lila.science/image-access ; CCT format: https://lila.science/coco-camera-traps
- License: Community Data License Agreement, permissive variant (theo trang nguồn; kiểm tra và lưu bản license/attribution trước khi phân phối): https://cdla.io/permissive-1-0/ (đối chiếu link license trên trang dataset).
- Nguồn công bố: 4.029.374 ảnh, 151 nhóm nhãn, 1.824 location IDs, 15 dự án camera trap. Empty, Impala, Zebra phổ biến. Đây không phải thống kê dataset con đã xử lý.
- CCT JSON gồm `images`, `annotations`, `categories`; nối `image_id` với `images.id`, `category_id` với `categories.id`. `file_name` tạo URL từng ảnh; kiểm tra trường `location`, `seq_id`, `datetime`, `corrupt`, `sequence_level_annotation` trong metadata thật. Ground truth là nhãn loài/empty; nhãn chuỗi có thể không đúng từng frame. Không coi metadata là ground truth pixel-level hoặc tracking. Không dựa vào thứ tự danh sách để suy ra category ID.

### 3.1. Chọn lớp

Đã duyệt ngày 24/11/2026: `lionfemale` (69), `lionmale` (70), `lioncub` (68) gộp vào nhóm nội bộ 1000 `lion`; giữ ID nguồn riêng trong manifest. Thay `bustardkori` bằng sư tử trong proposal cũ; chấp nhận mốc 1.500 sequence cho waterbuck và porcupine. Danh sách hiện tại: `configs/dataset_selection.json`; plan: `data/manifests/download_plan.csv`. `configs/classes.json` chỉ sinh sau finalize. Đã lưu trang nguồn và license trong `docs/dataset_sources/`; backup Drive chưa có vì dataset chưa hoàn tất.

Ưu tiên động vật hoang dã châu Phi, có hình thái đa dạng và các nhóm tương đồng để nghiên cứu nhầm lẫn. Danh sách ứng viên (KHÔNG phải 30 lớp đã xác minh): lion, cheetah, leopard, spotted hyena, jackal, bat-eared fox, elephant, rhinoceros, hippopotamus, buffalo, giraffe, zebra, impala, wildebeest, Thomson's gazelle, Grant's gazelle, hartebeest, topi, eland, kudu, oryx, springbok, waterbuck, bushbuck, warthog, baboon, vervet monkey, ostrich, guineafowl, porcupine. Dự phòng: aardvark, aardwolf, brown hyena, duiker, steenbok, dik-dik, bushpig, mongoose (chỉ chọn nhãn taxonomy hợp lệ), honey badger, serval, caracal, klipspringer, reedbuck, nyala, sable antelope, roan antelope. Không chọn nhãn người, xe, gia súc, unknown, generic animal hoặc lớp cha/con chồng lấn. Nếu source chỉ có nhãn nhóm (vd. zebra, jackal), ghi đúng nhóm, không tự đổi thành loài sinh học cụ thể. Không gộp nhãn khác category ID nếu chưa duyệt taxonomy. Notebook gợi ý từ tên thực trong metadata; lựa chọn cuối cùng phải duyệt sau thống kê. Empty là lớp riêng, không đồng nghĩa unknown hoặc loài ngoài scope.

### 3.2. Quy trình chuẩn bị (Phase 1)

1. Chạy `notebooks/prepare_dataset.ipynb` trên Kaggle/Colab hoặc local. Internet cần bật. Tải riêng metadata ZIP, đọc JSON theo streaming `ijson` vào SQLite; không load toàn bộ JSON vào RAM. Có thể đặt `WILDTRACK_ROOT` và cung cấp ZIP metadata có sẵn. Kiểm tra dung lượng và giới hạn tải.
2. Audit category, ảnh single-label, camera, sequence, nhãn yếu; xuất `class_audit.csv`, thống kê thiếu metadata. Loại corrupt, ảnh thiếu camera, ảnh multi-label, nhãn không xác định. Chỉ giữ nhãn hợp lệ sau review. Không tải ảnh ở bước audit.
3. Ưu tiên lớp có >= 2.000 sequence ứng viên (mốc đề xuất), >= 10 camera. 30 lớp + Empty; nếu không đủ, chọn dự phòng hoặc giảm scope sau khi người dùng đồng ý. Tên nhãn thật được ghi vào `configs/classes.json` chỉ sau khi split/finalize thành công; thứ tự folder và index phải nhất quán với ImageFolder.
4. Chia theo camera trên toàn dataset đã chọn (không chia ngẫu nhiên từng ảnh); sequence phải nằm trong một split, kiểm tra giao nhau. Mục tiêu train/val/test 800/100/100 mỗi lớp. Dùng tối đa một ảnh mỗi sequence có ID; thiếu sequence vẫn giữ camera isolation và ghi rõ không xác minh được sequence. Tạo plan dự phòng 1.5 lần quota (tối đa ~46.500 ảnh với 31 lớp), ưu tiên nhiều camera. Không tăng quota hay tải bù vô hạn. Chọn split theo metadata, không theo kết quả model.
5. Chỉ sau khi duyệt plan và bật cờ tải: tải từng URL bằng HTTP, timeout/retry có giới hạn, lưu ảnh chọn lọc ở `data/staging/`; bỏ ảnh lỗi/quá nhỏ, giữ aspect ratio, resize cạnh dài tối đa 512, JPEG chất lượng 90. Không lưu cả ảnh gốc lẫn ảnh resize; ghi hash, log lỗi; tiếp tục được khi gián đoạn. Kiểm soát dung lượng và tổng request. Không tải cả bucket, không dùng `gsutil -m cp -r`.
6. Kiểm tra hình ảnh thật: review nhãn từng ảnh (đặc biệt val/test và sequence-level), loại ảnh không có loài ghi nhãn hoặc nhiều loài, ảnh mờ không nhận dạng được; giữ ảnh ngày/đêm nếu vẫn nhận dạng rõ. Không dùng classifier tự gán lại ground truth. Notebook tạo CSV review; `accept/reject` do người kiểm tra điền. Chỉ finalize ảnh đã accept. Exact hash + dHash trùng được loại; near-duplicate cần kiểm tra thêm nếu có dấu hiệu; không claim dHash loại được mọi near-duplicate. Tải bù cùng split nếu thiếu, không lấy từ split khác. Nếu không đủ quota, báo thiếu; không nhân bản ảnh hay tự giảm lớp.
7. Final dataset `data/processed/{train,val,test}/{class_slug}/*.jpg`, manifest CSV nguồn/nhãn/camera/sequence/split/hash/đường dẫn/review, `configs/classes.json` + dataset summary. Target 31.000 ảnh (24.800/3.100/3.100); chỉ công bố sau kiểm tra. Augmentation chỉ on-the-fly trên Train ở phase training, không tạo bản sao trên ổ cứng. Không thay split/test sau khi bắt đầu đánh giá. Lưu license, dataset card, public Google Drive backup có quyền truy cập; khóa sau deadline.

## 4. Classifier (Phase 2, chưa làm)

- PyTorch/torchvision `resnet18(weights=ResNet18_Weights.DEFAULT)`; `fc = Linear(512, C)`, C từ class mapping đã khóa. RGB 224×224, normalization ImageNet, deterministic resize/crop phù hợp với ảnh toàn cảnh. Kiểm tra BGR/RGB. Không center crop làm mất đối tượng nếu có thể; dùng resize giữ tỷ lệ và padding nhất quán, ghi cấu hình.
- Train: head-only warmup tùy chọn, fine-tune backbone, AdamW, batch 64 (giảm khi OOM), max 30 epochs, mixed precision khi GPU hỗ trợ, seed 42, early stopping theo validation macro-F1 hoặc loss (chọn trước). LR khởi điểm head 1e-3, backbone 1e-4, điều chỉnh chỉ qua validation. Không softmax trước CrossEntropyLoss. Validation/test không random augmentation. Lưu best checkpoint, optimizer config, history, mapping, transform, package versions; test đúng checkpoint đã chọn.
- Inference: `eval()` + `inference_mode()`, softmax, Top-1 argmax, confidence = probability × 100, all-class distribution. Background là nhãn cảnh trống; có thể hiển thị low confidence/uncertain nếu threshold được chọn từ validation, không đảm bảo OOD. Không gọi Empty chỉ vì softmax thấp. Tách filter time, model preprocessing/inference time và tổng processing time, GPU timing đồng bộ nếu cần. CPU fallback.
- Evaluation: accuracy, macro/weighted F1, per-class precision/recall/F1/support, confusion matrix C×C, train/val curves, examples đúng/sai, inference latency. Đánh giá theo camera held-out, nêu hạn chế camera trap vs ảnh upload/livestream. Không hứa accuracy trước khi chạy. Ưu tiên một model duy nhất dùng cho cả ảnh, video, live.
- Augmentation train: mild horizontal flip, brightness/contrast, scale/crop nhẹ (không làm mất đối tượng), không áp dụng cho val/test. Nghiên cứu filter tách biệt augmentation.

## 5. Các feature của app (Phase 3–4)

### Image Lab — P0

Upload JPG/JPEG/PNG, validate decode, Original/Processed song song; slider và reset. Ba chế độ: Processing Only, Classification Only (original), Combined (cùng model trên original và processed). Hiển thị Top-1, confidence %, filter/inference/total time, chart đầy đủ C lớp, thay đổi Top-1 và confidence. Snapshot/download ảnh gốc, ảnh processed, ảnh overlay; export prediction CSV/JSON tùy chọn.

### Video Lab — P0; Video Library P1

Upload MP4, play/pause/seek và tốc độ phát nếu player hỗ trợ; preview frame, cùng filter trên từng frame, so sánh video gốc và processed đồng bộ timestamp. Classification trên từng frame được chọn (sampling stride/rate cấu hình), so sánh hai nhánh cùng frame; giữ output FPS/duration đúng, nhãn ở frame chưa infer phải ghi last prediction hoặc unknown. Timeline theo cửa sổ 5s (tùy chỉnh), lấy trung bình phân phối softmax của các frame trong cửa sổ rồi argmax, ghi số frame; confidence là xác suất trung bình của lớp được chọn. Không biến toàn bộ video thành một nhãn duy nhất. Progress, cancel, lỗi codec, streaming decode/encode, không giữ toàn video trong RAM. Snapshot, export MP4 và timeline CSV; FFmpeg khi cần, ghi rõ audio giữ hay bỏ. Library: video mẫu có quyền dùng, nguồn/attribution, vẫn hỗ trợ upload riêng.

### Live Camera — P2 bonus

Curated library nguồn livestream động vật được phép truy cập/phân tích (HLS/RTSP/HTTP hợp lệ hoặc webcam tùy chọn), không scrape/bypass nguồn hạn chế, không giả video ghi sẵn là live. Start/Stop, health check, timeout/reconnect có giới hạn. Classification liên tục trên frame nhận được (sampling theo năng lực thiết bị, latest-frame queue tránh backlog), filter thay đổi trực tiếp, original/processed cùng thời điểm, Top-1/confidence/all-class chart, FPS và processing time, snapshot. Empty/uncertain khác với mất kết nối; không hiển thị live nếu chỉ playback. Không cần GPU/livestream để app file mode chạy. Không khẳng định nhận diện mọi loài hoặc đếm cá thể.

### Analytics — P0

Dataset stats và camera split, training history, confusion matrix, accuracy/precision/recall/F1, filter ablation, Binary Lab 02 vs Multi-class Lab 03. Chỉ đọc kết quả thực đã lưu, không mock thành số liệu thật.

### Traditional image processing — dùng chung

| Group | Feature |
|---|---|
| Color | Brightness, Contrast, Saturation/HSV, Logarithm, Histogram Equalization |
| Geometry | Rotation, Translation, Scaling, Resize, Flip; Nearest Neighbor/Bilinear interpolation |
| Smoothing | Gaussian Blur, Median Blur |
| Optional | Sobel (chỉ nếu core đã hoàn thành) |

OpenCV/NumPy, kế thừa Lab 01, giải thích phương pháp. Filter pipeline cố định, ghi thứ tự và tham số; default identity; không mutate original; kernel số lẻ, clip uint8, equalize luminance thay vì phá màu RGB, bảo toàn kích thước canvas khi export video; xử lý grayscale chuyển về RGB cho classifier. Model transform và interactive filter là hai việc khác nhau.

## 6. Kiến trúc

```mermaid
flowchart TD
    I[Image / MP4 / authorized live] --> D[Decode and validate]
    D --> O[Original frame]
    D --> F[Interactive OpenCV filters]
    O --> M[Shared ResNet-18]
    F --> M
    O --> U[Dashboard]
    F --> U
    M --> U
    U --> E[Snapshot / Export / Timeline]
```

Python, PyTorch, torchvision, OpenCV, NumPy, Pillow, pandas, scikit-learn, Matplotlib/Plotly, Streamlit, FFmpeg. Phase dataset chỉ cần `ijson`, `requests`, `pandas`, `numpy`, `Pillow`, `tqdm`, `matplotlib`; chưa cài PyTorch/Streamlit khi chưa cần. Không tạo nhiều service/framework ngoài phạm vi. Core ML tách UI; class mapping và inference output schema dùng chung. API dự kiến: `apply_filters(image, config)`, `predict(image) -> {class_id, class_name, probabilities, confidence, inference_ms}`, `process_video(source, config, callback)`, `aggregate_timeline(frame_predictions, window_seconds)`.

## 7. Thực nghiệm và báo cáo

E1: test độc lập, metrics classifier và C×C confusion matrix. E2: binary MLP Lab 02 vs multi-class CNN Lab 03: sigmoid/BCEWithLogitsLoss vs softmax/CrossEntropyLoss, gradient theo logit p-y và p_k-y_k, backprop/weight update, residual connection, params/MACs/FLOPs, latency (cùng thiết bị/điều kiện khi có thể). Không quy mọi chênh lệch accuracy cho số lớp vì dataset và kiến trúc khác. E3: cùng checkpoint, cùng test IDs, original vs Gaussian/Median, brightness/contrast, rotate/flip đã định trước theo validation; accuracy, macro-F1, prediction flip rate, latency; confidence không đồng nghĩa accuracy. Không chọn filter theo test. Report limitations (sequence label noise, class balance vs thực tế, background bias, OOD, camera trap domain shift).

Nộp `24127318_p03.zip` gồm `doc/` (report .docx/.odt/LaTeX source và PDF) và `source/` (toàn bộ code sạch, hướng dẫn chạy). Báo cáo: dataset card + public Drive backup, architecture diagram, phương pháp/pseudocode thay vì chép code, metrics/confusion matrix, filter study, comparison E2, screenshots theo từng chức năng, self-assessment 0–100%, public video demo link (không sửa sau deadline). Source có comment tương ứng. Không đưa cache, secrets hoặc toàn dataset vào ZIP bài nộp; đảm bảo checkpoint tải được theo hướng dẫn.

## 8. Cấu trúc repository và thứ tự triển khai

```text
wildtrack-ai/
├── README.md
├── .gitignore
├── requirements-data.txt
├── configs/                       # classes.json sinh sau finalize; cấu hình train/filter sau
├── notebooks/
│   └── prepare_dataset.ipynb    # notebook duy nhất hiện tại
├── data/
│   ├── metadata/                  # metadata zip, SQLite index
│   ├── manifests/                 # plan, review, download log, final manifest
│   ├── staging/                   # ảnh ứng viên đã resize
│   └── processed/                 # ImageFolder train/val/test sau finalize
├── src/wildtrack/
│   ├── classification/            # model/train/evaluate/infer tương lai
│   ├── processing/                # filters/video/live tương lai
│   └── evaluation/                # filter study/metrics tương lai
├── app/pages/                     # Image Lab, Video Lab, Live Camera, Analytics tương lai
├── assets/{sample_videos,streams}/ # nguồn demo có quyền sử dụng
├── models/                        # best checkpoint
├── results/{dataset,classifier,filter_study}/
├── tests/
└── docs/                          # dataset card, architecture, guide, report
```

Các thư mục tương lai để trống, không tạo file stub lan man. Thứ tự: audit metadata → chọn lớp và duyệt camera split → tải ứng viên → review/finalize → train/evaluate → Image Lab/Video Lab → E2/E3/Analytics → library/live nếu còn thời gian → báo cáo. Mỗi phase có log thật và test; không làm phase tiếp theo khi data contract chưa khóa.

## 9. Chạy Phase 1

`pip install -r requirements-data.txt` (hoặc cell cài dependency trong notebook). Mở notebook từ repo hoặc thư mục notebooks; Kaggle có thể đặt `WILDTRACK_ROOT=/kaggle/working/wildtrack-ai`, Colab đặt đường dẫn writable phù hợp. Chạy từ đầu tới audit, đọc `results/dataset/class_audit.csv`; chọn danh sách category ID thật, chạy plan. Cờ tải mặc định False. Review CSV rồi finalize. Không tải hết dataset. Notebook đã qua kiểm tra cú pháp, schema Jupyter và smoke test bằng dữ liệu tổng hợp (3 lớp, 20 camera) cho index/audit/split/review/finalize. Chưa chạy trên metadata/ảnh thật hoặc kiểm tra HTTP download thực tế; cần kiểm tra log và sửa schema nếu nguồn thực khác. Không coi việc sinh code là data đã hoàn tất.

## 10. References

- Dataset / CCT: các URL mục 3.
- ResNet-18: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- OpenCV: https://docs.opencv.org/4.x/
- Streamlit: https://docs.streamlit.io/
- PyTorch CrossEntropyLoss: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
