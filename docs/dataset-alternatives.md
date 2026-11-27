# Nguồn dữ liệu có nhãn theo ảnh hoặc vùng con vật

Khảo sát ngày 25/11/2026 để tìm nguồn thay hoặc bổ sung cho pilot Snapshot Safari. Đã tải và kiểm tra một pilot ảnh Open Images train/validation; chưa train model bằng nguồn mới và chưa khẳng định nhãn nào hoàn hảo.

## Open Images V7 — ứng viên ưu tiên cho các loài phổ biến

Nguồn: https://storage.googleapis.com/openimages/web/factsfigures_v7.html và https://storage.googleapis.com/openimages/web/download_v7.html . Bộ detection có 600 lớp, 16 triệu bounding box; phần lớn box do người vẽ và phần còn lại được người xác nhận vị trí. Kiểm tra file 600 lớp cho thấy có Lion, Tiger, Brown bear, Polar bear, Zebra, Giraffe, Elephant, Rhinoceros, Leopard, Cheetah, Hippopotamus, Antelope, Monkey, Crocodile, Ostrich. Những tên này thường là nhóm rộng, không bảo đảm giống 31 nhãn cũ ở cấp loài.

Đã tải metadata bbox validation và đếm số **ảnh validation** duy nhất sau khi bỏ các box có `IsDepiction=1`: Lion 52; Tiger 15; Brown bear 15; Zebra 23; Elephant 28; Giraffe 15; Cheetah 29; Leopard 40; Hippopotamus 9. Các số này không phải số ảnh train. Một ảnh nhiều box chỉ đếm một lần; không lọc hết các box bị che khuất/cắt cụt hoặc ảnh đa loài.

Đã lấy ngẫu nhiên 10 ảnh validation, hai ảnh mỗi lớp Lion/Tiger/Brown bear/Zebra/Elephant, các box được chọn có `IsDepiction=0` và `IsGroupOf=0`, ghép minh họa tại `results/dataset/openimages_source_check/sample_boxes.jpg`. Có một ảnh đồ chơi hổ vẫn gắn box Tiger dù `IsDepiction=0`: cờ này hữu ích nhưng không đủ làm sạch tự động.

Đã quét 3 triệu dòng đầu của train annotations, lấy tối đa 80 box/lớp cho 14 lớp, rồi tải thành công 1.084 ảnh train khác nhau (1120 box; không có lỗi tải/giải mã JPEG). Dữ liệu và manifest ở `data/openimages_train_candidates_20261125/`; script tải có thể chạy lại tại `src/wildtrack/openimages_download_train_pilot.py`. Xem 5 mẫu ngẫu nhiên mỗi lớp trong `data/openimages_train_candidates_20261125/quality_sample/`. Mẫu kiểm tra có đồ chơi hổ và vật trang trí/đồ chơi gắn nhãn hà mã; nhiều ảnh chụp trong sở thú. Do đó bộ này **chỉ đủ cho smoke test sau khi lọc thủ công**, chưa sạch để train/evaluate chính thức.

Các lớp Open Images (14 lớp tổng quát) cũng không tương ứng trực tiếp với 31 lớp camera-trap đang chọn trong `configs/dataset_selection.json` (ví dụ `Monkey` không đồng nghĩa `monkeyvervet`, và `Zebra` không phân biệt plains/mountain). Không đưa thẳng vào pipeline hiện tại. Nếu làm pilot classifier riêng, cần duyệt ảnh/box, cắt theo bbox, chia train/validation theo ImageID, và đánh giá cuối trên video/camera độc lập; 80 ảnh/lớp không đủ để kết luận độ chính xác thực tế. Manifest train hiện có ID/URL/hash nhưng chưa kèm thông tin tác giả/giấy phép từng ảnh; kiểm tra giấy phép và lưu ghi công trước khi phân phối hoặc dùng ngoài mục đích thử nghiệm. Ảnh Flickr/zoo cũng khác camera trap. Annotation theo dataset có giấy phép riêng; giấy phép ảnh cần kiểm tra theo từng ảnh.

Đã thêm `src/wildtrack/openimages_18_animals.py` để tạo bộ classifier từ các nhãn có box trong Open Images. Quét thử 30 lớp cho thấy 1.000 ảnh/lớp không đủ (ví dụ Turtle 109, Hedgehog 207, Brown bear 402 boxable image candidates sau bộ lọc); không ảnh nào được tải ở lượt quét thất bại đó. Chọn 18 lớp có đủ ít nhất 500 ứng viên theo split: Antelope, Camel, Cheetah, Crocodile, Deer, Dolphin, Elephant, Giraffe, Leopard, Lion, Lizard, Monkey, Penguin, Rabbit, Squirrel, Snake, Tiger, Whale. Mặc định lấy 500 ảnh/lớp và chia theo ImageID thành 350/75/75 train/validation/test. Script chỉ tải sau khi kiểm tra đủ quota; loại box `IsDepiction=1` và `IsGroupOf=1`, lưu ảnh gốc, crop theo bbox và manifest. Đây là split ngẫu nhiên nội bộ từ source train, không phải split validation/test chính thức. Open Images không có box class riêng cho Hyena hoặc Jaguar; nhãn có thể vẫn sai hoặc là đồ chơi, nên cần duyệt crop thủ công và kiểm tra license từng ảnh. 500 ảnh/lớp là pilot baseline; augmentation chỉ áp dụng cho train, không dùng để phóng to validation/test.

## WCS Camera Traps — ứng viên có thể tải từng ảnh

Nguồn: https://lila.science/datasets/wcscameratraps ; giấy phép CDLA Permissive. Tập đầy đủ có cả nhãn theo chuỗi lẫn theo ảnh nên không thể coi toàn bộ là nhãn từng frame. Nhà cung cấp cũng có file riêng chứa bounding box cùng nhãn lớp; để khảo sát đã tải `wcs_20220205_bboxes_with_classes.zip` về `data/metadata/` và đếm trực tiếp các annotation có bbox. Các con số bên dưới là số ảnh khác nhau có ít nhất một bbox của lớp; không phải số ảnh độc lập theo camera, cũng không chứng minh nguồn gốc nhãn của box hoặc tính đúng đắn từng nhãn:

| Lớp WCS | Số ảnh có bbox lớp | Số bbox |
| --- | ---: | ---: |
| loxodonta africana (voi châu Phi) | 4.757 | 7.559 |
| equus quagga (ngựa vằn đồng bằng) | 9.072 | 15.752 |
| panthera leo (sư tử) | 150 | 169 |
| panthera tigris (hổ) | 191 | 195 |
| ursus thibetanus (gấu ngựa châu Á) | 7 | 7 |

Tất cả bbox của các lớp trên trong file có trường `sequence_level_annotation: false`; cần kiểm tra thêm cách sinh nhãn và xem mẫu trước khi khẳng định nhãn loài được người xác nhận riêng cho từng box. Đếm trên toàn bộ tập, chưa tính riêng train/validation/test hoặc loại ảnh thiếu. Không suy ra bộ có gấu nâu từ lớp gấu ngựa. Nguồn có recommended splits và ảnh tải theo URL, không cần tải cả dataset. Cần giữ nguyên camera/sequence khi chia, tránh trùng lặp và dò lại taxonomy. Sư tử/hổ/gấu có ít ảnh trong phần bbox, không nên tự cân bằng bằng cách nhân bản ảnh.

## SA-FARI — video có annotation theo đối tượng và frame

Nguồn: https://huggingface.co/datasets/facebook/SA-FARI và https://www.conservationxlabs.com/sa-fari . Nhà phát hành mô tả nhãn loài, bbox/mask theo đối tượng trên video camera trap, 99 nhóm loài tổng cộng. Video và ảnh JPEG 6fps có trong cloud, annotation trên Hugging Face; trang annotation yêu cầu thông tin và chấp nhận điều khoản. Dataset card ghi CC-BY-NC 4.0. Cần kiểm tra quyền truy cập, số video train theo lớp thực tế, giấy phép và kích thước trước khi chọn; một số lớp chỉ xuất hiện ở test. Các frame gần nhau thuộc một video phải ở cùng split. Dataset chưa được tải hay kiểm tra số ví dụ theo loài.

## iNaturalist Licensed Observation Images

Nguồn: https://registry.opendata.aws/inaturalist-open-data/ ; quan sát và ảnh có nhãn loài cộng đồng, có giấy phép riêng từng ảnh. Có thể bổ sung các loài phổ biến nhưng ảnh chụp thông thường có phân bố khác camera trap, không mặc định có bounding box theo từng cá thể, và nhãn cộng đồng không bảo đảm hoàn hảo. Cần kiểm tra giấy phép/ghi công từng ảnh và tránh ảnh cùng một quan sát xuất hiện ở nhiều split.

Với iNaturalist 2021 (https://github.com/visipedia/inat_comp/tree/master/2021), bộ mini có 50 ảnh train và 10 ảnh validation mỗi loài trên 10.000 loài tổng cộng, trong đó chỉ 246 loài thuộc nhóm Mammals. Đã kiểm tra danh sách category từ metadata validation: có sư tử, gấu nâu, voi châu Phi, ngựa vằn đồng bằng, hươu cao cổ, hà mã, trâu châu Phi và báo săn; không có `Panthera tigris` trong danh sách đó. Metadata là nhãn theo ảnh, không kèm khung từng con. Tar train mini được công bố 42 GB, train đầy đủ 224 GB; không giả định có thể lấy riêng ảnh từng loài nhanh từ tar gzip. Cần kiểm tra giấy phép của từng ảnh và tập train, không ghép train mini với train đầy đủ như hai tập độc lập vì chúng trùng nhau.

## Không chọn vội theo tên dataset

iWildCam 2022 có thông tin gán lớp theo từng image nhưng dựa trên WCS, nguồn WCS cảnh báo một phần nhãn xuất phát từ chuỗi; thông tin image-level trong file không đủ chứng minh từng frame đã được kiểm tra. Bộ African Wildlife của Ultralytics có 1.504 ảnh, bbox cho bốn lớp trâu/voi/tê giác/ngựa vằn nhưng trang nguồn ghi không có giấy phép xác định, nên cần làm rõ quyền sử dụng trước khi dùng. Chưa có cơ sở coi một nguồn bất kỳ là 100% sạch.
