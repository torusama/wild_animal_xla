# Open Images 18 class: kiểm tra dữ liệu ngày 26/11/2026

Bộ ứng viên tại `data/openimages_18_candidate_normalized_20261126` chưa được review đầy đủ và **chưa sẵn sàng train chính thức**. Dữ liệu gốc tại `data/openimages_18_animals_v7` được giữ nguyên.

- Chuẩn hóa crop thành RGB/JPEG quality 95, giữ tỷ lệ, cạnh dài tối đa 512 px. Kiểm tra giải mã ảnh; loại crop có cạnh nhỏ hơn 32 px. Không nhân bản ảnh.
- 443 cặp box khác class trên cùng ảnh gốc có IoU >= 0,8; tạm loại cả hai crop khỏi ứng viên, không tự quyết nhãn. `conflicts.csv` và `inventory.csv` ghi lại chi tiết. Các cặp này không nhất thiết đều là nhãn sai: có thể có quan hệ phân cấp nhãn.
- Sau các bước lọc và cách ly, còn 8.066 crop ứng viên: 5.657 train, 1.197 validation, 1.212 test. Class còn ít nhất có 169 train, 33 validation và 36 test. Đây không phải bộ cân bằng.
- Kiểm tra dHash khoảng cách <= 2 trên crop chuẩn hóa tìm được 3 cặp rất giống nhau giữa các split. Đã xem cặp ảnh và cách ly ít nhất một ảnh trong mỗi cặp; hai ảnh chim cánh cụt có lớp chữ được cách ly cả hai. `near_duplicate_candidates.csv` lưu kết quả **trước** cách ly. Phương pháp này không phát hiện mọi ảnh gần trùng.
- Codex xem mẫu 72 ảnh validation, 4/class, chọn ngẫu nhiên từ các crop còn lại sau lọc box tranh chấp. Mẫu và ghi chú trong `results/dataset/openimages_validation_sample_20261126`. Một số ảnh là hình vẽ, thú bông hoặc mờ; không coi những ảnh không có ghi chú là đã được chấp nhận.
- `visual_rejections.csv` ghi 8 crop do Codex xem và cách ly: ảnh vẽ, thú bông, ảnh mờ hoặc crop gần trùng giữa các split. Đây là review AI, không phải xác nhận độc lập của chuyên gia. Ảnh đã cách ly nằm trong `quarantine/`, không ở các folder `images/` ứng viên.
- Không trùng ImageID, hash ảnh gốc theo manifest hay hash crop chuẩn hóa chính xác giữa các split. Điều này không chứng minh các ảnh khác là độc lập theo bối cảnh hoặc tác giả.

Trước train chính thức: xác định taxonomy và xử lý các cặp box chồng lấn; review nhãn, nhất là validation và test; quyết định quota sau review; kiểm tra nguồn/giấy phép từng ảnh trước phân phối; và có tập đánh giá ảnh toàn cảnh hoặc video độc lập. Những ảnh chưa được xem vẫn là nhãn nguồn chưa xác nhận. Không tạo `final_manifest.csv`, không công bố metrics chính thức và không đưa test vào chọn model khi các điều kiện này chưa hoàn tất.
