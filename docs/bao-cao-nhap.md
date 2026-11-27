# WildTrack AI — bản nháp nội dung báo cáo

Đây là bản nháp kỹ thuật, chưa phải báo cáo nộp bài. Các mục thực nghiệm, hình minh họa, video và đường dẫn backup cần bổ sung từ kết quả thật sau khi hoàn tất.

## Bài toán và dữ liệu

Ứng dụng phân loại một nhãn đại diện cho ảnh hoặc frame camera bẫy, gồm 30 nhóm động vật và một lớp background. Nếu một frame có nhiều loài, đầu ra chỉ là một nhãn, không biểu thị số lượng hoặc vị trí cá thể.

Dữ liệu nguồn là Snapshot Safari 2024 Expansion; thông tin nguồn và điều kiện sử dụng được lưu trong `docs/dataset_sources/`. Kế hoạch đã tải 46.500 ảnh ứng viên. Chia tập theo camera và sequence để hạn chế các ảnh có cùng bối cảnh xuất hiện ở nhiều tập; đối chiếu SHA-256 và dHash để loại trùng trong tập pilot. dHash không bảo đảm phát hiện mọi cặp ảnh gần giống.

Pilot dùng 24.800 ảnh train và 3.100 ảnh validation với nhãn yếu theo sequence. Điểm MegaDetector có sẵn từ LILA được dùng để hỗ trợ chọn ảnh train; điểm presence không xác nhận đúng loài. Validation pilot không được lọc theo detector, và toàn bộ test được giữ ngoài job train. Mẫu review cố định gồm 620 ảnh validation và 620 ảnh test, chọn trước theo 20 ảnh/lớp/tập. Mẫu này còn đang review; cần ghi số ảnh chấp nhận, loại, cách review và tỷ lệ theo lớp trước khi diễn giải kết quả.

## Kiến trúc và huấn luyện

Ảnh được chuyển về RGB, letterbox về 224×224, chuẩn hóa theo ImageNet rồi đưa vào ResNet-18 pretrained; lớp fully connected cuối được thay bằng đầu ra 31 lớp. Khi train có random horizontal flip và color jitter. Cross-entropy tính trên logits, AdamW cập nhật backbone với learning rate 10⁻⁴ và lớp cuối với 10⁻³. Checkpoint được chọn theo macro-F1 validation; mỗi epoch duyệt toàn bộ 24.800 ảnh train đã chọn.

Ứng dụng xử lý ảnh bằng OpenCV và có thể chạy phân loại trên ảnh gốc, ảnh đã xử lý, hoặc cả hai. Video được xử lý theo frame và có thể tổng hợp dự đoán theo khoảng thời gian. Các ảnh trước/sau phải dùng cùng checkpoint và cùng thời điểm khi so sánh.

## Binary Lab 02 và multi-class Lab 03

Binary classification thường dùng một logit, sigmoid và binary cross-entropy. Multi-class single-label dùng 31 logits, softmax và cross-entropy, với tổng xác suất bằng 1. Với các loss này, đạo hàm theo logit có dạng dự đoán trừ nhãn tương ứng: sigmoid(z) − y ở binary và pₖ − yₖ ở multi-class. Gradient tiếp tục lan truyền qua mạng để cập nhật tham số. ResNet-18 có residual connections hỗ trợ lan truyền tín hiệu qua nhiều lớp; sự khác biệt về kiến trúc, dataset và cách chia tập khiến không thể quy toàn bộ chênh lệch kết quả cho số lớp.

## Thực nghiệm cần hoàn tất

1. Lượt pilot đầu dừng ở epoch 13; macro-F1 validation nhãn yếu tốt nhất 0,682870 tại epoch 8. Lượt chạy lại từ ImageNet hoàn tất 50 epoch, tốt nhất 0,691889 tại epoch 31. Đây không phải accuracy và không phải kết quả test. Validation loss tăng từ 1,124 ở epoch 3 lên 1,960 ở epoch 31, gợi ý quá khớp; cần đánh giá độc lập trước khi kết luận chất lượng.
2. Chọn và khóa checkpoint dựa trên validation. Review mẫu test cố định, báo tỷ lệ loại theo lớp, rồi tính accuracy, precision/recall/F1 và confusion matrix trên tập được xác nhận; mô tả ảnh bị loại và khả năng sai lệch chọn mẫu. Mỗi lớp chỉ có tối đa 20 ảnh mẫu trước khi loại, nên kết quả từng lớp có độ bất định lớn.
3. Chọn cấu hình filter trên validation, khóa cấu hình rồi so sánh ảnh gốc/ảnh xử lý trên cùng test IDs: accuracy, macro-F1, tỷ lệ thay đổi dự đoán và thời gian. Không dùng test để chọn filter.
4. Bổ sung kết quả đo Lab 02, số tham số/độ phức tạp và latency trong điều kiện đo đã ghi; ảnh chụp ứng dụng, video demo public, backup dữ liệu và tài liệu nguồn/giấy phép. Không điền số giả vào các mục còn thiếu.

## Giới hạn

Nhãn theo sequence có thể sai cho từng frame; detector có thể bỏ sót hoặc báo nhầm, không xác nhận loài. Cân bằng số ảnh theo lớp trong pilot không phản ánh tần suất thực tế. Camera và bối cảnh mới có thể gây domain shift; confidence không tương đương accuracy, và ứng dụng không phát hiện đầy đủ mọi loài trong ảnh.
