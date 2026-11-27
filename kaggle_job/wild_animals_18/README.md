# Wild Animals 18

Job dự kiến chạy ResNet-18 khởi tạo từ ImageNet trong 30 epoch, chọn checkpoint theo macro-F1 trên validation. Tập train dùng lấy mẫu theo nghịch đảo số lượng ảnh mỗi class, lật ngang và thay đổi sáng/tương phản nhẹ. Validation không dùng augmentation hay lấy mẫu cân bằng. Tập test không được đưa vào job.

Không dùng trực tiếp bộ ứng viên chưa review. Công cụ `kaggle_job/prepare_openimages_reviewed.py` mặc định yêu cầu quyết định accept/reject cho từng crop ứng viên train/validation. Có thể thêm `--allow-unreviewed-excluded` để tạo pilot chỉ từ những crop được xem và nhận; ảnh chưa review được loại khỏi gói, không giả thành ảnh reject. Mỗi quyết định phải khớp `ImageID`, `class_name` và `normalized_sha256` hiện tại. Phải có nguồn, tác giả và giấy phép cho từng ảnh được nhận; nguồn review được lưu trong manifest.

Sau khi có các file review và attribution, tạo gói mới bằng:

```powershell
.\.venv\Scripts\python.exe kaggle_job\prepare_openimages_reviewed.py `
  --dataset data\openimages_18_candidate_normalized_20261126 `
  --reviews <review.csv> --attribution <attribution.csv> --output <thu-muc-moi>
```

`review.csv` có cột `ImageID,class_name,normalized_sha256,decision,reviewer`; `decision` là `accept` hoặc `reject`. `attribution.csv` có cột `ImageID,license,author,source_url`. Cần tự kiểm tra thông tin giấy phép và quyền sử dụng: việc có đủ cột không tự chứng minh quyền sử dụng. Duyệt ảnh và ghi reviewer đúng thực tế; không tạo quyết định giả để vượt bước kiểm tra.

Script job kiểm tra lại mapping, quyết định review, attribution, file/hash và tách biệt train/validation. Nếu hợp lệ, job dùng `--epochs 30 --patience 30 --balanced-sampling`, không tự evaluate test. Do input là ảnh crop, cần đánh giá riêng trên ảnh toàn cảnh/video trước khi kết luận khả năng app hoạt động thực tế.
