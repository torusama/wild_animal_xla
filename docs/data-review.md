# Dataset: kiểm tra và review

Ảnh tải thành công nằm trong `data/staging/`. Chúng đã được chuyển sang RGB, giữ tỉ lệ, resize cạnh dài tối đa 512 px và lưu JPEG chất lượng 90. Đây là **ảnh ứng viên**, chưa phải ground truth đã xác nhận.

Chạy kiểm tra file bằng PowerShell tại `wild_animal_xla`:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m wildtrack.preprocess_audit
```

Kết quả trong `results/dataset/`: `preprocess_summary.json` (số lượng và trạng thái), `preprocess_counts.csv` (theo lớp/split), `file_issues.csv` (ảnh thiếu, lỗi, sai hash hay kích thước), `duplicate_candidates.csv` (các ảnh có hash/dHash trùng). `dedup_upper_bound.csv` chỉ là ước lượng từ hash, giả định mọi ảnh đều hợp lệ và được nhận; không phải số liệu sau review. `val_class_samples.jpg` là một ảnh mẫu mỗi lớp, không đại diện toàn bộ dataset.

Mở app `powershell -ExecutionPolicy Bypass -File .\run.ps1 app`, vào **Review dữ liệu**. Với từng ảnh, chọn Nhận nếu ảnh đúng nhãn, đủ rõ và chỉ chứa một loài; chọn Loại nếu không đạt. Ưu tiên val/test trước vì cần đánh giá đáng tin. Cần kiểm tra cả train trước khi finalize. Không lấy dự đoán model làm nhãn. `review.csv` lưu quyết định theo ID và hash ảnh.

Sau khi review đủ ảnh, chạy `powershell -ExecutionPolicy Bypass -File .\run.ps1 finalize`. Công cụ chỉ dùng ảnh đã Nhận, loại trùng hash, kiểm tra camera/sequence isolation và dừng nếu thiếu quota 800/100/100 mỗi lớp. Không tự giảm quota hoặc nhân bản ảnh. Nếu thiếu, xử lý theo giới hạn kế hoạch và báo rõ thay vì đổi split.

Các ảnh có ghi chú `Codex visual review` được AI xem từng ảnh qua contact sheet, không phải chuyên gia hay người review. Các quyết định này được lưu kèm ID/hash và reviewer trong `data/manifests/codex_visual_review.jsonl`; ảnh khó nhận dạng được để trống. Tập cuối cần ghi rõ nguồn review này và nên được người kiểm tra lại, đặc biệt trên validation/test và với các nhóm dễ nhầm lẫn.

Không chỉnh review cùng lúc một tiến trình khác đang tạo lại `review.csv`. Chỉ đánh giá test sau khi đã khóa dataset và checkpoint. Tải dataset đã finalize lên Drive và kiểm tra quyền truy cập khi chuẩn bị bài nộp; hiện chưa có backup.
