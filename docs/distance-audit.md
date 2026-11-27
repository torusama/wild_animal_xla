# Khảo sát ảnh có con vật nhỏ hoặc nhiều con — validation

Khảo sát nhỏ để chẩn đoán, không phải kết quả test chính thức. Chọn 96 ảnh từ mẫu review validation đã khóa, không thuộc train hoặc validation dùng chọn epoch. Hai lần lấy mẫu có seed, 4 ảnh mỗi lớp được chọn/lần; chọn 12 lớp mỗi lần và không trùng ID. Mỗi ảnh được kiểm tra SHA-256. Không đọc ảnh test. Codex xem contact sheet trước khi tính dự đoán và chọn 15 ví dụ nhìn thấy con vật tương đối nhỏ/xa, nhiều con hoặc nhiều loài; nhận xét bằng mắt của AI, chưa được người hoặc chuyên gia xác minh. Đây không phải mẫu ngẫu nhiên đại diện cho livestream, không có bounding box, nhãn khoảng cách hay số lượng đã xác minh.

Mẫu, contact sheets, nhận xét trước dự đoán và kết quả nằm trong `results/validation_visual_audit_20261125/`. Thời gian và thông số lấy mẫu có trong `sample_selection.csv`, `sample_selection_extra.csv`, `blind_review.json`, `exploratory_predictions.json`, `exploratory_horizontal_flip.json`. Bản sao nhận xét trước dự đoán kèm ID và hash ở `docs/validation-distance-review-20261125.json`. Nội dung `review.csv` và nhãn huấn luyện không bị sửa.

Đánh giá ở mức nhóm quan sát được: ngựa vằn gộp hai lớp; linh dương tính nhóm rộng vì không thể xác nhận loài chính xác trên mọi ảnh; voi/lợn bướu/đà điểu theo nhóm rõ, linh dương đầu bò chỉ có một lớp liên quan trong model. Ảnh #61 có cả trâu và lợn bướu nên không tính đúng/sai cho bài toán một nhãn. Do cách chọn và gộp nhãn, đây là minh họa định tính, không phải accuracy hay macro-F1:

| Ví dụ | Mô tả quan sát | Model 224 | Model 384 |
|---|---|---|---|
| #7 | Ngựa vằn nhỏ trong ảnh đêm | zebramountain | zebramountain |
| #11 | Ba con voi, ảnh có vùng nhiễu màu | elephant | buffalo (80,6%) |
| #26 | Một con linh dương đầu bò tương đối nhỏ | wildebeestblue | wildebeestblue |
| #38 | Hai con lợn bướu | warthog | warthog |
| #61 | Trâu và lợn bướu cùng ảnh; không có nhãn đúng duy nhất | oryx | wildebeestblue |
| #70 | Nhiều con linh dương đầu bò | warthog | wildebeestblue |
| #74 | Nhiều linh dương xa; chưa xác nhận loài | warthog | impala |
| #90 | Nhiều linh dương; chưa xác nhận loài | gazellegrants | gazellegrants |

Trên 14 ví dụ đơn loài dùng so khớp nhóm, model 224 khớp nhóm 12/14, model 384 13/14. Riêng các linh dương được tính theo nhóm rộng nên con số đó không chứng minh dự đoán đúng loài. So với nhãn yếu gốc, 224 khớp 11/14 và 384 khớp 12/14; nhãn yếu không được xem là ground truth. Ví dụ #11 cho thấy 384 có thể sai với điểm softmax cao; 80,6% không được diễn giải thành xác suất đúng đã hiệu chuẩn.

Đã thử trung bình softmax của ảnh gốc và ảnh lật ngang bằng cùng model 384 trên 15 ví dụ: 13/14 khớp nhóm (không thay đổi), #11 vẫn dự đoán buffalo. Thời gian suy luận cộng trung bình trong lượt chạy CPU cục bộ khoảng 371 ms cho hai lượt, so với khoảng 197 ms cho một lượt 384 được đo riêng; đo sơ bộ 15 ảnh, chưa phải benchmark chuẩn. Không bật phương án này trong app khi chưa có bằng chứng đủ.

Thử tiếp sau khi đã xem kết quả baseline: kết hợp 50% xác suất toàn ảnh với 12,5% từ mỗi một trong bốn vùng cố định chồng lấn (mỗi vùng chiếm 75% chiều rộng và 75% chiều cao). Không dùng detector. Trên cùng 15 ví dụ, kết quả vẫn 13/14 khớp nhóm; #11 vẫn là buffalo, ảnh đa loài #61 vẫn là wildebeestblue. Tổng thời gian suy luận trung bình khoảng 942 ms/ảnh trên cùng máy, gồm 5 lượt model; con số chỉ là đo sơ bộ. Vì mẫu nhỏ đã được xem trước, không thể suy rộng; chưa tích hợp vào app.

Job private `vtan2405/wildtrack-flip-693388ab86` đã hoàn tất so sánh baseline và flip-averaging trên toàn bộ 3.100 ảnh validation nhãn yếu đã dùng trước đây. Macro-F1 tăng từ 0,7892 lên 0,7994; so với nhãn yếu, 83 ảnh chuyển từ sai sang đúng và 51 ảnh chuyển từ đúng sang sai. F1 của voi tăng từ 0,8290 lên 0,8394, ngựa vằn đồng bằng từ 0,8677 lên 0,8901; linh dương Thomson giảm từ 0,8021 xuống 0,7725. Kết quả và dự đoán theo ảnh nằm trong `results/kaggle_flip_693388ab86/wildtrack-flip-validation/`. Đây không phải accuracy trên test độc lập; tập validation đã được dùng nhiều lần chọn model và không có nhãn xác minh riêng cho con ở xa. Flip cần thêm một lượt suy luận, chưa chứng minh cải thiện nhóm ảnh này và chưa bật trong app.

Hướng tiếp theo: bổ sung nhãn đã xác minh cho ảnh có con nhỏ/xa và cảnh nhiều loài, đo riêng theo kích thước/điều kiện; đánh giá độc lập trên nguồn livestream khác. Bài hiện dùng classifier một nhãn toàn cảnh; để xác định nhiều loài hoặc từng cá thể cần bài toán đa nhãn hoặc detector theo scope được duyệt, không thể lấy kết quả một nhãn hiện tại làm bằng chứng đã nhận diện cả đàn.
