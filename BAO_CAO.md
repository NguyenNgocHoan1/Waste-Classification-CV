# Phân loại rác thải bằng CNN và MobileNetV2
**Nguyễn Ngọc Hoàn · Đồ án Computer Vision · 29/12/2026**

## Tóm tắt

Với 1.765 ảnh huấn luyện, đặc trưng học từ ImageNet giúp phân biệt vật liệu tốt hơn bao nhiêu so với CNN tự xây dựng? Trên cùng 378 ảnh validation, MobileNetV2 tinh chỉnh dự đoán đúng nhiều hơn CNN cơ sở 55 ảnh. Khi chốt mô hình và kiểm tra trên tập test độc lập theo nhóm ảnh, kết quả là **329/378 ảnh đúng, Accuracy 87,04% và Macro F1 0,8409**. Thử thêm 15 ảnh TACO cho thấy mô hình còn gặp khó khăn khi vật thể nằm trong khung cảnh tự nhiên.

## 1. Dữ liệu và thiết kế thí nghiệm

Mỗi ảnh nhận một nhãn. Sáu lớp gồm năm nhóm vật liệu và một lớp rác khác. Quan sát biểu đồ cường độ, histogram RGB và ảnh mẫu trong [notebook khảo sát](01_TrashNet_EDA.ipynb) cho thấy nhiều ảnh có nền sáng. Vì nền có thể chiếm phần lớn khung hình, giá trị trung bình kênh màu không đủ để kết luận vật liệu.

Trong 2.527 ảnh TrashNet có ba cặp trùng pixel nhưng khác nhãn (glass115–metal91, glass176–plastic152, glass389–plastic332). Cả sáu tệp được giữ riêng vì chưa đủ thông tin để đổi nhãn. Với 2.521 ảnh còn lại, nối hai ảnh khi khoảng cách Hamming dHash ≤ 5 hoặc pHash ≤ 6. Các thành phần liên thông tạo thành 2.310 nhóm. Giữ mỗi nhóm trong một tập giúp hạn chế rò rỉ. Phương pháp này vẫn có thể ghép nhầm hoặc bỏ sót cùng một vật chụp ở góc khác.

| Lớp | Train | Validation | Test | Cách ly |
|---|---:|---:|---:|---:|
| Bìa carton | 282 | 61 | 60 | 0 |
| Thủy tinh | 349 | 74 | 75 | 3 |
| Kim loại | 286 | 62 | 61 | 1 |
| Giấy | 416 | 89 | 89 | 0 |
| Nhựa | 336 | 72 | 72 | 2 |
| Rác khác | 96 | 20 | 21 | 0 |
| **Tổng** | **1.765** | **378** | **378** | **6** |

Giấy có số mẫu train gấp 4,33 lần rác khác. Vì vậy, chọn epoch bằng Macro F1, trung bình F1 của sáu lớp với trọng số ngang nhau. Giữ phân phối tự nhiên khi đánh giá. Tệp [chia tập](trashnet_splits.csv) lưu nhóm, nhãn và SHA-256. Trước khi suy luận, kiểm tra danh sách chia tập, tính tách biệt giữa các nhóm và mã băm của từng ảnh test.

## 2. Huấn luyện và chọn mô hình

CNN sử dụng ba khối tích chập 32, 64 và 128 kênh với BatchNorm, ReLU và MaxPool. Global Average Pooling, Dropout 0,3 và tầng tuyến tính chuyển đặc trưng thành sáu điểm đầu ra. Hai lần chạy dùng cùng khởi tạo và thứ tự mẫu để khảo sát tác động của tăng cường ảnh.

MobileNetV2 dùng trọng số IMAGENET1K_V2. Khi đánh giá, đổi ảnh sang RGB, đưa cạnh ngắn về 232 px, cắt giữa 224 × 224 và chuẩn hóa theo ImageNet. Chỉ tăng cường ảnh train. Để tiết kiệm thời gian CPU, lưu đặc trưng phần mạng đóng băng cho ảnh gốc và hai phiên bản biến đổi rồi chọn một phiên bản mỗi epoch.

Giai đoạn đầu dùng Adam với tốc độ học 0,001 cho tầng 1.280 → 6. Sau đó nạp checkpoint tốt nhất, mở khối cuối với tốc độ học 0,00003 và giảm tốc độ học tầng phân loại còn 0,0001. Giữ cố định thống kê chạy của BatchNorm. Hai giai đoạn dùng cross-entropy, batch 32 và dừng sớm theo validation.

Kết quả với seed 42 trên 378 ảnh validation, với cùng danh sách ảnh ở mục 9.

| Mô hình | Epoch chọn / đã chạy | Đúng | Accuracy | Macro-F1 | Loss |
|---|---:|---:|---:|---:|---:|
| CNN cơ sở | 17 / 20 | 279 | 73,81% | 0,73091 | 0,74015 |
| CNN tăng cường | 10 / 15 | 254 | 67,20% | 0,64483 | 0,89684 |
| MobileNetV2 chỉ học tầng phân loại | 12 / 17 | 332 | 87,83% | 0,85395 | 0,40531 |
| MobileNetV2 tinh chỉnh khối cuối | 10 / 12 | 334 | 88,36% | 0,85969 | 0,35802 |


Tinh chỉnh sửa được 6 dự đoán sai nhưng làm sai thêm 4 ảnh. Chọn epoch 10 của giai đoạn hai theo Macro F1. Chênh lệch hai ảnh với mô hình chỉ học tầng phân loại còn nhỏ và mới đo ở một seed. Mức giảm ở CNN tăng cường chỉ phản ánh cấu hình đã thử.

![Diễn biến huấn luyện MobileNetV2](mobile_curves.png)

## 3. Kết quả test

Precision là tỷ lệ đúng trong các ảnh được gán vào một lớp. Recall là tỷ lệ tìm đúng trong các ảnh thật của lớp đó. F1 là trung bình điều hòa của hai tỷ lệ. Cột đúng/tổng dùng số ảnh thật làm mẫu số.

| Lớp | Đúng/tổng | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Bìa carton | 53/60 | 1,0000 | 0,8833 | 0,9381 |
| Thủy tinh | 61/75 | 0,8841 | 0,8133 | 0,8472 |
| Kim loại | 56/61 | 0,8000 | 0,9180 | 0,8550 |
| Giấy | 84/89 | 0,9130 | 0,9438 | 0,9282 |
| Nhựa | 63/72 | 0,8182 | 0,8750 | 0,8456 |
| Rác khác | 12/21 | 0,7059 | 0,5714 | 0,6316 |
| **Macro** | — | **0,8535** | **0,8342** | **0,8409** |

![Hàng là nhãn thật, cột là dự đoán](test_matrix.png)

Trong 49 lỗi, nhầm thủy tinh thành nhựa xuất hiện nhiều nhất (9 ảnh). Chiều ngược lại có 4 ảnh. Hình dáng chai và độ trong có thể là dấu hiệu gây nhầm, cần kiểm tra thêm mới xác định được nguyên nhân.

- **Bìa carton và giấy.** Cả 53 dự đoán carton đều đúng, nhưng 7 ảnh carton bị bỏ sót, trong đó 4 ảnh sang giấy. Giấy có recall cao nhất, đúng 84/89.
- **Kim loại và nhựa.** Mô hình nhận ra 56/61 ảnh kim loại nhưng có 14 ảnh lớp khác bị gọi là kim loại. Trong 77 dự đoán nhựa có 63 ảnh đúng. Nhầm với thủy tinh chiếm 9/14 báo nhầm của nhựa.
- **Rác khác.** Chín ảnh bị bỏ sót gồm 4 sang giấy, 3 sang kim loại và 2 sang nhựa. Một ảnh đã tương đương 4,76 điểm phần trăm recall ở lớp này. F1 có trọng số toàn tập (0,8697) cao hơn Macro F1 (0,8409) do lớp ít mẫu có kết quả thấp.

## 4. Thử nghiệm ảnh ngoài TrashNet

Dùng [chú thích TACO](https://github.com/pedropro/TACO/blob/master/data/annotations.json), xét ảnh có đúng một đối tượng được chú thích theo ID tăng dần. Lấy ba ảnh tải được đầu tiên mỗi loại, không chọn theo kết quả. So sánh đầu vào toàn ảnh và vùng cắt sát khung chuẩn, cùng quy trình tiền xử lý. Khung có sẵn chỉ phục vụ đối chứng.

| Vật thể | Ánh xạ | ID | Toàn ảnh đúng | Cắt đúng |
|---|---|---|---:|---:|
| Chai thủy tinh | glass | 0, 37, 39 | 1/3 | 1/3 |
| Lon nước | metal | 4, 18, 29 | 2/3 | 2/3 |
| Chai nhựa trong | plastic | 8, 36, 101 | 1/3 | 0/3 |
| Giấy thường | paper | 120, 742, 913 | 0/3 | 0/3 |
| Carton sóng | cardboard | 131, 947, 1104 | 1/3 | 2/3 |
| **Tổng** | | | **5/15** | **5/15** |

Ở [ảnh 29](https://img.tacodataset.org/thumb/33978206868_640.jpg), vùng cắt giúp sửa nhãn thủy tinh thành kim loại. Ảnh 947 cũng được sửa, nhưng ảnh 8 và 18 chuyển từ đúng sang sai. Chưa thấy lợi ích tổng thể của cắt sát. Mẫu nhỏ, thiếu lớp rác khác và chỉ đại diện một số kiểu vật thể. Không dùng 33,33% để ước lượng hiệu năng chung ngoài thực tế. Xem [nguồn từng ảnh và dự đoán](taco.csv).

## 5. Demo và kết luận

[Ứng dụng Gradio](app.py) nhận ảnh tải lên hoặc webcam, hiển thị ba điểm softmax cao nhất. Kiểm thử qua API cục bộ với cardboard102.jpg trả về giấy 78,41% và bìa carton 21,42%. Nhãn đứng đầu khớp với suy luận trực tiếp nhưng sai so với nhãn thật. Điểm cao vẫn có thể đi kèm sai sót.

Học chuyển giao giúp tăng 14,55 điểm phần trăm Accuracy trên validation so với CNN cơ sở. Khả năng phân loại trên nền phức tạp còn hạn chế. Ưu tiên thu thập ảnh ở nhiều điều kiện sáng và nền, bổ sung rác khác và kiểm tra nhầm lẫn thủy tinh–nhựa. Nếu phát triển sang phát hiện nhiều vật, cần dữ liệu có khung và một tập đánh giá mới. Không dùng các lỗi test vừa quan sát để tiếp tục chọn tham số trên chính tập này.

## Tài liệu và dữ liệu tái lập

1. Thung và Yang, [TrashNet và báo cáo phân loại rác](https://github.com/garythung/trashnet).
2. Sandler và cộng sự, [MobileNetV2, Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381), CVPR 2018.
3. Proença và Simões, [TACO – Trash Annotations in Context](https://github.com/pedropro/TACO).
4. [Notebook đánh giá](02_Evaluation.ipynb) · [Dự đoán từng ảnh](predictions.csv) · [So sánh validation](four_models_validation.csv) · [Cách chạy](README.md).
