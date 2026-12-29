# Waste-Classification-CV

Đồ án Computer Vision · Nguyễn Ngọc Hoàn · Phân loại một vật trong ảnh thành bìa carton, thủy tinh, kim loại, giấy, nhựa hoặc rác khác.

[Notebook Colab](https://colab.research.google.com/drive/1usv1zdAESQ30rx9HX9UuBsdLtnTikkyV) · [Báo cáo và phân tích lỗi](BAO_CAO.md) · [Dự đoán test](predictions.csv) · [Thử nghiệm TACO](taco.csv)

**MobileNetV2 tinh chỉnh** đạt 329/378 ảnh đúng (87,04%) và Macro F1 0,8409 trên test TrashNet. Trên 15 ảnh TACO chỉ có 5 ảnh nguyên khung đúng. Demo phù hợp nhất với một vật ở giữa ảnh trên nền đơn giản.

![Ma trận nhầm lẫn trên tập test](test_matrix.png)

## Chạy demo trên máy cá nhân

Dùng Python 3.11 hoặc 3.12. Sau khi tải kho về và mở terminal tại thư mục dự án, chạy các lệnh sau.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Trên Windows PowerShell, thay dòng kích hoạt bằng `.venv\Scripts\Activate.ps1`. Mở địa chỉ cục bộ do Gradio in ra, chọn ảnh hoặc webcam rồi bấm **Phân loại**. Dùng Ctrl+C để dừng. Trọng số nằm cạnh app.py, không cần tải ImageNet hay huấn luyện lại.

## Tái lập thí nghiệm

- Mở [01_TrashNet_EDA.ipynb](01_TrashNet_EDA.ipynb) để xem EDA, chia tập và huấn luyện. Colab ở đầu trang có cả phần đánh giá và demo từ mục 24.
- Để chỉ chạy đánh giá, mở [02_Evaluation.ipynb](02_Evaluation.ipynb) trên Colab, tải ba tệp mobilenetv2_trashnet.pt, mobile_config.json và trashnet_splits.csv vào bộ nhớ phiên rồi chạy tuần tự. Cần Internet để lấy TrashNet và TACO. Nếu tải ảnh TACO thất bại, đối chiếu ID đã lưu trong taco.csv trước khi so sánh.
- Mỗi dòng predictions.csv có nhãn thật, nhãn dự đoán và sáu điểm softmax. Giữ nguyên test khi đối chiếu, dùng validation nếu thay đổi mô hình.

## Dữ liệu và phạm vi

[TrashNet](https://github.com/garythung/trashnet) · [TACO](https://github.com/pedropro/TACO) · [MobileNetV2](https://arxiv.org/abs/1801.04381). Kho lưu nhãn và liên kết TACO để đối chiếu. Mô hình không đếm vật, không tự tạo khung và chưa được kiểm định để hướng dẫn xử lý chất thải nguy hiểm.
