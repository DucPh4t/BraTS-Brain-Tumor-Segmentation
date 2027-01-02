# Hướng dẫn tra cứu cấu hình BraTS

## Exp041 · ResNet34 U-Net phân cấp

Đây là mô hình chủ lực của đồ án. Trên 39 ca kiểm thử BraTS 2020, mô hình đạt **Mean Dice 85,51%**, cao nhất trong các lượt huấn luyện độc lập đã báo cáo. Mean HD95 đạt **10,84 mm**.

| Thành phần | Thiết lập |
|---|---|
| Kiến trúc | ResNet34 khởi tạo từ ImageNet, bộ giải mã U-Net, ba đầu ra WT, TC, ET |
| Đầu vào | Một lát axial gồm bốn kênh FLAIR, T1, T1ce, T2 với kích thước 240 × 240 |
| Hàm mất mát | 0,5 Dice loss + 0,5 BCE + 0,1 loss phân cấp |
| Huấn luyện | AdamW (weight decay 10⁻⁵ theo mặc định của mã huấn luyện), tốc độ học 0,0001, không dùng lịch học, batch 16, seed 42 |
| Chọn checkpoint | 30 epoch theo cấu hình và lịch sử. Dice xác thực theo batch lát cắt cao nhất ở epoch 28 |
| Kiểm thử | Ngưỡng 0,5 cho ba vùng. Tắt TTA, hậu xử lý và cơ chế cứu ET |

Tệp cấu hình [exp041.yaml](../configs/exp041.yaml). Checkpoint đã đánh giá nằm trong `outputs/exp041/best_model.pth` nếu có bản kết quả cục bộ.

## Exp043 · Đối chứng BCE có trọng số

[exp043.yaml](../configs/exp043.yaml) giữ kiến trúc, Dice loss và loss phân cấp của Exp041. Trọng số BCE cho WT, TC và ET lần lượt là 1,0, 1,2 và 1,5. Mean Dice giảm từ **85,51% xuống 84,96%**, còn Mean HD95 giảm từ **10,84 xuống 7,42 mm**.

Ca 307 giải thích phần lớn mức giảm HD95. Exp041 dự đoán ET rỗng và nhận mức phạt 373,13 mm. Exp043 đạt 30,80 mm ở ca này, với Dice ET vẫn bằng 0 do hai mặt nạ rời nhau. Trung vị HD95 ET của cả hai cấu hình là 2,00 mm. Khi xét 38 ca còn lại, Mean HD95 ET tăng từ 12,60 lên 13,17 mm.

## Các đối chứng liên quan

- **Exp034 và Exp035.** Cặp hợp nhất chung–riêng với ba đầu ra giúp khảo sát loss phân cấp. Mean Dice tăng từ 83,10% lên 85,25% khi thêm loss. Sau hiệu chỉnh Holm, p = 0,101. Bảng 3.10 ghi nhận số voxel TC ngoài WT giảm từ 3.154 xuống 1.359, còn số voxel ET ngoài TC giảm từ 1.369 xuống 1.356.

## Ngữ cảnh đa lát

[Exp027](../configs/exp027.yaml) dùng ba lát, batch 8 và TTA, đạt Mean Dice 81,87%. [Exp044](../configs/exp044.yaml) dùng năm lát cho mỗi chuỗi, tổng cộng 20 kênh, với bộ thích ứng CNN–Mamba và ResNet34 U-Net phân cấp. Batch thực 4, tích lũy gradient 4 bước, batch hiệu dụng 16. Exp044 đạt Mean Dice 84,32% và Mean HD95 11,52 mm khi tắt TTA. Sự khác biệt về kiến trúc và huấn luyện khiến các đối chứng này chưa tách được tác động riêng của số lát.

Exp044 cần GPU NVIDIA có CUDA. Xem [cách cài đặt](../README.md#exp044-on-nvidia-gpus) và [hồ sơ kiểm chứng](EXP044.md).

## Chạy đánh giá

Sau khi cấu hình đường dẫn dữ liệu và chuẩn bị checkpoint tương ứng, chạy từ thư mục gốc.

```bash
python main.py --config configs/exp041.yaml --mode eval
python main.py --config configs/exp043.yaml --mode eval
python scripts/evaluate_brats2023.py --checkpoint outputs/exp041/best_model.pth --config configs/exp041.yaml --dataset_root "path/to/BraTS2023_GLI"
```

Checkpoint Exp041 đạt Mean Dice 86,68% và Mean HD95 10,54 mm trên 1.251 ca BraTS 2023 GLI có nhãn khi đánh giá trực tiếp. Tính độc lập ở cấp bệnh nhân giữa hai tập còn cần xác nhận.

Xem [bảng đối chứng của 44 cấu hình](ABLATION_SUMMARY.md) và [phân tích kết quả](comprehensive_report.md).
