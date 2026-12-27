# Tổng hợp kết quả đánh giá BraTS

Đồ án xây dựng mô hình phân đoạn ba vùng WT, TC và ET từ bốn chuỗi MRI. **ResNet34 U-Net phân cấp (Exp041)** là mô hình chủ lực. **Exp043** là đối chứng BCE có trọng số. Xem [bảng kết quả của 43 cấu hình](ABLATION_SUMMARY.md) và [hướng dẫn tra cứu thiết lập](best_configurations.md).

## 1. Thiết lập và kết quả mô hình chủ lực

Cách chia phân tầng BraTS 2020 theo bệnh nhân dùng 294 ca huấn luyện, 36 ca xác thực và 39 ca kiểm thử. Mô hình 2D nhận lát axial gồm FLAIR, T1, T1ce và T2, dùng encoder ResNet34, decoder U-Net và ba đầu ra WT, TC, ET. Hàm mất mát gồm Dice, BCE và loss phân cấp. Huấn luyện với AdamW (weight decay 10⁻⁵ theo mặc định của mã huấn luyện), batch 16, tốc độ học 0,0001 trong 30 epoch. Dice xác thực theo batch lát cắt cao nhất ở epoch 28.

Dự đoán theo lát được ghép thành thể tích để tính Dice và HD95. Exp041 dùng ngưỡng 0,5 cho ba vùng. TTA, hậu xử lý và cơ chế cứu ET được tắt ở lượt đánh giá này.

| Vùng | Dice trung bình | Độ lệch chuẩn (đpt) | Trung vị Dice | HD95 trung bình |
| --- | --- | --- | --- | --- |
| WT | 90,81% | ±5,79 | 93,33% | 6,20 mm |
| TC | 86,42% | ±12,45 | 91,87% | 4,49 mm |
| ET | 79,29% | ±21,25 | 85,76% | 21,84 mm |
| Trung bình | 85,51% | - | - | 10,84 mm |

## 2. Các đối chứng chính trên cùng 39 ca

| Cấu hình | Mean Dice | Mean HD95 |
| --- | ---: | ---: |
| Exp041 · ResNet34 U-Net phân cấp | 85,51% | 10,84 mm |
| Exp043 · BCE có trọng số theo vùng | 84,96% | 7,42 mm |

**Exp043.** Mean Dice giảm 0,55 điểm phần trăm và Mean HD95 giảm 3,42 mm. Ca 307 có Dice ET bằng 0 ở cả hai cấu hình. Exp041 dự đoán rỗng và nhận mức phạt HD95 ET 373,13 mm. Exp043 dự đoán một vùng ET rời nhãn, với HD95 ET 30,80 mm. Trung vị HD95 ET đều là 2,00 mm. Khi xét 38 ca còn lại, Mean HD95 ET là 12,60 mm với Exp041 và 13,17 mm với Exp043.

## 3. Phân tích theo ca trên BraTS 2020

Tám ca có Mean Dice thấp nhất của Exp041 theo Bảng 3.9 trong báo cáo.

| Ca | ET trong nhãn (voxel) | Dice ET | Dice TC | Dice WT | Mean Dice | Quan sát |
| --- | --- | --- | --- | --- | --- | --- |
| 279 | 0 | 0,0000 | 0,8382 | 0,9093 | 0,5825 | Nhãn ET rỗng, dự đoán có ET |
| 307 | 32 | 0,0000 | 0,8775 | 0,9255 | 0,6010 | Nhãn ET có 32 voxel, dự đoán ET rỗng |
| 326 | 1.194 | 0,5384 | 0,4947 | 0,9086 | 0,6472 | Dice TC dưới 0,50 |
| 273 | 1.276 | 0,5754 | 0,6624 | 0,9033 | 0,7137 | Dice ET dưới 0,60 |
| 280 | 691 | 0,7289 | 0,5830 | 0,8393 | 0,7171 | Dice TC dưới 0,60 |
| 267 | 5.256 | 0,8455 | 0,4843 | 0,8610 | 0,7303 | Dice TC thấp dù Dice ET trên 0,84 |
| 236 | 47.182 | 0,6085 | 0,6918 | 0,8930 | 0,7311 | Nhãn ET lớn, Dice ET khoảng 0,61 |
| 021 | 3.003 | 0,6819 | 0,8629 | 0,7799 | 0,7749 | Dice WT thấp hơn Dice TC |

Pearson r giữa số voxel trong nhãn và Dice theo vùng lần lượt là +0,33 cho ET, −0,31 cho TC và +0,37 cho WT. Nhóm ET 1.000–4.999 voxel có 7 ca với Dice trung bình 70,49%. Nhóm ET từ 5.000 voxel trở lên có 28 ca với Dice trung bình 86,64%. Nhóm ET dương dưới 100 voxel chỉ có một ca, với Dice ET bằng 0.

Khi nhãn và dự đoán đều rỗng, HD95 bằng 0. Khi chỉ một mặt nạ rỗng, quy trình đánh giá phạt theo đường chéo thể tích. Vì vậy, nên đọc HD95 trung bình cùng kết quả theo vùng, trung vị và các ca bị phạt.

## 4. Áp dụng checkpoint Exp041 trên BraTS 2023 GLI

Cùng checkpoint được đánh giá trực tiếp trên 1.251 ca BraTS 2023 GLI có nhãn. Trọng số được giữ nguyên.

| Vùng | Dice BraTS 2020 (%) | Dice BraTS 2023 GLI (%) | HD95 BraTS 2020 (mm) | HD95 BraTS 2023 GLI (mm) |
| --- | --- | --- | --- | --- |
| WT | 90,81 | 90,17 | 6,20 | 10,00 |
| TC | 86,42 | 87,25 | 4,49 | 9,15 |
| ET | 79,29 | 82,61 | 21,84 | 12,47 |
| Trung bình | 85,51 | 86,68 | 10,84 | 10,54 |

Phân bố Dice ET trong lượt đánh giá BraTS 2023 GLI.

| Khoảng Dice ET | Số ca | Tỷ lệ |
| --- | --- | --- |
| Dice = 0% | 33 | 2,6% |
| 0% < Dice < 50% | 46 | 3,7% |
| 50% ≤ Dice < 70% | 85 | 6,8% |
| 70% ≤ Dice < 80% | 119 | 9,5% |
| 80% ≤ Dice < 90% | 389 | 31,1% |
| 90% ≤ Dice ≤ 100% | 579 | 46,3% |

Ba ca có Dice bằng 0 ở cả ba vùng. Hai tập khác nhau về quy mô và thành phần ca. BraTS 2023 GLI có dữ liệu tái sử dụng từ các kỳ trước và hai tập chưa được đối sánh mã bệnh nhân. Kết quả mô tả tập đã đánh giá.

## 5. Kết luận và giới hạn

Exp041 đạt Mean Dice cao nhất trong các lượt huấn luyện độc lập đã báo cáo. Exp043 làm rõ đánh đổi giữa Dice và HD95. Nhiều cấu hình được so sánh trên cùng 39 ca kiểm thử và mỗi thiết lập có ít lượt lặp độc lập. Độ nhạy theo lần khởi tạo và hiệu năng sau lựa chọn mô hình trên tập độc lập còn cần được kiểm chứng.
