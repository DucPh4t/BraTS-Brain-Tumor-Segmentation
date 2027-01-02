# Tóm tắt đối chứng trên BraTS 2020

Bảng này tổng hợp **44 cấu hình** từ Exp001 đến [Exp044](EXP044.md) theo năm nhóm ở Bảng 3.4–3.8 của báo cáo. Các so sánh chính dùng cùng 39 ca kiểm thử theo cách chia phân tầng. Exp001 dùng tập kiểm thử theo cách chia tuần tự, với thành phần ca khác.

**Exp041** là mô hình chủ lực. **Exp043** là đối chứng BCE có trọng số theo vùng.

## Cách đọc các kết quả chính

- Exp034 và Exp035 dùng cùng kiến trúc hợp nhất chung–riêng với ba đầu ra. Khi thêm loss phân cấp, Mean Dice tăng từ 83,10% lên 85,25%. Mức tăng này chưa có ý nghĩa thống kê sau hiệu chỉnh Holm (p = 0,101). Phép đo ở mục 3.3.7 cho thấy khi thêm loss phân cấp, số voxel TC ngoài WT giảm từ 3.154 xuống 1.359, còn số voxel ET ngoài TC gần như không đổi. Số liệu theo ca nằm trong [hồ sơ kiểm tra phân cấp trên GitHub](https://github.com/DucPh4t/BraTS-Brain-Tumor-Segmentation/tree/main/outputs/analysis), có thể tạo lại bằng [script phân tích](../scripts/analyze_test_results.py). Đối chiếu Exp040 với Exp041 gộp thay đổi đầu ra và loss.
- Exp043 giảm Mean Dice từ 85,51% xuống 84,96% và Mean HD95 từ 10,84 mm xuống 7,42 mm. Ca 307 ảnh hưởng lớn đến mức giảm. Dice ET của hai cấu hình đều bằng 0 ở ca này. Khi xét 38 ca còn lại, Mean HD95 ET lần lượt là 12,60 mm và 13,17 mm.
- [Exp044](EXP044.md) dùng năm lát và bộ thích ứng CNN–Mamba. Mean Dice thấp hơn Exp041 1,19 đpt trên 39 ca. Kiểm định Wilcoxon ghép cặp cho p = 0,343, chưa hiệu chỉnh và nằm ngoài bảy phép so sánh ở Bảng 3.9.

## Kết quả theo nhóm kỹ thuật

### Chia tập, chuẩn hóa, tăng cường ảnh và lấy mẫu

| Mã | Cấu hình | Dice WT (%) | Dice TC (%) | Dice ET (%) | Mean Dice (%) | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | Mean HD95 (mm) | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Exp001` | U-Net 2D, chia tập tuần tự | 85,46 | 80,39 | 78,47 | 81,44 | 11,87 | 8,22 | 14,43 | 11,51 | Tập kiểm thử chia tuần tự |
| `Exp002` | U-Net 2D, chia phân tầng HGG/LGG | 86,03 | 81,67 | 71,93 | 79,88 | 6,89 | 9,50 | 23,56 | 13,32 | — |
| `Exp003` | Z-score theo thể tích | 88,06 | 80,16 | 77,13 | 81,78 | 5,28 | 6,22 | 14,04 | 8,51 | — |
| `Exp004` | Z-score cắt phân vị 0,5%–99,5% | 89,05 | 85,07 | 78,40 | 84,17 | 4,78 | 5,32 | 22,02 | 10,71 | — |
| `Exp005` | Lật ngang và lật dọc | 90,00 | 82,25 | 77,78 | 83,34 | 4,32 | 5,02 | 13,80 | 7,71 | — |
| `Exp006` | Lật ảnh và biến đổi cường độ | 88,46 | 82,47 | 75,12 | 82,02 | 5,62 | 6,74 | 23,06 | 11,81 | — |
| `Exp007` | Lấy mẫu có trọng số 3:1 | 90,16 | 84,29 | 76,68 | 83,71 | 5,10 | 5,03 | 22,55 | 10,89 | — |
| `Exp008` | Nhân đôi mẫu lát có u | 88,26 | 82,89 | 76,03 | 82,39 | 5,23 | 6,02 | 23,12 | 11,46 | — |

### Hàm mất mát, bộ tối ưu và Attention U-Net

Từ Exp013 đến Exp017, cấu hình giữ thiết lập Dice + BCE của Exp011 và đổi bộ tối ưu từ Adam sang AdamW với weight decay 10⁻⁵ theo mặc định của mã huấn luyện. Exp013–Exp015 thay đổi lịch tốc độ học, còn Exp016–Exp017 thay đổi kiến trúc. So với Exp011, kết quả phản ánh đồng thời việc đổi bộ tối ưu và thay đổi lịch tốc độ học hoặc kiến trúc.

| Mã | Cấu hình | Dice WT (%) | Dice TC (%) | Dice ET (%) | Mean Dice (%) | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | Mean HD95 (mm) | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Exp009` | Binary Cross-Entropy (BCE) | 91,08 | 84,08 | 74,60 | 83,25 | 3,64 | 5,04 | 22,94 | 10,54 | — |
| `Exp010` | Focal Tversky loss | 85,22 | 66,53 | 66,29 | 72,68 | 9,99 | 9,80 | 33,95 | 17,91 | — |
| `Exp011` | Dice loss kết hợp BCE | 90,21 | 84,63 | 77,41 | 84,08 | 4,25 | 5,00 | 22,65 | 10,63 | — |
| `Exp012` | Dice loss kết hợp Focal Tversky | 89,60 | 81,95 | 75,57 | 82,37 | 8,50 | 5,66 | 23,75 | 12,64 | — |
| `Exp013` | AdamW + ReduceLROnPlateau | 89,70 | 82,80 | 77,82 | 83,44 | 4,21 | 7,06 | 22,34 | 11,20 | — |
| `Exp014` | AdamW + CosineAnnealing | 90,62 | 84,69 | 75,43 | 83,58 | 5,91 | 5,08 | 32,02 | 14,34 | — |
| `Exp015` | AdamW + lịch giảm đa thức | 91,08 | 85,79 | 76,17 | 84,35 | 5,64 | 5,69 | 32,09 | 14,47 | — |
| `Exp016` | U-Net 2D, 64 bộ lọc đầu | 89,71 | 83,45 | 74,67 | 82,61 | 4,97 | 6,44 | 33,58 | 15,00 | — |
| `Exp017` | Attention U-Net | 90,47 | 84,40 | 77,33 | 84,07 | 7,16 | 5,76 | 14,29 | 9,07 | — |

### Hợp nhất MRI và các biến thể suy luận

| Mã | Cấu hình | Dice WT (%) | Dice TC (%) | Dice ET (%) | Mean Dice (%) | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | Mean HD95 (mm) | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Exp018` | Stem riêng cho từng phương thức MRI | 90,37 | 84,40 | 78,64 | 84,47 | 4,50 | 6,12 | 22,51 | 11,04 | — |
| `Exp019` | Stem riêng và loss tương phản | 90,65 | 84,24 | 75,55 | 83,48 | 4,40 | 5,51 | 23,50 | 11,14 | — |
| `Exp020` | Hợp nhất đặc trưng chung và riêng | 91,00 | 85,62 | 78,21 | 84,94 | 6,12 | 4,84 | 22,72 | 11,23 | — |
| `Exp021` | Hợp nhất chung–riêng và loss tương phản | 90,05 | 84,30 | 78,26 | 84,20 | 6,16 | 5,60 | 22,41 | 11,39 | — |
| `Exp022` | Hợp nhất chung–riêng với TTA | 91,21 | 85,92 | 78,32 | 85,15 | 4,51 | 4,81 | 22,67 | 10,66 | — |
| `Exp023` | Hiệu chỉnh ngưỡng trên tập xác thực | 91,02 | 85,63 | 78,13 | 84,93 | 6,13 | 4,85 | 22,73 | 11,24 | — |
| `Exp024` | TTA với ngưỡng theo vùng | 91,29 | 85,84 | 78,11 | 85,08 | 6,08 | 4,78 | 22,69 | 11,18 | — |
| `Exp025` | TTA, ngưỡng theo vùng và hậu xử lý | 91,29 | 85,89 | 78,11 | 85,10 | 6,08 | 4,78 | 22,69 | 11,18 | — |
| `Exp026` | TTA, ngưỡng theo vùng và cứu ET | 91,29 | 85,84 | 78,11 | 85,08 | 6,08 | 4,78 | 22,69 | 11,18 | — |
| `Exp027` | Hợp nhất chung–riêng 2.5D, ba lát | 88,49 | 81,30 | 75,83 | 81,87 | 7,85 | 6,79 | 23,58 | 12,74 | — |
| `Exp028` | Attention U-Net với TTA | 90,57 | 84,75 | 77,54 | 84,29 | 6,20 | 5,04 | 14,19 | 8,48 | — |
| `Exp029` | Attention U-Net với TTA và ngưỡng theo vùng | 90,50 | 84,71 | 74,82 | 83,34 | 6,18 | 5,05 | 23,89 | 11,71 | — |
| `Exp030` | Hợp nhất chung–riêng, chọn checkpoint bằng Dice 3D | 90,88 | 84,56 | 77,38 | 84,27 | 5,77 | 6,00 | 23,05 | 11,61 | — |
| `Exp031` | Hợp nhất chung–riêng với attention ở kết nối tắt | 89,57 | 84,37 | 74,77 | 82,90 | 5,14 | 5,17 | 23,65 | 11,32 | — |
| `Exp032` | CLAHE trên T1ce | 85,01 | 81,05 | 72,14 | 79,40 | 16,17 | 8,54 | 24,80 | 16,50 | — |
| `Exp033` | CLAHE trên FLAIR và T1ce | 86,70 | 78,67 | 74,63 | 80,00 | 8,68 | 6,84 | 15,50 | 10,34 | — |

### Ba đầu ra vùng u và loss phân cấp

| Mã | Cấu hình | Dice WT (%) | Dice TC (%) | Dice ET (%) | Mean Dice (%) | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | Mean HD95 (mm) | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Exp034` | Hợp nhất chung–riêng với ba đầu ra vùng u | 89,69 | 82,84 | 76,78 | 83,10 | 5,16 | 5,91 | 22,83 | 11,30 | — |
| `Exp035` | Ba đầu ra vùng u và loss phân cấp | 90,98 | 85,92 | 78,84 | 85,25 | 5,86 | 4,54 | 13,79 | 8,06 | — |
| `Exp036` | Ba đầu ra phân cấp và nhánh nhận diện ET | 90,26 | 85,59 | 77,22 | 84,36 | 4,43 | 4,58 | 23,61 | 10,87 | — |
| `Exp037` | Hợp nhất chung–riêng đa tỷ lệ và loss phân cấp | 90,42 | 85,42 | 78,45 | 84,76 | 7,94 | 6,20 | 23,00 | 12,38 | — |
| `Exp038` | Ba đầu ra phân cấp và loss ranh giới mềm | 90,08 | 84,08 | 78,22 | 84,13 | 9,13 | 5,97 | 22,69 | 12,60 | — |
| `Exp039` | Ba đầu ra phân cấp với TTA | 91,05 | 86,37 | 79,09 | 85,50 | 6,27 | 4,16 | 22,37 | 10,93 | — |

### ResNet34 U-Net và các biến thể

| Mã | Cấu hình | Dice WT (%) | Dice TC (%) | Dice ET (%) | Mean Dice (%) | HD95 WT (mm) | HD95 TC (mm) | HD95 ET (mm) | Mean HD95 (mm) | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Exp040` | ResNet34 U-Net, đầu ra ba kênh | 91,39 | 86,32 | 75,73 | 84,48 | 5,69 | 5,00 | 32,20 | 14,30 | — |
| `Exp041` | **ResNet34 U-Net phân cấp** | 90,81 | 86,42 | 79,29 | 85,51 | 6,20 | 4,49 | 21,84 | 10,84 | Mô hình chủ lực |
| `Exp042` | ResNet34 U-Net phân cấp, lấy mẫu 3:1 | 90,70 | 84,48 | 72,75 | 82,64 | 5,60 | 4,94 | 23,95 | 11,50 | — |
| `Exp043` | **ResNet34 U-Net + BCE có trọng số** | 90,48 | 85,98 | 78,41 | 84,96 | 4,01 | 4,63 | 13,62 | 7,42 | Đối chứng BCE theo vùng |
| `Exp044` | Mamba 2.5D + ResNet34 U-Net phân cấp | 90,17 | 85,14 | 77,66 | 84,32 | 6,30 | 4,95 | 23,32 | 11,52 | Năm lát cho mỗi chuỗi MRI, không TTA |

## Đánh giá trực tiếp trên BraTS 2023 GLI

Checkpoint Exp041 đạt Mean Dice 86,68% và Mean HD95 10,54 mm trên 1.251 ca có nhãn. Sau khi loại 356 ca khớp cả bốn chuỗi MRI với BraTS 2020, Mean Dice trên 895 ca còn lại là 87,18%. Hai tập chưa được đối sánh mã bệnh nhân để xác nhận tính độc lập. Xem [báo cáo đánh giá](comprehensive_report.md).
