# Nhận xét ca hệ thống xử lý chưa tốt: Q03 (Rắn hổ mang)

**Truy vấn:** Q03, một người tập tư thế Rắn hổ mang (Cobra, P03), quay ngang, nền trơn, chỉ có một người.
**Kỳ vọng:** 5 ảnh Rắn hổ mang `P03_01`…`P03_05`.

## Hệ thống trả về gì

| Phương pháp | Top-5 (✓ đúng, ✗ sai) | Ảnh đúng đầu tiên ở hạng |
|---|---|---|
| Histogram HSV | P09_02✗ P02_01✗ P01_04✗ P06_02✗ P03_01✓ | 5 |
| DINOv2 Giant | P04_05✗ P06_04✗ P06_02✗ P04_04✗ P09_03✗ | 7 (trượt) |
| **PE-Core bigG** | **P04_04✗** P03_02✓ P04_02✗ P03_01✓ P04_01✗ | 2 |
| Pose (MediaPipe) | **P04_04✗** P03_03✓ P04_03✗ P04_05✗ P03_04✓ | 2 |
| PE-Core + Pose | **P04_04✗** P03_03✓ P04_02✗ P03_02✓ P04_05✗ | 2 |

PE-Core vẫn tính là "trúng" Hit@5, nhưng **3 trong 5 kết quả là Chó ngửa mặt (P04)**, và PE-Core, Pose, PE-Core + Pose đều xếp cùng một ảnh sai lên đầu: `P04_04`. Nếu là người tập thật, họ sẽ được hướng dẫn sang một tư thế khác.

## Vì sao hệ thống sai

1. **Đây là cặp song sinh có chủ đích.** Rắn hổ mang và Chó ngửa mặt đều là nằm sấp, ngực nâng, tay chống sàn. Hai tư thế chỉ khác ở **đùi và gối có chạm sàn hay không** và tay gập hay thẳng. Xét 12 ảnh của hai tư thế này (5 ảnh kho + 1 truy vấn mỗi tư thế), ảnh giống nhất mà PE-Core tìm ra rơi vào tư thế kia ở 50% ảnh Rắn hổ mang và 67% ảnh Chó ngửa mặt.

2. **Không phải do phông nền.** Bỏ phông nền (chỉ giữ người) sửa được lỗi ở Q01, nhưng với Q03 thì PE-Core vẫn để ảnh đúng ở hạng 2 trong cả ba phiên bản (ảnh gốc, cắt người, chỉ người), và `P04_04` vẫn đứng đầu. Lỗi nằm ở **hình dáng cơ thể**, không nằm ở bối cảnh.

3. **Ngay cả khung xương cũng không tách được hai tư thế.** Góc khớp đo bằng MediaPipe:

   | | Khuỷu tay | Hông | Gối |
   |---|---|---|---|
   | Q03 (Rắn hổ mang) | 155–157° | 137–139° | 173° |
   | P04_04 (Chó ngửa mặt, bị xếp hạng 1) | 163–166° | 134–139° | 173–177° |
   | 5 ảnh Rắn hổ mang trong kho | 110–172° | 129–142° | 156–176° |
   | 5 ảnh Chó ngửa mặt trong kho | 161–179° | 127–150° | 153–177° |

   Người trong Q03 tập kiểu "rắn hổ mang cao", gần như duỗi thẳng tay, nên góc khuỷu rơi vào vùng chồng lấn của hai tư thế. Góc hông và gối của hai nhóm gần như trùng nhau. Chi tiết quyết định (gối nhấc lên khỏi sàn vài centimet) **không phải là một góc khớp**, và khó thấy trên ảnh 2D quay ngang. Vì vậy pose dù sửa được Q07 (Cái cây bị nhầm với Núi) vẫn không sửa được Q03.

## Hướng khắc phục

- Thêm đặc trưng **tiếp xúc với sàn**, ví dụ khoảng cách từ gối tới đường nối cổ chân và cổ tay, thay vì chỉ dùng góc khớp.
- Dùng **khung xương 3D** (ví dụ SAM 3D Body) để đo độ nâng của đùi.
- Thu thêm ảnh hai tư thế này, hoặc huấn luyện một bộ phân loại nhỏ chỉ để tách riêng cặp này.

Ca này cho thấy giới hạn của việc chỉ dựa vào "trông giống nhau": khi hai tư thế khác nhau ở một chi tiết rất nhỏ, cả embedding ảnh lẫn khung xương 2D đều không đủ.
