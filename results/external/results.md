# Kiểm tra trên ảnh ngoài: Pose, PE-Core và PE-Core + Pose

Truy vấn: ảnh từ hai bộ dữ liệu yoga trên Kaggle (niharika41298/yoga-poses-dataset, tr1gg3rtrash/yoga-posture-dataset), chỉ các lớp trùng với 10 tư thế trong kho. Hai bộ không ghi giấy phép nên repo chỉ lưu số liệu, không lưu ảnh. Kho tìm kiếm: 50 ảnh `db/`. Khử trùng theo md5 file. Pose không tìm thấy người ở 14/894 ảnh (tính là sai; khi gộp thì dùng thứ hạng PE-Core).

| Nhóm | Phương pháp | Số ảnh | Top-1 đúng | Hit@5 | P@5 | MRR |
|---|---|---|---|---|---|---|
| 814 ảnh (khử trùng) | Pose (MediaPipe) | 814 | 81.7% | 92.0% | 0.68 | 0.853 |
| 814 ảnh (khử trùng) | PE-Core bigG | 814 | 64.6% | 95.7% | 0.42 | 0.778 |
| 814 ảnh (khử trùng) | PE-Core + Pose (RRF) | 814 | 86.2% | 95.8% | 0.58 | 0.910 |
| 894 ảnh (tất cả) | Pose (MediaPipe) | 894 | 81.1% | 91.6% | 0.68 | 0.847 |
| 894 ảnh (tất cả) | PE-Core bigG | 894 | 65.4% | 96.0% | 0.42 | 0.783 |
| 894 ảnh (tất cả) | PE-Core + Pose (RRF) | 894 | 85.5% | 95.4% | 0.58 | 0.904 |
| niharika (khử trùng) | Pose (MediaPipe) | 311 | 78.5% | 90.4% | 0.68 | 0.826 |
| niharika (khử trùng) | PE-Core bigG | 311 | 79.7% | 97.7% | 0.44 | 0.877 |
| niharika (khử trùng) | PE-Core + Pose (RRF) | 311 | 83.3% | 95.2% | 0.58 | 0.889 |
| tr1gg3r (khử trùng) | Pose (MediaPipe) | 503 | 83.7% | 93.0% | 0.69 | 0.869 |
| tr1gg3r (khử trùng) | PE-Core bigG | 503 | 55.3% | 94.4% | 0.40 | 0.716 |
| tr1gg3r (khử trùng) | PE-Core + Pose (RRF) | 503 | 88.1% | 96.2% | 0.58 | 0.922 |

## Top-1 đúng theo lớp (814 ảnh khử trùng)

| Nguồn / lớp | Tư thế | Số ảnh | Pose (MediaPipe) | PE-Core bigG | PE-Core + Pose (RRF) | Top-1 rơi vào tư thế song sinh (PE-Core → Pose) |
|---|---|---|---|---|---|---|
| niharika / downdog | P05 | 74 | 96% | 89% | 99% | 1% → 0% |
| niharika / plank | P06 | 95 | 55% | 68% | 65% | 21% → 0% |
| niharika / tree | P07 | 62 | 92% | 92% | 97% | 2% → 3% |
| niharika / warrior2 | P02 | 80 | 80% | 75% | 80% | 5% → 1% |
| tr1gg3r / Adho Mukha Svanasana | P05 | 73 | 100% | 85% | 100% | 4% → 0% |
| tr1gg3r / Balasana | P10 | 79 | 84% | 25% | 85% | – |
| tr1gg3r / Phalakasana | P06 | 66 | 65% | 74% | 74% | 15% → 0% |
| tr1gg3r / Trikonasana | P09 | 23 | 83% | 57% | 83% | – |
| tr1gg3r / Urdhva Mukha Svsnssana | P04 | 69 | 83% | 22% | 93% | 71% → 7% |
| tr1gg3r / Virabhadrasana One | P01 | 64 | 72% | 6% | 78% | 69% → 2% |
| tr1gg3r / Virabhadrasana Two | P02 | 61 | 92% | 85% | 93% | 2% → 0% |
| tr1gg3r / Vrksasana | P07 | 68 | 90% | 93% | 94% | 1% → 0% |
