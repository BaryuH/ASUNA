# ASUNA
Asana Search System Using Hybrid Neural Alignment for Fine-Grained Pose Retrieval in Yoga Videos

![ASUNA background](public/assets/wall.webp)

**Môn:** CS232 · **Đề tài:** Tìm ảnh tư thế yoga tương tự từ một ảnh đầu vào

| Thành viên | MSSV | Phụ trách chính |
|---|---|---|
| Phạm Nguyễn Gia Huy | 24520690 |  |
| Nguyễn Khánh Vi| 24521987 |  |

## 1. Bài toán

Người tập yoga chụp lại tư thế của mình và muốn tìm **đúng đoạn video hướng dẫn tư thế đó** để xem cách làm chuẩn. ASUNA nhận một ảnh và trả về 5 frame video hướng dẫn có **cùng tư thế (asana)**.

**Tiêu chí tương tự:** hai ảnh tương tự khi cùng một tư thế, **không phụ thuộc** người tập, quần áo, bối cảnh hay góc quay. Đổi bên trái/phải vẫn tính là cùng tư thế.

**Dữ liệu** (chi tiết ở [`data/README.md`](data/README.md)):
- 10 tư thế, được chọn thành **5 cặp dễ nhầm** có chủ đích: Chiến binh I/II, Rắn hổ mang/Chó ngửa mặt, Chó úp mặt/Tấm ván, Cái cây/Núi, cùng Tam giác và Em bé.
- **50 ảnh kho** (`P01_01`…`P10_05`, 5 video khác nhau mỗi tư thế) và **10 ảnh truy vấn** (`Q01`…`Q10`, lấy từ video không dùng cho kho, khác huấn luyện viên).
- Đáp án (`data/ground_truth.csv`) được **khóa ngày 27/11/2026, trước khi chạy bất kỳ phương pháp nào**. File có ghi SHA-256 để kiểm tra.

## 2. Các cách biểu diễn ảnh

| Phương pháp | Biểu diễn | Độ tương tự | Vai trò |
|---|---|---|---|
| **Histogram HSV** | Histogram màu 8×8×8 = 512 chiều | Histogram intersection | Baseline không dùng AI |
| **PE-Core bigG** | Embedding 1280 chiều của Perception Encoder (Meta), model ảnh–chữ huấn luyện contrastive họ CLIP | Cosine | **Phương pháp chính (VLM)** |
| DINOv2 Giant | Embedding 1536 chiều, model thị giác thuần | Cosine | So sánh thêm |
| **Pose (MediaPipe)** | Khung xương 33 điểm → 9 hướng đoạn xương + 8 góc khớp (34 số) | Cosine, lấy max giữa ảnh gốc và ảnh lật | Phần mở rộng |
| PE-Core + Pose | Gộp thứ hạng bằng Reciprocal Rank Fusion (k = 60) | — | Phần mở rộng |

Hai phương pháp theo yêu cầu đề bài là **Histogram HSV** và **PE-Core bigG**. Các dòng còn lại dùng để giải thích vì sao PE-Core thất bại và sửa lỗi đó.

**Vì sao không dùng Milvus/HNSW như baseline của thầy:** kho chỉ có 50 vector, nên so cosine trực tiếp với cả 50 (tìm kiếm chính xác) vừa nhanh vừa không sai số. HNSW là tìm kiếm *xấp xỉ*, chỉ có lợi khi kho lên tới hàng triệu vector. Backend vẫn dùng một kernel C++ cho bước so cosine.

## 3. Kết quả

Luật đánh giá: chỉ tìm trong 50 ảnh kho, loại chính ảnh truy vấn nếu có trong kho, lấy top-5. **Hit@5** = số truy vấn có ít nhất một ảnh đúng trong top-5.

| Phương pháp | Hit@5 | Precision@5 | MRR | Ảnh giống nhất đúng tư thế (60 ảnh) |
|---|---|---|---|---|
| Chọn bừa (kỳ vọng) | ≈ 4,2/10 | 0.10 | ≈ 0.26 | 8,5% |
| Histogram HSV | 4/10 | 0.10 | 0.175 | 3% |
| DINOv2 Giant | 7/10 | 0.24 | 0.465 | 23% |
| **PE-Core bigG** | **10/10** | 0.40 | 0.633 | 33% |
| Pose (MediaPipe) | 10/10 | **0.70** | **0.950** | **88%** |
| PE-Core + Pose (RRF) | 10/10 | 0.52 | 0.950 | 83% |

- Bảng chi tiết từng truy vấn: [`results/results.md`](results/results.md) và [`results/pose/results.md`](results/pose/results.md).
- Cột "60 ảnh": mỗi ảnh trong 60 ảnh lần lượt làm truy vấn, tìm trong 50 ảnh kho trừ chính nó. Cột này có nhiều mẫu hơn 10 truy vấn chính thức.

### Nhận xét chính

1. **Histogram màu không hiểu tư thế.** Kết quả còn dưới mức chọn bừa: với 40% ảnh, ảnh giống nhất là ảnh cùng kênh YouTube (cùng phòng tập, cùng ánh sáng) nhưng khác tư thế.
2. **PE-Core đạt 10/10 nhưng vẫn bị bối cảnh đánh lừa.** Với 40% ảnh, ảnh giống nhất là ảnh **cùng kênh YouTube nhưng khác tư thế**. Ví dụ ở Q01 (Chiến binh I), cả ba phương pháp đều xếp P06_02 (Tấm ván, cùng studio) lên hạng 1. Notebook phân tích kiểm chứng điều này: khi bỏ phông nền, PE-Core tăng MRR từ 0.63 lên 0.78.
3. **Lỗi còn lại là hình học tư thế, nằm ở các cặp song sinh.** Q07 (Cái cây) bị xếp nhầm với Núi tay giơ cao vì nửa trên cơ thể giống hệt, và bỏ phông nền không sửa được.
4. **Pose sửa đúng loại lỗi đó.** Khung xương chỉ nhìn hình dáng cơ thể, nên Q07 lên hạng 1 đúng. Tỉ lệ nhầm Chiến binh I↔II và Cái cây↔Núi giảm từ 17–50% xuống 0%.
5. **Ca hệ thống xử lý chưa tốt: Q03 (Rắn hổ mang).** DINOv2, PE-Core và Pose đều đưa ảnh Chó ngửa mặt vào top-5 (PE-Core có 3/5 ảnh như vậy, ảnh hạng 1 cũng sai). Hai tư thế chỉ khác ở việc đùi có chạm sàn và khuỷu tay hơi gập, nên trên ảnh 2D và cả khung xương 2D chúng gần như trùng nhau. Phân tích chi tiết ở [`results/nhan_xet_ca_that_bai.md`](results/nhan_xet_ca_that_bai.md).

Phân tích đầy đủ (t-SNE, ma trận nhầm lẫn, "ảnh hút", bỏ phông nền, độ bền với 8 biến đổi ảnh): [`processing/analysis.ipynb`](processing/analysis.ipynb), hình và số liệu ở [`results/analysis/`](results/analysis/).

### Kiểm tra trên ảnh ngoài

Để chắc kết quả không chỉ đúng trên 60 frame video "sạch", nhóm lấy thêm 814 ảnh (đã khử trùng) thuộc đúng 10 tư thế trong kho, từ hai bộ dữ liệu yoga trên Kaggle. Đây là ảnh chụp, ảnh minh họa, nhiều góc và nhiều phông nền. Mỗi ảnh làm một truy vấn, tìm trong 50 ảnh kho. Hai bộ không ghi giấy phép nên repo chỉ lưu số liệu, không lưu ảnh.

| Phương pháp | Top-1 đúng tư thế | Hit@5 | MRR |
|---|---|---|---|
| PE-Core bigG | 64,6% | 95,7% | 0.778 |
| Pose (MediaPipe) | 81,7% | 92,0% | 0.853 |
| **PE-Core + Pose (RRF)** | **86,2%** | **95,8%** | **0.910** |

- Gộp hai cách cho kết quả tốt nhất: PE-Core giỏi nhận ra "đây là cảnh yoga gì", còn Pose giỏi phân biệt hình dáng cơ thể.
- Cải thiện lớn nhất nằm đúng ở các cặp song sinh: Chiến binh I tăng từ 6% lên 78% (PE-Core trả về Chiến binh II ở 69% số ảnh), Chó ngửa mặt từ 22% lên 93%, Em bé từ 25% lên 85%.
- Lớp "plank" của bộ niharika có khoảng 30 ảnh thực ra là Tấm ván nghiêng (side plank, một tư thế khác). Pose xếp các ảnh này gần Tam giác, nên đó là lỗi nhãn của bộ dữ liệu, không phải lỗi của Pose. Nhóm vẫn giữ nguyên các ảnh này trong số liệu.
- Pose không tìm thấy người ở 14/894 ảnh. Các ảnh này được tính là sai, và khi gộp thì dùng thứ hạng của PE-Core.

Chi tiết theo từng lớp: [`results/external/results.md`](results/external/results.md). Cách chạy lại: [`processing/evaluate_external.py`](processing/evaluate_external.py).

## 4. Cấu trúc repo

```
data/          ground_truth.csv (đáp án đã khóa), sources.csv (nguồn ảnh), frames_plan.csv, collect_frames.py
               raw_images/, embeddings/, models/   (tạo khi chạy, không lên GitHub)
processing/    encode_histogram.py, encode_images.py (PE-Core, DINOv2), kaggle_encode.py,
               encode_pose.py, evaluate.py, evaluate_pose.py, analysis.ipynb + analysis_utils.py
results/       results.md, summary.csv, top5_*.csv, pose/, analysis/
BE/            API FastAPI (tìm bằng ảnh và bằng chữ), kernel cosine C++, Docker
FE/            Giao diện React (TanStack Start + Vite)
```

## 5. Cách chạy

Chạy mọi lệnh từ thư mục gốc repo.

### 5.1 Lấy bộ ảnh

Ảnh không được đưa lên GitHub vì thuộc bản quyền các kênh và có hình người thật. Trong file nộp bài, ảnh nằm sẵn ở `data/raw_images/`. Để tải lại từ YouTube:

```bash
pip install yt-dlp pillow          # cần thêm ffmpeg
cd data && python collect_frames.py --sheet
```

### 5.2 Tạo biểu diễn

```bash
pip install numpy pillow mediapipe
python processing/encode_histogram.py      # -> data/embeddings/hsv_hist.npz (CPU, vài giây)
python processing/encode_pose.py --vis     # -> data/embeddings/pose.npz   (CPU, MediaPipe tự tải model)
```

PE-Core bigG và DINOv2 Giant cần GPU (nhóm đã chạy trên Kaggle, GPU T4, bằng `processing/kaggle_encode.py`):

```bash
pip install torch torchvision open_clip_torch timm
python processing/encode_images.py --model pe-core --batch-size 8
python processing/encode_images.py --model dinov2
```

### 5.3 Đánh giá

```bash
python processing/evaluate.py --vis       # Histogram, DINOv2, PE-Core -> results/
python processing/evaluate_pose.py --vis  # Pose và các cách gộp -> results/pose/
# Kiểm tra trên ảnh ngoài: xem các bước trong processing/evaluate_external.py -> results/external/
```

Hình minh họa top-5 nằm ở `results/vis/`. Thư mục này có ảnh người thật nên không lên GitHub.

### 5.4 Demo (backend + frontend)

Backend:

```bash
cd BE
pip install -r requirements.txt
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build --config Release
uvicorn app.main:app --port 8000
```

Mở `http://localhost:8000/docs` để thử `POST /search/image` (chọn `model` là `pe-core`, `dinov2` hoặc `hsv-hist`). Backend chỉ tìm trong 50 ảnh kho và tự loại ảnh truy vấn: trùng tên file hoặc giống ≥ 0.999 thì bị loại, danh sách ảnh bị loại nằm ở trường `excluded`. Lần đầu chạy PE-Core sẽ tải model rất lớn (nhiều GB), nên dùng máy có GPU. Có thể chạy bằng Docker trong thư mục `BE/`: `docker compose up --build` (CPU) hoặc `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build` (GPU NVIDIA).

Frontend (Node ≥ 22.12):

```bash
cd FE
npm ci
npm run dev        # http://localhost:3000
```

## 6. Giới hạn và hướng phát triển

- **Rắn hổ mang ↔ Chó ngửa mặt** vẫn nhầm với mọi phương pháp. Cần thông tin 3D hoặc chi tiết tiếp xúc với sàn.
- **Pose 2D phụ thuộc góc quay.** Ví dụ P09_01 (Tam giác, quay chính diện) bị tách khung xương thành một đường thẳng. Hướng phát triển: embedding pose bất biến góc nhìn (Pr-VIPE) hoặc khung xương 3D (SAM 3D Body).
- **Ảnh có tư thế ngoài 10 tư thế trong kho** vẫn luôn nhận về tư thế gần nhất, và chưa đặt được ngưỡng "không tìm thấy" đáng tin (AUC 0.72–0.81).
- Kho nhỏ (50 ảnh), nên con số trên 10 truy vấn dao động nhiều. Vì vậy nhóm báo cáo thêm kết quả trên 60 ảnh và 814 ảnh ngoài.

## 7. Nguồn dữ liệu và giấy phép

- 60 frame được cắt từ video YouTube: 44 video giấy phép **CC-BY**, 16 video giấy phép YouTube tiêu chuẩn (chỉ dùng cho mục đích học tập). Link, kênh, mốc thời gian và giấy phép của từng ảnh nằm trong [`data/sources.csv`](data/sources.csv).
- Model dùng sẵn, không huấn luyện lại: PE-Core bigG (Meta, qua OpenCLIP), DINOv2 Giant (Meta), MediaPipe Pose Landmarker (Google).
- Mã nguồn: giấy phép MIT (xem [`LICENSE`](LICENSE)).
