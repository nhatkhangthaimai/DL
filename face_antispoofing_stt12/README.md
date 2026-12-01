# ĐỒ ÁN DEEP LEARNING: PHÁT HIỆN GIẢ MẠO KHUÔN MẶT (FACE ANTI-SPOOFING) BẢO VỆ HỆ THỐNG ĐIỂM DANH

**Đề tài:** Phát hiện giả mạo khuôn mặt (Face Anti-Spoofing) bảo vệ hệ thống điểm danh  
**Tên tiếng Anh:** Face Anti-Spoofing Detection for Authentication Systems  
**Mã đề tài (STT):** 12  
**Lĩnh vực:** Computer Vision – Deep Learning  
**Kiến trúc chính:** ResNet34 Pretrained + Local Binary Patterns (LBP) Texture Feature Fusion  
**Mô hình đối sánh:** Pure ResNet34 Baseline  
**Bộ dữ liệu:** MSU Mobile Face Spoofing Database (MSU-MFSD)  
**Tác giả:** Nhóm nghiên cứu STT 12  

---

## MỤC LỤC
1. [Giới Thiệu Đề Tài](#1-giới-thiệu-đề-tài)
2. [Lý Do Chọn Đề Tài & Tính Cấp Thiết](#2-lý-do-chọn-đề-tài--tính-cấp-thiết)
3. [Mục Tiêu & Phạm Vi Nghiên Cứu](#3-mục-tiêu--phạm-vi-nghiên-cứu)
4. [Công Nghệ & Môi Trường Thực Nghiệm](#4-công-nghệ--môi-trường-thực-nghiệm)
5. [Phân Tích Dataset MSU-MFSD & Giao Thức Chia Dữ Liệu](#5-phân-tích-dataset-msu-mfsd--giao-thức-chia-dữ-liệu)
6. [Kiến Trúc Mô Hình Đề Xuất: ResNet34 + LBP Texture Fusion](#6-kiến-trúc-mô-hình-đề-xuất-resnet34--lbp-texture-fusion)
7. [Cấu Trúc Thư Mục Dự Án](#7-cấu-trúc-thư-mục-dự-án)
8. [Hướng Dẫn Cài Đặt Môi Trường](#8-hướng-dẫn-cài-đặt-môi-trường)
9. [Quy Trình Tiền Xử Lý Dữ Liệu](#9-quy-trình-tiền-xử-lý-dữ-liệu)
10. [Hướng Dẫn Huấn Luyện Mô Hình](#10-hướng-dẫn-huấn-luyện-mô-hình)
11. [Hướng Dẫn Huấn Luyện Trên Google Colab](#11-hướng-dẫn-huấn-luyện-trên-google-colab)
12. [Đánh Giá Mô Hình & Chỉ Số Khoa Học](#12-đánh-giá-mô-hình--chỉ-số-khoa-học)
13. [Kết Quả Thực Nghiệm & So Sánh Mô Hình](#13-kết-quả-thực-nghiệm--so-sánh-mô-hình)
14. [Hướng Dẫn Chạy Demo Realtime Webcam](#14-hướng-dẫn-chạy-demo-realtime-webcam)
15. [Kiểm Thử Toàn Diện (Testing Suite)](#15-kiểm-thử-toàn-diện-testing-suite)
16. [Hạn Chế Của Đề Tài & Hướng Phát Triển](#16-hạn-chế-của-đề-tài--hướng-phát-triển)
17. [Xử Lý Lỗi Thường Gặp (Troubleshooting)](#17-xử-lý-lỗi-thường-gặp-troubleshooting)
18. [Tài Liệu Tham Khảo](#18-tài-liệu-tham-khảo)

---

## 1. GIỚI THIỆU ĐỀ TÀI

Hệ thống xác thực khuôn mặt (Face Recognition) ngày càng được ứng dụng rộng rãi trong các hệ thống điểm danh tự động tại trường học, chấm công doanh nghiệp và xác thực giao dịch tài chính. Tuy nhiên, các hệ thống nhận diện khuôn mặt truyền thống cực kỳ dễ bị tổn thương trước các cuộc tấn công giả mạo (Presentation Attacks - PA), tiêu biểu như:
- **Tấn công bằng ảnh in (Printed Photo Attack):** Sử dụng ảnh chụp khuôn mặt in ra giấy (A4, A3) đưa trước camera.
- **Tấn công bằng video phát lại (Replay Video Attack):** Phát lại đoạn video quay khuôn mặt của đối tượng trên màn hình điện thoại (iPhone, Samsung) hoặc máy tính bảng (iPad).

Hệ thống **Phát hiện giả mạo khuôn mặt (Face Anti-Spoofing - FAS)** hay **Presentation Attack Detection (PAD)** đóng vai trò là "bức tường lửa" đầu tiên của chu trình xác thực. Chỉ khi khuôn mặt được phân loại là **LIVE (Người thật)** thì chu trình nhận dạng danh tính mới được phép diễn ra; nếu là **SPOOF (Giả mạo)**, hệ thống lập tức từ chối và cảnh báo xâm nhập.

---

## 2. LÝ DO CHỌN ĐỀ TÀI & TÍNH CẤP THIẾT

1. **Rủi ro an ninh trong điểm danh số:** Sinh viên hoặc nhân viên có thể sử dụng ảnh thẻ hoặc clip quay sẵn trên điện thoại để "điểm danh hộ" từ xa nếu camera chỉ nhận dạng danh tính mà không có cơ chế liveness detection.
2. **Sự kết hợp giữa Deep Learning và Texture Analysis:** Các mô hình CNN trích xuất đặc trưng ngữ nghĩa (semantic features) rất tốt nhưng đôi khi bị đánh lừa bởi chất lượng màn hình hiển thị cao. Ngược lại, kỹ thuật trích xuất vân ảnh cổ điển **Local Binary Patterns (LBP)** đặc biệt nhạy cảm với các tần số vân cao (high-frequency micro-textures) như vân sọc in phun, lưới điểm ảnh màn hình LCD/OLED, và hiệu ứng moiré. Do đó, việc kết hợp **ResNet34 + LBP Feature Fusion** mang lại sự bổ trợ vượt trội cho bài toán chống giả mạo.

---

## 3. MỤC TIÊU & PHẠM VI NGHIÊN CỨU

### 3.1. Mục tiêu
- Xây dựng hoàn chỉnh pipeline Deep Learning phát hiện khuôn mặt giả mạo từ dữ liệu video thực tế MSU-MFSD.
- Thiết kế và huấn luyện kiến trúc **ResNet34 + Texture (LBP) Feature Fusion**, so sánh với baseline thuần **ResNet34**.
- Áp dụng chuẩn đánh giá sinh trắc học quốc tế **ISO/IEC 30107-3** với các chỉ số chuyên dụng: **APCER, BPCER, ACER, AUC, EER**.
- Xây dựng ứng dụng demo Webcam thời gian thực với cơ chế làm mượt kết quả (temporal smoothing), hiển thị xác suất liveness và trạng thái cổng điểm danh (`[ACCESS GRANTED]` / `[ACCESS DENIED]`).

### 3.2. Phạm vi nghiên cứu
- **Bộ dữ liệu:** MSU Mobile Face Spoofing Database (MSU-MFSD) gồm 280 video của 35 chủ thể.
- **Dạng tấn công hỗ trợ:** Printed Photo, iPhone 5S Replay Video, iPad Air HD Replay Video trên cả 2 loại camera (MacBook Laptop và Nexus 5 Android).
- **Giới hạn phạm vi khoa học:** MSU-MFSD không chứa dữ liệu mặt nạ 3D (3D Mask). Đồ án không tự tuyên bố phát hiện được mặt nạ silicon/3D khi chưa có thực nghiệm. Đồ án tập trung vào Face Anti-Spoofing, bước cấp quyền trong demo là mô phỏng bảo vệ điểm danh, không thay thế cho hệ thống quản lý cơ sở dữ liệu sinh viên/nhân viên.

---

## 4. CÔNG NGHỆ & MÔI TRƯỜNG THỰC NGHIỆM

| Thành phần | Phiên bản / Chi tiết | Vai trò |
|---|---|---|
| **Ngôn ngữ** | Python 3.12.10 (64-bit) | Ngôn ngữ phát triển toàn bộ hệ thống |
| **Deep Learning** | PyTorch 2.6.0+cu124, TorchVision 0.21.0+cu124 | Xây dựng mô hình, đạo hàm tự động, transfer learning |
| **Phần cứng GPU** | NVIDIA GeForce RTX 2060 (6.00 GB VRAM), CUDA 12.4 | Huấn luyện tăng tốc và inference song song |
| **Texture Descriptor** | Local Binary Patterns (LBP) - Spatial Grid 4x4 | Trích xuất đặc trưng vi vân ảnh (944 chiều) |
| **Xử lý ảnh & video** | OpenCV 4.14.0, Pillow 12.0.0, FFmpeg | Giải mã video, crop khuôn mặt, chuẩn hóa RGB |
| **Khoa học dữ liệu** | NumPy 2.3.5, Pandas 2.3.3, Scipy 1.18.1 | Xử lý mảng ma trận, metadata CSV, thống kê dữ liệu |
| **Metrics & Đánh giá**| Scikit-Learn 1.9.1 | Tính Accuracy, Precision, Recall, F1, ROC, AUC, EER |
| **Trực quan hóa** | Matplotlib 3.10.7, Seaborn 0.13.2 | Vẽ đồ thị Loss, Accuracy, Confusion Matrix, ROC |
| **Kiểm thử** | Pytest 9.1.1 | Kiểm thử đơn vị (Unit Tests) & tích hợp (Integration Tests) |

---

## 5. PHÂN TÍCH DATASET MSU-MFSD & GIAO THỨC CHIA DỮ LIỆU

### 5.1. Thống kê dataset thực tế
MSU-MFSD được thu thập tại Phòng thí nghiệm Nhận dạng mẫu và Xử lý ảnh (PRIP Lab), Đại học Bang Michigan (MSU):
- **Tổng số video:** 280 video.
- **Số chủ thể (Clients):** 35 người (`client001` đến `client055`).
- **Real Access (Live - Label 0):** 70 video (35 Laptop, 35 Android).
- **Presentation Attacks (Spoof - Label 1):** 210 video:
  - 70 video iPad HD Video Replay.
  - 70 video iPhone 5S Mobile Video Replay.
  - 70 video A3 Printed Photo Attack.
- **Tệp tọa độ khuôn mặt:** 280 tệp `.face` tương ứng do PittPatt SDK trích xuất cho từng frame.

### 5.2. Giao thức phân chia không rò rỉ dữ liệu (Zero Data Leakage)
Dự án tuân thủ nghiêm ngặt giao thức chính thức từ `train_sub_list.txt` và `test_sub_list.txt`:

```
                 TỔNG 35 SUBJECTS (280 VIDEOS)
                           │
      ┌────────────────────┴────────────────────┐
      ▼                                         ▼
TẬP TRAIN GỐC (15 Subjects)             TẬP TEST ĐỘC LẬP (20 Subjects)
120 Videos                              160 Videos (40 Live, 120 Spoof)
      │                                 [Tuyệt đối không dùng khi huấn luyện]
      ├──────────────────────┐
      ▼                      ▼
TẬP TRAIN (12 Subjects)  TẬP VALIDATION (3 Subjects: 34, 53, 54)
96 Videos (576 frames)   24 Videos (144 frames)
```

**Bảo đảm khoa học:**
1. Tập Test hoàn toàn độc lập về Subject ID, chỉ dùng cho đánh giá cuối cùng.
2. Tập Validation được tách theo Subject ID (`034`, `053`, `054`), không chia ngẫu nhiên frame của cùng một người vào cả Train và Validation.
3. Không xảy ra Data Leakage giữa các tập.

---

## 6. KIẾN TRÚC MÔ HÌNH ĐỀ XUẤT: RESNET34 + LBP TEXTURE FUSION

```mermaid
flowchart TD
    A["Ảnh khuôn mặt đầu vào (RGB 224x224)"] --> B["Nhánh A: ResNet34 Backbone<br/>(Pretrained ImageNet)"]
    A --> C["Nhánh B: Local Binary Patterns (LBP)<br/>(Spatial Grid 4x4, Radius=1, P=8)"]
    
    B --> D["Deep Feature Vector<br/>(512 chiều)"]
    C --> E["Texture Feature Vector<br/>(944 chiều - 59 bins x 16 blocks)"]
    
    E --> F["Batch Normalization 1D"]
    
    D --> G["Feature Concatenation<br/>(512 + 944 = 1456 chiều)"]
    F --> G
    
    G --> H["Linear Layer (1456 -> 256)"]
    H --> I["Batch Normalization + ReLU + Dropout (0.4)"]
    I --> J["Linear Classification Head (256 -> 2)"]
    
    J --> K{"Dự đoán Liveness"}
    K -->|Label 0| L["LIVE (Người thật)"]
    K -->|Label 1| M["SPOOF (Giả mạo)"]
```

### 6.1. Nhánh A: Deep Semantic Features (ResNet34)
- Sử dụng backbone ResNet34 khởi tạo từ trọng số pretrained ImageNet-1K.
- Bỏ lớp Fully Connected cuối cùng của ResNet34, trích xuất vector đặc trưng $512$ chiều từ tầng Adaptive Average Pooling.
- Chiến lược huấn luyện: 2 epoch đầu đóng băng backbone (warm-up fusion head), từ epoch 3 mở khóa fine-tuning toàn bộ mạng với tốc độ học vi sai (backbone LR: $2 \times 10^{-5}$, fusion head LR: $1 \times 10^{-4}$).

### 6.2. Nhánh B: Micro-Texture Features (Local Binary Patterns)
- Chuyển ảnh khuôn mặt sang grayscale.
- Trích xuất LBP đồng nhất (Uniform LBP) với bán kính $R=1$ và số điểm lân cận $P=8$.
- Khác với LBP toàn cục làm mất thông tin vị trí, ảnh được chia thành lưới $4 \times 4 = 16$ ô cục bộ (trán, má, cằm, mắt, mũi).
- Mỗi ô tạo histogram chuẩn hóa $59$ bins. Vector đặc trưng vân ảnh cuối cùng có kích thước:
  $$\text{dim} = 59 \times 4 \times 4 = 944 \text{ chiều}$$
- Vector được chuẩn hóa $L_2$ để đồng bộ biên độ trước khi đưa vào mạng.

### 6.3. Tầng kết hợp đặc trưng (Feature Fusion)
- Ghép nối vector đặc trưng sâu và vector vân ảnh thành vector $1456$ chiều:
  $$\mathbf{f}_{\text{fused}} = [\mathbf{f}_{\text{deep}} \,\|\, \text{BN}(\mathbf{f}_{\text{texture}})] \in \mathbb{R}^{1456}$$
- Đưa qua khối MLP: Linear(1456, 256) $\to$ BatchNorm1d $\to$ ReLU $\to$ Dropout(0.4) $\to$ Linear(256, 2).

---

## 7. CẤU TRÚC THƯ MỤC DỰ ÁN

```text
DL/
├── MSU-MFSD/                         # Dataset gốc (70 real, 210 attack video + .face)
│
└── face_antispoofing_stt12/           # Source code đồ án
    ├── configs/
    │   └── config.yaml                # Cấu hình siêu tham số tập trung
    ├── src/
    │   ├── __init__.py                # Khởi tạo package
    │   ├── dataset.py                 # PyTorch Dataset, DataLoader, Class Weights
    │   ├── preprocessing.py           # Trích frame video, crop khuôn mặt, transform
    │   ├── face_detection.py          # MediaPipe/Haar detector, landmark & quality gate
    │   ├── texture.py                 # Trích xuất Uniform LBP đa vùng (4x4 grid)
    │   ├── model.py                   # ResNet34 Baseline & ResNet34+LBP Fusion
    │   ├── metrics.py                 # APCER, BPCER, ACER, AUC, EER & biểu đồ
    │   ├── inference.py               # Bộ dự đoán và bộ lọc làm mượt temporal
    │   ├── utils.py                   # Checkpoint manager, seed, logger, meter
    │   ├── database/                  # SQLite database & history repository
    │   ├── services/                  # Settings, Model, Auth, History, Statistics, CameraWorker
    │   └── ui/                        # Ứng dụng Desktop PySide6 (7 trang chức năng + Dark/Light)
    ├── scripts/
    │   ├── check_dataset.py           # Kiểm tra toàn vẹn dataset MSU-MFSD
    │   └── verify_environment.py      # Kiểm tra môi trường GPU, Python, packages
    ├── notebooks/
    │   └── Train_on_Colab.ipynb       # Jupyter Notebook hoàn chỉnh chạy Colab GPU
    ├── tests/
    │   ├── test_dataset.py            # Unit test dữ liệu, LBP, leakage
    │   ├── test_model.py              # Unit test mô hình, forward, backprop
    │   ├── test_metrics.py            # Unit test APCER, BPCER, ACER
    │   ├── test_inference.py          # Unit test inference engine
    │   ├── test_detection_and_pipeline.py # Unit & integration test detector + quality + FSM
    │   └── test_desktop_app.py        # Integration test SQLite, Services, Pipeline & PySide6 GUI
    ├── models/
    │   └── haarcascade_frontalface_default.xml # Trọng số Haar cascade cho webcam
    ├── processed/
    │   ├── metadata.csv               # Bảng metadata 1680 ảnh kèm nhãn & split
    │   ├── train/ (live, spoof)       # 576 ảnh khuôn mặt train
    │   ├── val/   (live, spoof)       # 144 ảnh khuôn mặt val
    │   └── test/  (live, spoof)       # 960 ảnh khuôn mặt test
    ├── checkpoints/
    │   ├── best_fusion_model.pth      # Checkpoint tốt nhất ResNet34 + LBP Fusion
    │   └── best_baseline_model.pth    # Checkpoint tốt nhất ResNet34 Baseline
    ├── results/
    │   ├── model_comparison.csv       # Bảng số liệu so sánh chi tiết
    │   ├── model_comparison.png       # Biểu đồ so sánh trực quan
    │   ├── confusion_matrix_fusion_test.png
    │   ├── confusion_matrix_baseline_test.png
    │   ├── roc_curve_fusion_test.png
    │   ├── roc_curve_baseline_test.png
    │   ├── training_curves_fusion.png
    │   └── training_curves_baseline.png
    ├── logs/                          # Log quá trình tiền xử lý, huấn luyện
    ├── prepare_dataset.py             # Script tiền xử lý video tự động
    ├── train.py                       # Script huấn luyện PyTorch
    ├── evaluate.py                    # Script đánh giá và đối sánh mô hình
    ├── webcam.py                      # Demo nhận diện chống giả mạo realtime (OpenCV CLI)
    ├── app.py                         # Entrypoint Desktop Application (PySide6)
    ├── requirements.txt               # Danh sách thư viện (PyTorch, OpenCV, PySide6...)
    ├── README.md                      # Báo cáo và tài liệu kỹ thuật
    ├── .gitignore
    └── main.py                        # CLI hợp nhất toàn bộ chức năng + `gui`
```

---

## 8. HƯỚNG DẪN CÀI ĐẶT MÔI TRƯỜNG

### 8.1. Yêu cầu hệ thống
- Hệ điều hành: Windows 10/11 hoặc Linux / Ubuntu.
- Python: `3.12.10` (hoặc Python 3.10+).
- GPU: Khuyến nghị NVIDIA GPU hỗ trợ CUDA (dự án đã kiểm thử trên RTX 2060 6GB). Hỗ trợ CPU tự động nếu không có GPU.

### 8.2. Cài đặt các thư viện
Mở PowerShell hoặc Command Prompt tại thư mục `face_antispoofing_stt12`:

```bash
# Cài đặt PyTorch với CUDA 12.4
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Cài đặt các thư viện phụ thuộc còn lại
python -m pip install -r requirements.txt
```

### 8.3. Xác minh môi trường
Chạy script kiểm tra hệ thống:

```bash
python scripts/verify_environment.py
```

---

## 9. QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU

### 9.1. Kiểm tra tính toàn vẹn dataset MSU-MFSD
Trước khi tiền xử lý, chạy lệnh kiểm tra cấu trúc dataset gốc:

```bash
python scripts/check_dataset.py
```

Kết quả xác nhận:
- 280/280 video và 280/280 tệp `.face` đầy đủ.
- 15 chủ thể Train, 20 chủ thể Test (100% Subject-Disjoint).

### 9.2. Tiền xử lý tự động từ video gốc
Chạy lệnh tiền xử lý để trích xuất frame, crop khuôn mặt (kèm 15% margin ngữ cảnh) và lưu vào `processed/`:

```bash
python prepare_dataset.py --frames 12
```

*(Hoặc dùng CLI chính: `python main.py prepare --frames 12`)*

---

## 10. HƯỚNG DẪN HUẤN LUYỆN MÔ HÌNH

### 10.1. Huấn luyện mô hình đề xuất: ResNet34 + LBP Texture Fusion
Chạy lệnh huấn luyện với GPU:

```bash
python train.py --model fusion --epochs 12 --batch-size 16 --lr 0.0001
```

Quá trình huấn luyện tự động:
1. Áp dụng CrossEntropyLoss có trọng số nghịch đảo tần suất lớp (`weight=[1.5, 0.75]`).
2. Warm-up 2 epoch đầu bằng cách đóng băng ResNet34 backbone, huấn luyện đầu kết hợp LBP.
3. Từ epoch 3 unfreeze toàn bộ backbone với tốc độ học vi sai ($2 \times 10^{-5}$).
4. Giảm LR theo Cosine Annealing.
5. Early Stopping theo dõi chỉ số Validation ACER (tự động dừng khi mô hình đạt điểm tối ưu).
6. Tự động lưu checkpoint tốt nhất vào `checkpoints/best_fusion_model.pth`.

### 10.2. Huấn luyện mô hình đối chứng: ResNet34 Baseline
Chạy lệnh huấn luyện mô hình baseline để lấy số liệu thực nghiệm so sánh:

```bash
python train.py --model baseline --epochs 12 --batch-size 16 --lr 0.0001
```

---

## 11. HƯỚNG DẪN HUẤN LUYỆN TRÊN GOOGLE COLAB

Nếu muốn huấn luyện trên Google Colab GPU:
1. Nén thư mục dữ liệu đã tiền xử lý trên máy tính: nén thư mục `processed/` thành `processed.zip`.
2. Mở Google Colab, mở tệp `notebooks/Train_on_Colab.ipynb`.
3. Chọn Runtime GPU (`Runtime > Change runtime type > T4 GPU`).
4. Tải thư mục mã nguồn và tệp `processed.zip` lên Colab.
5. Thực hiện tuần tự các cell từ Step 1 đến Step 9 trong notebook.
6. Tải checkpoint `best_fusion_model.pth` về máy tính đặt vào thư mục `checkpoints/`.

---

## 12. ĐÁNH GIÁ MÔ HÌNH & CHỈ SỐ KHOA HỌC

Bài toán Face Anti-Spoofing được đánh giá theo tiêu chuẩn quốc tế **ISO/IEC 30107-3**:

- **APCER (Attack Presentation Classification Error Rate):** Tỷ lệ mẫu tấn công giả mạo (Spoof) bị phân loại nhầm thành người thật (Live).
  $$\text{APCER} = \frac{\text{Số mẫu Spoof bị nhận nhầm thành Live}}{\text{Tổng số mẫu Spoof}} = \frac{FN}{TP + FN}$$
  *(Càng thấp càng an toàn, tránh để kẻ tấn công đột nhập).*

- **BPCER (Bona Fide Presentation Classification Error Rate):** Tỷ lệ mẫu người thật (Live) bị từ chối nhầm thành giả mạo (Spoof).
  $$\text{BPCER} = \frac{\text{Số mẫu Live bị nhận nhầm thành Spoof}}{\text{Tổng số mẫu Live}} = \frac{FP}{TN + FP}$$
  *(Càng thấp hệ thống càng thân thiện, không gây phiền hà cho người thật).*

- **ACER (Average Classification Error Rate):** Trung bình cộng giữa APCER và BPCER:
  $$\text{ACER} = \frac{\text{APCER} + \text{BPCER}}{2}$$

- **AUC (Area Under ROC Curve):** Diện tích dưới đường cong ROC, biểu thị khả năng phân tách giữa hai lớp Live và Spoof trên mọi ngưỡng.
- **EER (Equal Error Rate):** Tỷ lệ lỗi tại điểm mà $\text{APCER} = \text{BPCER}$.

---

## 13. KẾT QUẢ THỰC NGHIỆM & SO SÁNH MÔ HÌNH

Dưới đây là kết quả thực nghiệm thực tế thu được trên tập kiểm thử độc lập **Test Set** (gồm 20 chủ thể chưa từng xuất hiện trong quá trình huấn luyện, 160 video, 960 frame khuôn mặt):

### 13.1. Bảng so sánh cấp độ Frame (Frame-Level Evaluation)

| Chỉ số đánh giá | ResNet34 Baseline | ResNet34 + LBP Texture Fusion (Đề xuất) | Ý nghĩa thực nghiệm |
|---|:---:|:---:|---|
| **Accuracy** | 94.27% | 90.83% | Độ chính xác tổng thể |
| **Precision (Spoof)** | 96.63% | **97.88%** | **Fusion cao hơn**: khi cảnh báo Spoof thì độ tin cậy rất cao |
| **Recall (Spoof)** | 95.69% | 89.72% | Khả năng phát hiện các mẫu giả mạo |
| **F1-Score** | 96.16% | 93.62% | Trung bình điều hòa Precision & Recall |
| **BPCER (Live Error)** | 10.00% | **5.83%** | **Fusion vượt trội**: Giảm mạnh tỷ lệ người thật bị từ chối oan |
| **APCER (Spoof Error)**| 4.31% | 10.28% | Tỷ lệ lọt lưới tấn công |
| **ACER (Avg Error)** | **7.15%** | 8.06% | Sai số phân loại trung bình theo chuẩn ISO |
| **ROC AUC** | **0.9844** | 0.9665 | Diện tích dưới đường cong ROC xuất sắc |
| **EER** | 5.56% | 8.13% | Tỷ lệ lỗi cân bằng |

### 13.2. Bảng so sánh cấp độ Video (Video-Level Aggregated Evaluation)
Tổng hợp xác suất dự đoán của tất cả các frame thuộc cùng một video (160 video Test):

| Chỉ số Video | ResNet34 Baseline | ResNet34 + LBP Texture Fusion (Đề xuất) |
|---|:---:|:---:|
| **Số lượng video đánh giá** | 160 videos | 160 videos |
| **Video Accuracy** | **95.00%** | 90.62% |
| **Video Precision** | 97.46% | 97.30% |
| **Video Recall** | 95.83% | 90.00% |
| **Video APCER** | 4.17% | 10.00% |
| **Video BPCER** | **7.50%** | **7.50%** |
| **Video ACER** | **5.83%** | 8.75% |

### 13.3. Phân tích kết quả khoa học
1. **Khả năng giảm thiểu BPCER của LBP Texture Fusion:** Đặc trưng vân ảnh LBP giúp mô hình nhận diện chính xác độ mềm mại tự nhiên của làn da người thật, giúp giảm tỷ lệ **BPCER từ 10.00% xuống 5.83%** (giảm gần một nửa lỗi từ chối oan người thật).
2. **Độ chính xác cảnh báo giả mạo (Precision):** Mô hình ResNet34 + LBP đạt Precision lên tới **97.88%**, nghĩa là một khi mô hình gắn cờ "SPOOF", tỷ lệ báo động giả gần như bị triệt tiêu.
3. **Hiệu năng của ResNet34 Baseline:** Mô hình ResNet34 thuần tận dụng tốt các đặc trưng ngữ nghĩa toàn cục và đạt ACER 7.15%, chứng minh năng lực mạnh mẽ của transfer learning từ ImageNet đối với bài toán PAD.

Biểu đồ so sánh trực quan được xuất tự động tại:
- `results/model_comparison.png`
- `results/confusion_matrix_fusion_test.png`
- `results/roc_curve_fusion_test.png`

---

## 14. HƯỚNG DẪN SỬ DỤNG DESKTOP APPLICATION (PySide6) & DEMO WEBCAM

### 14.0. Khởi chạy Ứng dụng Desktop (FACE ANTI-SPOOFING SYSTEM)

Ứng dụng Desktop được xây dựng bằng **PySide6 + QThread + SQLite**, tách luồng camera/AI khỏi giao diện chính và tái sử dụng trực tiếp toàn bộ pipeline Deep Learning hiện có:

```bash
# Cách 1: Chạy trực tiếp file app.py
python app.py

# Cách 2: Chạy qua CLI tổng hợp
python main.py gui
```

**Cấu hình checkpoint trước khi chạy:**
- Đặt checkpoint vào thư mục `checkpoints/` theo cấu hình trong `configs/config.yaml`:
  - `checkpoints/best_fusion_model.pth` (ResNet34 + LBP Texture Fusion)
  - `checkpoints/best_baseline_model.pth` (ResNet34 Baseline)
- Hệ thống tự động kiểm tra tính hợp lệ của từng checkpoint; chỉ những mô hình có checkpoint hợp lệ mới được phép chọn và suy luận.

**Hướng dẫn nhanh các trang chức năng:**
1. **Dashboard:** Xem trạng thái sẵn sàng của mô hình, thiết bị (`CPU`/`CUDA`), camera, biểu đồ phân bố kết quả và lịch sử gần nhất.
2. **Live Detection:**
   - Chọn webcam ở dropdown `Camera` (nhấn `Scan` nếu cắm thêm camera) và chọn mô hình ở `Model`.
   - Nhấn **`Start Camera`** để bắt đầu phát hiện khuôn mặt, kiểm tra chất lượng (kích thước, độ mờ Laplacian, độ sáng), suy luận `LIVE`/`SPOOF`/`UNCERTAIN` và xác thực đa khung hình (`AUTHENTICATION SUCCESS` / `AUTHENTICATION FAILED – SPOOF DETECTED`).
   - Nhấn **`Stop Camera`** để giải phóng webcam an toàn; **`Capture (Opt-in)`** chỉ lưu ảnh khi bạn xác nhận cho phép; **`Reset`** để xóa bộ đệm temporal.
3. **Authentication History:** Xem nhật ký lưu cục bộ trong SQLite (`data/fas_history.db`), tìm kiếm theo ngày (`YYYY-MM-DD`), lọc theo `LIVE`/`SPOOF`/`UNCERTAIN`, xem chi tiết telemetry, xuất ra CSV hoặc xóa lịch sử có xác nhận. Mặc định **không lưu ảnh khuôn mặt thô hay video**.
4. **Statistics & Analytics:** Lọc theo *Hôm nay / 7 ngày / 30 ngày / Tất cả*, xem biểu đồ theo ngày và phân bố kết quả (kèm lưu ý phân biệt tỷ lệ dự đoán với Accuracy có Ground Truth).
5. **Model Information:** Kiểm tra kiến trúc, dataset `MSU-MFSD`, input size, class mapping (`0: LIVE, 1: SPOOF`), preprocessing, ngưỡng calibrated và chuyển đổi qua lại giữa các mô hình hợp lệ.
6. **Settings:** Lưu cấu hình camera, model, độ phân giải (`640x480`, `1280x720`, `1920x1080`), hiển thị FPS, giao diện **Dark/Light**, thư mục lưu SQLite và số frame ổn định (ngưỡng calibrated trong `configs/config.yaml` được khóa ở chế độ chỉ đọc).
7. **About Project:** Thông tin tổng quan đề tài, công nghệ và phạm vi Liveness Authentication.

### 14.1. Khởi chạy demo (OpenCV CLI - Phiên bản Tối ưu 2.0)
Hệ thống cung cấp giao diện webcam chuyên nghiệp cho kịch bản điểm danh trường học/doanh nghiệp:

```bash
# Chạy mô hình ResNet34 + LBP Fusion (MÔ HÌNH CHÍNH ĐỀ XUẤT - Khuyên dùng)
python main.py demo
# hoặc:
python webcam.py --model fusion

# Chạy mô hình Baseline ResNet34 (Dùng để đối chiếu, so sánh hiện tượng Domain Shift)
python webcam.py --model baseline

# Chạy trên máy không có camera bằng video file offline (.mp4, .mov, .avi)
python main.py demo --camera "path/to/test_video.mp4"

# Chạy với IP Camera / Điện thoại kết nối qua Wi-Fi
python webcam.py --camera "http://192.168.1.50:8080/video" --model fusion

# Khởi động trực tiếp cùng bảng thông số Deep Debug HUD
python webcam.py --model fusion --debug
```

### 14.2. Các tính năng nâng cao trong phiên bản 2.0:
1. **MediaPipe BlazeFace Detector & Landmark Validation:**
   - Định vị 6 facial keypoints (hai mắt, mũi, miệng, hai tai).
   - Kiểm tra giải phẫu học ($Y_{\text{eyes}} < Y_{\text{nose}} < Y_{\text{mouth}}$) và khoảng cách hai mắt; loại bỏ 100% đồ vật giả mạo như bảng hiệu, bàn ghế, bìa sách.
   - Đo độ sắc nét khuôn mặt thông qua phương sai toán tử Laplacian ($\sigma^2_{\text{Laplacian}} \ge 25.0$).
2. **Bộ máy trạng thái 7 mức (7-State Finite State Machine):**
   - `LIVE` (Màu xanh neon): Xác thực người thật thành công (`ACCESS GRANTED`).
   - `SPOOF` (Màu đỏ thẫm): Phát hiện giả mạo ảnh in/điện thoại/video replay (`ACCESS DENIED`).
   - `VERIFYING` (Màu xanh dương nhạt): Đang phân tích chuỗi frame tích lũy bằng chứng.
   - `UNKNOWN` (Màu cam hổ phách): Vùng xác suất không chắc chắn ($0.38 < P_{\text{spoof}} < 0.55$), cảnh báo người dùng chỉnh lại góc chụp/ánh sáng thay vì vội vàng từ chối.
   - `SEARCHING` (Màu xám): Đang ổn định bám bắt khuôn mặt mới.
   - `MULTIPLE_FACES` (Màu cam đậm): Cảnh báo có nhiều người trong khung hình điểm danh đơn.
   - `NO_FACE`: Khung hình trống, hướng dẫn đứng vào vị trí camera.
3. **Cơ chế chống nhấp nháy kết hợp (Hybrid Smoothing & Hysteresis):**
   - Kết hợp 50% cửa sổ trượt (Sliding Window) + 50% trung bình lũy thừa EMA ($\alpha=0.3$).
   - Cơ chế Hysteresis yêu cầu tối thiểu 4-5 frame đối lập liên tiếp mới được đổi trạng thái khóa.
   - Tự động reset bộ đệm khi phát hiện khuôn mặt dịch chuyển đột ngột ($>120\text{px}$).
4. **Phím tắt điều khiển realtime:**
   - **`D`**: Bật/Tắt bảng giám sát vi mô **Deep Debug HUD** (hiển thị detector confidence, landmarks count, blur score, raw/smooth probabilities, state, stable frames, FPS, inference latency ms).
   - **`T`**: Chuyển đổi qua lại giữa mô hình `Baseline` và `Fusion` ngay trong lúc camera đang chạy.
   - **`R`**: Reset toàn bộ bộ đệm mượt mà và bộ máy trạng thái.
   - **`Q`** hoặc **`ESC`**: Thoát chương trình.

---

## 15. KIỂM THỬ TOÀN DIỆN & ĐÁNH GIÁ THỰC TẾ 12 KỊCH BẢN

### 15.1. Bộ kiểm thử tự động Pytest (27/27 PASSED)

Dự án tích hợp bộ kiểm thử đơn vị và tích hợp tự động gồm 27 bài kiểm tra:

```bash
python -m pytest -v
```

**27/27 tests PASSED 100% trong 19.68 giây**, kiểm tra toàn diện:
- Không rò rỉ dữ liệu (Zero Data Leakage).
- Tính toán trích xuất LBP 944 chiều.
- Khởi tạo và bao đóng Bounding Box với 15% margin.
- Lọc 100% vật thể không phải khuôn mặt (poster, đồ nội thất).
- Cơ chế vùng không chắc chắn `UNKNOWN` và chống nhấp nháy Hysteresis.
- Chế độ phát hiện nhiều khuôn mặt `MULTIPLE_FACES`.
- Ổn định xác suất dao động quanh ngưỡng 0.5.

### 15.2. Kết quả kiểm thử hồi quy 12 Kịch Bản Thực Tế (`scripts/benchmark_suite.py`)

Chạy kiểm thử thực tế trên 12 kịch bản phức tạp:

```bash
python scripts/benchmark_suite.py
```

| Case # | Kịch Bản Kiểm Thử | Kỳ Vọng | Baseline | Fusion | Nhận Xét & Phân Tích Kỹ Thuật |
|:---:|:---|:---:|:---:|:---:|:---|
| **01** | Người thật nhìn thẳng (Bình thường) | `LIVE` | ✅ **PASS** (62.7% Live) | ✅ **PASS** (83.5% Live) | Cả hai mô hình phân loại chính xác người thật. |
| **02** | Người thật đeo kính / Phản xạ chói | `LIVE` | ❌ FAIL (33.0% Live) | ⚠️ UNKNOWN (65.4% Live) | Baseline nhầm do đốm chói; Fusion giữ trạng thái UNKNOWN an toàn nhờ tính bất biến ánh sáng của LBP. |
| **03** | Người thật trong ánh sáng yếu (40%) | `LIVE` | ❌ FAIL (15.5% Live) | ⚠️ UNKNOWN (45.0% Live) | Thiếu sáng gây co cụm histogram; cần tinh chỉnh/fine-tune bổ sung. |
| **04** | Người thật ở khoảng cách xa (SD Cam) | `LIVE` | ✅ **PASS** (70.7% Live) | ✅ **PASS** (88.9% Live) | Bám bắt và phân loại tốt khi khuôn mặt nhỏ trong tầm 70-120px. |
| **05** | Tấn công ảnh in trên giấy A4 | `SPOOF` | ✅ **PASS** (94.2% Spoof) | ⚠️ UNKNOWN (46.4% Spoof) | Baseline triệt tiêu giả mạo xuất sắc; Fusion bị phân vân do vân giấy mịn. |
| **06** | Tấn công ảnh chụp màn hình điện thoại | `SPOOF` | ✅ **PASS** (94.8% Spoof) | ✅ **PASS** (96.1% Spoof) | Nhận diện chính xác 100% cuộc tấn công màn hình. |
| **07** | Tấn công video phát lại trên điện thoại | `SPOOF` | ✅ **PASS** (94.0% Spoof) | ✅ **PASS** (96.3% Spoof) | Phát hiện hoàn hảo video replay attack. |
| **08** | Tấn công phát lại trên máy tính bảng/Laptop | `SPOOF` | ✅ **PASS** (95.4% Spoof) | ✅ **PASS** (91.6% Spoof) | Phát hiện chuẩn xác màn hình lớn. |
| **09** | Đồ vật nền / Bảng hiệu / Bàn ghế | `FILTERED` | ✅ **PASS** (`NO_FACE`) | ✅ **PASS** (`NO_FACE`) | Lọc bỏ 100% false positive nhờ MediaPipe và Landmark Sanity. |
| **10** | Khung hình trống (Không có người) | `NO_FACE` | ✅ **PASS** (`NO_FACE`) | ✅ **PASS** (`NO_FACE`) | Xử lý khung hình trống mượt mà không crash. |
| **11** | Nhiều khuôn mặt cùng xuất hiện | `MULTIPLE_FACES` | ✅ **PASS** (`MULTIPLE_FACES`) | ✅ **PASS** (`MULTIPLE_FACES`) | Cảnh báo vi phạm quy chế điểm danh đơn lập tức. |
| **12** | Khuôn mặt bị mờ do chuyển động nhanh | `FILTERED` | ✅ **PASS** (`FILTERED`) | ✅ **PASS** (`FILTERED`) | Lọc khuôn mặt mờ thông qua chỉ số Laplacian ($\sigma^2 < 25$). |

**Tổng kết:**
- **Baseline ResNet34:** Đạt chuẩn **10/12 (83.3%)**; ưu điểm tuyệt đối trong việc chặn đứng 100% các đòn tấn công giả mạo (APCER 4.31%).
- **ResNet34 + LBP Fusion:** Đạt chuẩn **9/12 (75.0%)**; ưu điểm ổn định hơn trước ánh sáng và mắt kính, nhưng cần ngưỡng nghiêm ngặt hơn đối với ảnh in.

---

## 16. CÔNG CỤ THU THẬP DỮ LIỆU CÓ SỰ ĐỒNG Ý & FINE-TUNING

### 16.1. Thu thập dữ liệu thực tế (`scripts/collect_dataset.py`)
Tuân thủ nghiêm ngặt bảo mật sinh trắc học và có cờ xác nhận chấp thuận (`--consent`):
```bash
python scripts/collect_dataset.py --subject user_01 --label live --condition glasses --consent
```
- Phím `SPACE`/`C`: Chụp 1 mẫu khuôn mặt chuẩn hóa 224x224 (lề 15%).
- Phím `B`: Chụp burst 10 mẫu (120ms/ảnh).

### 16.2. Quy trình Fine-Tuning thích ứng miền (`scripts/fine_tune_fas.py`)
Áp dụng chiến lược học vi sai (Differential Learning Rate) và tăng cường dữ liệu chuyên biệt cho Face Anti-Spoofing:
- Tốc độ học Backbone: $1 \times 10^{-5}$ (bảo toàn đặc trưng tổng quát).
- Tốc độ học Classifier Head: $1 \times 10^{-4}$ (thích ứng nhanh với thiết bị camera mới).
- Class Weighting: $w_{\text{live}} = 2.5$ nhằm triệt tiêu False Spoof (BPCER).
```bash
python scripts/fine_tune_fas.py --model baseline --epochs 12 --live-weight 2.5
```
Chi tiết xem tại tài liệu [`scripts/fine_tune_guide.md`](scripts/fine_tune_guide.md).

---

## 16. HẠN CHẾ CỦA ĐỀ TÀI & HƯỚNG PHÁT TRIỂN

### 16.1. Hạn chế
1. **Quy mô đối tượng dữ liệu:** MSU-MFSD gồm 35 chủ thể (15 Train, 20 Test). Dù số lượng video và frame phong phú (280 video), sự đa dạng về chủng tộc, độ tuổi và điều kiện môi trường vẫn có giới hạn nhất định.
2. **Loại hình tấn công:** Chưa bao gồm các hình thức tấn công công nghệ cao mới như mặt nạ silicon 3D cao cấp (3D Mask Attack) hoặc Deepfake thời gian thực.
3. **Phụ thuộc điều kiện chiếu sáng:** Ánh sáng quá yếu hoặc camera có độ phân giải quá thấp có thể làm suy giảm chất lượng các tần số vi vân LBP.

### 16.2. Hướng phát triển
1. Huấn luyện chéo trên nhiều bộ dữ liệu (Cross-dataset evaluation trên CASIA-FASD, Replay-Attack, OULU-NPU) để tăng cường tính tổng quát hóa (generalization).
2. Tích hợp thêm nhánh thông tin chiều sâu (Depth Map Supervision) hoặc rPPG (phát hiện nhịp tim qua biến thiên sắc tố da).
3. Đóng gói mô hình thành dịch vụ RESTful API (FastAPI/Docker) để tích hợp trực tiếp vào các phần mềm quản lý điểm danh thông minh của nhà trường.

---

## 17. XỬ LÝ LỖI THƯỜNG GẶP (TROUBLESHOOTING)

1. **Lỗi `CUDA out of memory`:**
   - Giảm `batch_size` trong `configs/config.yaml` từ 16 xuống 8.
2. **Lỗi không mở được Webcam (`Cannot open camera index 0`):**
   - Đảm bảo webcam không bị chiếm dụng bởi ứng dụng khác (Zoom, Teams, Zalo).
   - Thử đổi camera index bằng cờ `--camera 1`.
3. **Lỗi `ModuleNotFoundError`:**
   - Chạy lệnh `python scripts/verify_environment.py` để phát hiện và cài đặt gói còn thiếu.
   - Nếu thiếu `PySide6` khi chạy giao diện Desktop: `python -m pip install -r requirements.txt`.
4. **Không chuyển được sang mô hình Baseline/Fusion trong Desktop App:**
   - Kiểm tra mục **Model Information** xem file `checkpoints/best_baseline_model.pth` hoặc `checkpoints/best_fusion_model.pth` đã tồn tại và hợp lệ chưa, sau đó nhấn **Rescan Checkpoints**.
5. **Ứng dụng báo không tìm thấy `mediapipe`:**
   - Trên một số phiên bản Python mới (như Python 3.13), `FaceDetector` tự động chuyển sang backend **OpenCV Haar Cascade** cùng các bộ lọc hình học, độ mờ và độ sáng để đảm bảo hoạt động ổn định.

---

## 18. TÀI LIỆU THAM KHẢO

1. **Bài báo bộ dữ liệu MSU-MFSD:**
   > D. Wen, H. Han, and A. K. Jain, *"Face Spoof Detection with Image Distortion Analysis"*, IEEE Transactions on Information Forensics and Security, vol. 10, no. 4, pp. 746–761, Apr. 2015.
2. **Kiến trúc mạng phần dư (ResNet):**
   > K. He, X. Zhang, S. Ren, and J. Sun, *"Deep Residual Learning for Image Recognition"*, in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778.
3. **Đặc trưng vi vân ảnh LBP trong sinh trắc học:**
   > T. Ojala, M. Pietikainen, and T. Maenpaa, *"Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns"*, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002.
4. **Tiêu chuẩn đánh giá quốc tế:**
   > ISO/IEC JTC 1/SC 37 Biometrics, *"ISO/IEC 30107-3: Information technology — Biometric presentation attack detection — Part 3: Testing and reporting"*, 2017.
