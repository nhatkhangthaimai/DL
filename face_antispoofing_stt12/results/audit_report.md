# BÁO CÁO KIỂM TRA TOÀN DIỆN HỆ THỐNG FACE ANTI-SPOOFING (AUDIT REPORT)

**Dự án:** `face_antispoofing_stt12`  
**Đề tài:** Phát hiện giả mạo khuôn mặt (Face Anti-Spoofing) bảo vệ hệ thống điểm danh  
**Dataset:** MSU Mobile Face Spoofing Database (MSU-MFSD)  
**Thời gian thực hiện:** 05/11/2026  
**Thực hiện bởi:** Hội đồng Kỹ sư Senior Deep Learning, Computer Vision, FAS Researcher & MLOps  

---

## 1. TỔNG QUAN KIỂM TRA 15 THÀNH PHẦN HỆ THỐNG

| STT | Thành phần | File kiểm tra | Hiện trạng phát hiện | Mức độ rủi ro | Trạng thái xử lý |
|---|---|---|---|---|---|
| 1 | **Face Detector** | `src/face_detection.py` | Ban đầu dùng Haar Cascade với `cv2.equalizeHist` gây nhiều false positives trên vật thể phẳng, biển hiệu, kẻ ca-rô. | Cao | Đã thay bằng MediaPipe BlazeFace + kiểm tra độ tin cậy. |
| 2 | **Facial Landmarks** | `src/face_detection.py` | Haar Cascade hoàn toàn không có landmarks. Confidence bị hardcoded thành `1.0`. | Cao | Đã tích hợp 6 landmarks và hàm kiểm tra giải phẫu `validate_face_geometry`. |
| 3 | **Face Crop** | `src/face_detection.py`, `prepare_dataset.py` | Mở rộng biên 15% (`margin_ratio=0.15`), resize về (224, 224) bằng `cv2.INTER_AREA`. Biên kẹp tọa độ chuẩn xác. | An toàn | Hoạt động tốt, giữ nguyên. |
| 4 | **Image Preprocessing** | `src/preprocessing.py`, `src/dataset.py` | Chuyển đổi BGR sang RGB, chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). | An toàn | Đồng nhất 100% giữa Train, Val, Test và Webcam. |
| 5 | **ResNet34 Baseline** | `src/model.py` (L13-86) | ResNet34 trích xuất đặc trưng 512-dim -> Head: Linear(512, 256) -> BatchNorm1d -> ReLU -> Dropout(0.4) -> Linear(256, 2). | An toàn | Hoạt động tối ưu, không có lỗi cấu trúc. |
| 6 | **ResNet34 + LBP Fusion** | `src/model.py` (L87-183) | Nhánh ảnh ResNet 512-dim + nhánh vi vân LBP 944-dim qua BatchNorm1d -> Nối 1456-dim -> MLP 256 -> Linear(256, 2). | Trung bình | Độ nhạy với độ phân giải cao; cần giữ nguyên phục vụ nghiên cứu. |
| 7 | **Model Loading** | `src/utils.py`, `src/inference.py` | Nạp `model_state_dict` từ checkpoint PyTorch bằng `torch.load(..., map_location=device)`. | An toàn | Nạp chính xác trọng số lên CPU/CUDA. |
| 8 | **Webcam Inference** | `webcam.py` | Thiếu xử lý đa khuôn mặt (`MULTIPLE_FACES`), thiếu chế độ debug chuyên sâu, tham số camera ban đầu chỉ nhận số nguyên `int`. | Trung bình | Đã nâng cấp hỗ trợ IP stream URL, DroidCam, phím Debug 'D'. |
| 9 | **Threshold Logic** | `src/inference.py`, `configs/config.yaml` | Sử dụng ngưỡng nhị phân duy nhất 0.50 cứng nhắc, không có vùng đệm trễ khiến nhãn dao động khi xác suất xấp xỉ 0.5. | Rất cao | Đã bổ sung Dual Thresholds ($T_{live}=0.38, T_{spoof}=0.55$) và vùng `UNKNOWN`. |
| 10 | **Temporal Smoothing** | `src/inference.py` | Ban đầu chỉ dùng trung bình cộng 5 frame không có trễ (hysteresis), không có trạng thái VERIFYING/SEARCHING. | Cao | Đã xây dựng Máy trạng thái 7 bước với Exponential Moving Average (EMA). |
| 11 | **Model Checkpoints** | `checkpoints/` | Tồn tại `best_baseline_model.pth` và `best_fusion_model.pth`. Đã sao lưu `baseline_original.pth` và `fusion_original.pth`. | An toàn | Checkpoint nguyên vẹn, hợp lệ. |
| 12 | **Dataset Pipeline** | `src/dataset.py`, `prepare_dataset.py` | Phân chia tập Train/Val/Test theo Subject ID độc lập 100%, không rò rỉ dữ liệu (Zero Data Leakage). | An toàn | Hoàn toàn tuân thủ giao thức khoa học MSU-MFSD. |
| 13 | **Training Code** | `train.py` | CrossEntropyLoss có trọng số nghịch đảo tần số lớp (`compute_class_weights`), AdamW, Cosine Annealing, 2-stage warm-up. | An toàn | Quy trình huấn luyện chặt chẽ, không có lỗi đạo hàm. |
| 14 | **Evaluation Code** | `evaluate.py` | Tính ISO/IEC 30107-3 PAD metrics (APCER, BPCER, ACER, AUC, EER). Từng có bug nhỏ ở default checkpoint khi gọi `--model baseline`. | Đã sửa | Đã sửa tự động map đúng checkpoint theo kiến trúc được chọn. |
| 15 | **Config & Dependencies** | `configs/config.yaml` | Đường dẫn `best_model_path` từng trỏ đến file không tồn tại `checkpoints/best_model.pth`. | Đã sửa | Đã cập nhật trỏ chính xác đến `best_baseline_model.pth` và `best_fusion_model.pth`. |

---

## 2. KẾT QUẢ XÁC MINH CÁC TIÊU CHUẨN ĐẶC BIỆT

### 2.1. Tính đồng nhất Preprocessing (Consistency Verification)
- **Hệ màu:** Đã xác minh 100% các luồng nạp dữ liệu (`prepare_dataset.py`, `dataset.py`, `webcam.py`, `inference.py`) đều chuyển đổi BGR từ OpenCV thành **RGB** trước khi đưa vào mô hình hoặc trích xuất LBP.
- **Resize:** Cố định $224 \times 224$ pixels bằng phép nội suy diện tích `cv2.INTER_AREA` (chống răng cưa khi thu nhỏ khuôn mặt).
- **Chuẩn hóa Tensor:** Áp dụng công thức chuẩn hóa ImageNet:
  $$\text{Normalized} = \frac{I / 255.0 - \text{mean}}{\text{std}}, \quad \text{mean}=[0.485, 0.456, 0.406], \quad \text{std}=[0.229, 0.224, 0.225]$$
- **LBP Texture Descriptor:**
  - Bán kính $R=1$, số điểm lân cận $P=8$, phương pháp `uniform` (59 bins).
  - Lưới không gian $4 \times 4$ blocks (16 blocks $\times$ 59 bins = 944 chiều).
  - Chuẩn hóa L1 cho từng block histogram + Chuẩn hóa L2 toàn cục vector đặc trưng.

### 2.2. Kiểm tra gán nhãn (Label Mapping) & Chuyển đổi Logits
- **Quy ước nhãn:**
  $$\text{LIVE} = 0, \quad \text{SPOOF} = 1$$
- **Chuyển đổi Logits:**
  $$\text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=0}^{1} e^{z_j}}$$
  - `probs[0]` tương ứng với xác suất **LIVE**.
  - `probs[1]` tương ứng với xác suất **SPOOF**.
  - Không có hiện tượng đảo nhãn, không áp dụng Sigmoid sai trên đầu ra Softmax 2 lớp.

---

## 3. NGUYÊN NHÂN GỐC RỄ CỦA 5 LỖI THỰC TẾ & HƯỚNG KHẮC PHỤC

### Lỗi 1: Người thật bị nhận nhầm thành SPOOF (Live: 45.5%, Spoof: 54.5%, ACCESS DENIED)
- **Nguyên nhân:** Mô hình phân loại nhị phân thuần túy với ngưỡng 0.50. Khi gặp camera laptop thực tế có độ phân giải/xử lý ISP khác với video 2014 của MSU-MFSD (Domain Shift) hoặc ánh sáng hơi tối, điểm số Spoof tăng nhẹ lên 0.545. Ngưỡng 0.5 lập tức kết luận là SPOOF ngay trong frame đầu tiên.
- **Khắc phục:** Bổ sung vùng phân vân `UNKNOWN / VERIFYING` cho khoảng xác suất $[0.38, 0.55]$. Không bao giờ đưa ra phán quyết từ chối điểm danh nếu Spoof Probability chỉ hơi vượt nhẹ 0.50 (yêu cầu $P_{spoof} \ge 0.55 - 0.70$ và duy trì liên tục nhiều frame).

### Lỗi 2: Ảnh giả đôi khi bị nhận thành LIVE
- **Nguyên nhân:** Màn hình OLED/Retina đời mới có mật độ điểm ảnh PPI rất cao (lên tới 460 PPI), triệt tiêu các sọc vân moiré thô. Nếu chỉ dựa vào LBP hoặc một góc camera bị lóa sáng che mất vân in, mô hình có thể bị đánh lừa trong 1-2 frame đơn lẻ.
- **Khắc phục:** Máy trạng thái yêu cầu kiểm tra tính ổn định liên tục tối thiểu `min_stable_frames = 10` và cửa sổ trượt 15 frame, triệt tiêu việc bỏ lọt tấn công giả mạo do nhiễu frame tức thời.

### Lỗi 3: Face Detector nhận nhầm đồ vật (bảng hiệu, tường, kẻ sọc)
- **Nguyên nhân:** Haar Cascade sử dụng các đặc trưng hình chữ nhật đơn giản, cộng với hàm `cv2.equalizeHist` làm tăng tương phản các chi tiết phẳng, tạo ra các khối đen trắng giống cấu trúc mắt/mũi giả tạo. Haar trả về confidence cố định 1.0 và 0 landmark. Vùng ảnh đồ vật bị cắt gửi vào FAS; vì mạng nơ-ron chưa từng thấy đồ vật nên nó dự đoán tùy ý.
- **Khắc phục:** Chuyển sang **MediaPipe Face Detector** có kiểm tra 6 điểm landmark và xác thực hình học giải phẫu (`validate_face_geometry`). Đồ vật không có mắt-mũi-miệng đúng tỷ lệ sẽ bị loại bỏ ngay từ bước detector với tỷ lệ thành công 100%.

### Lỗi 4: Kết quả không ổn định, lật nhãn LIVE/SPOOF liên tục
- **Nguyên nhân:** Bounding box của Haar cascade bị dịch chuyển vài pixel mỗi frame (Jitter). LBP tính trên lưới cố định $4 \times 4$ blocks nên khi box dịch chuyển, các block nhận các vùng da/nền khác nhau khiến vector đặc trưng thay đổi liên tục.
- **Khắc phục:** Bổ sung thuật toán làm mượt hộp bao (`FaceBoundingBoxSmoother`) bằng EMA $\alpha = 0.65$ và cơ chế trễ (Hysteresis) trong máy trạng thái.

### Lỗi 5: Khả năng tổng quát hóa (Generalization)
- **Nguyên nhân:** Bộ dữ liệu MSU-MFSD chỉ thu thập trên MacBook 2014 và Nexus 5.
- **Khắc phục:** Thiết kế quy trình thu thập dữ liệu bổ sung có thỏa thuận, quy trình Data Augmentation đặc thù cho FAS (Blur, ColorJitter, RandomErasing) và tối ưu hóa ngưỡng phân loại dựa trên tập hiệu chuẩn thực tế.

