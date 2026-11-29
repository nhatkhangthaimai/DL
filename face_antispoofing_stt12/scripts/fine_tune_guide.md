# Hướng Dẫn Fine-Tuning & Domain Adaptation Cho Face Anti-Spoofing (STT 12)

Tài liệu này cung cấp quy trình chuẩn (standard operating procedure - SOP) để thu thập dữ liệu có sự đồng ý (consented data) và tiến hành fine-tuning mô hình Face Anti-Spoofing khi gặp môi trường webcam thực tế phức tạp (người đeo kính, ánh sáng chói, màn hình điện thoại mới).

---

## 1. Nguyên Tắc Cốt Lõi (Core Principles)

1. **Bảo mật sinh trắc học và Sự đồng ý (Informed Consent):**
   - Chỉ thu thập khuôn mặt của người đã ký nhận/xác nhận đồng ý tham gia kiểm thử.
   - Không đưa dữ liệu sinh trắc học cá nhân lên kho lưu trữ công cộng (GitHub, Cloud mở).
   - Tệp ảnh được lưu trữ cục bộ tại `data/custom/` và quản lý qua `metadata.csv`.

2. **Chống rò rỉ dữ liệu (Subject-Disjoint Split):**
   - Tuyệt đối không để cùng một người xuất hiện ở cả tập Train và Val/Test.
   - Ví dụ: Người 1, 2, 3 dùng để Train. Người 4, 5 dùng để Validate.

3. **Bảo toàn đặc trưng giả mạo (FAS-Safe Augmentation):**
   - Không lạm dụng làm mờ hoặc xoay lật vô tội vạ khiến mất vân moiré màn hình hoặc mất cấu trúc phản xạ ánh sáng.
   - Dùng `ColorJitter` và `RandomErasing` có kiểm soát để mô phỏng ánh sáng phòng và góc phản chiếu trên mắt kính.

---

## 2. Quy Trình Thu Thập Dữ Liệu Thực Tế

Sử dụng công cụ `scripts/collect_dataset.py`:

```bash
# Bước 1: Thu thập người thật (Live) trong điều kiện bình thường
python scripts/collect_dataset.py --subject user_01 --label live --condition normal_light_no_glasses --consent

# Bước 2: Thu thập người thật đeo kính
python scripts/collect_dataset.py --subject user_01 --label live --condition normal_light_with_glasses --consent

# Bước 3: Thu thập giả mạo màn hình điện thoại (Phone Screen Attack)
python scripts/collect_dataset.py --subject user_01 --label spoof --attack-type phone_screen --condition phone_replay --consent

# Bước 4: Thu thập giả mạo ảnh in giấy (Printed Photo Attack)
python scripts/collect_dataset.py --subject user_01 --label spoof --attack-type printed_photo --condition paper_print --consent
```

### Phím tắt khi chụp:
- **`SPACE` hoặc `C`:** Chụp 1 ảnh (được tự động crop khuôn mặt tỷ lệ 15% margin và chuẩn hóa 224x224).
- **`B`:** Chụp burst liên tục 10 ảnh (mỗi 120ms 1 frame).
- **`Q`:** Kết thúc phiên chụp.

---

## 3. Chiến Lược Fine-Tuning với Google Colab / GPU RTX

Kịch bản fine-tuning sử dụng chiến lược **Differential Learning Rate**:
- **Backbone ResNet34:** Đặt Learning Rate cực nhỏ ($\eta = 10^{-5}$) để giữ nguyên các đặc trưng tổng quát đã học trên MSU-MFSD.
- **Classification Head (hoặc LBP Fusion MLP):** Đặt Learning Rate cao hơn ($\eta = 10^{-4}$) để nhanh chóng thích nghi với domain webcam mới.
- **Class-weighted Loss:** Gán trọng số $w_{live} = 2.5 \sim 3.0$ đối với nhãn Live để phạt nặng lỗi False Spoof (BPCER), giải quyết triệt để lỗi từ chối người thật.

### Lệnh chạy Fine-Tuning trên Local GPU:

```bash
# Fine-tune mô hình Baseline ResNet34
python scripts/fine_tune_fas.py --model baseline --epochs 12 --live-weight 2.5 --backbone-lr 1e-5 --head-lr 1e-4

# Fine-tune mô hình ResNet34 + LBP Fusion
python scripts/fine_tune_fas.py --model fusion --epochs 12 --live-weight 2.5 --backbone-lr 1e-5 --head-lr 1e-4
```

Checkpoint mới được lưu tự động tại `checkpoints/best_baseline_finetuned.pth`.

---

## 4. Kiểm Thử Lại Sau Khi Fine-Tuning

Chạy kiểm thử lại mô hình mới trên bộ kiểm thử thực tế:

```bash
python scripts/evaluate_realworld.py --model baseline --checkpoint checkpoints/best_baseline_finetuned.pth
```

