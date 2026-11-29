# Báo Cáo Kiểm Thử Thực Nghiệm 12 Kịch Bản (12-Case FAS Benchmark)

**Mục tiêu:** Kiểm thử hồi quy toàn diện trên các kịch bản thực tế phức tạp từ khuôn mặt người thật, các đòn tấn công giả mạo (print, phone replay, iPad replay), nhiễu nền, kính mắt, điều kiện ánh sáng, mờ chuyển động và nhiều khuôn mặt cùng lúc.

## Mô Hình: BASELINE

| Case # | Kịch Bản Kiểm Thử | Kỳ Vọng (Expected) | Thực Tế (Actual) | Live Prob | Spoof Prob | Latency | Đánh Giá |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Case 01 | Real Person Straight (Normal) | `LIVE` | `LIVE` | 62.7% | 37.2% | 55.5 ms | ✅ PASS |
| Case 02 | Real Person with Glasses/Reflection | `LIVE` | `SPOOF` | 33.0% | 67.0% | 14.2 ms | ❌ FAIL |
| Case 03 | Real Person in Low Light (40% Lum) | `LIVE` | `SPOOF` | 15.5% | 84.5% | 14.7 ms | ❌ FAIL |
| Case 04 | Real Person Varied Distance (SD) | `LIVE` | `LIVE` | 70.7% | 29.3% | 13.7 ms | ✅ PASS |
| Case 05 | Printed Paper Photo Attack | `SPOOF` | `SPOOF` | 5.8% | 94.2% | 14.4 ms | ✅ PASS |
| Case 06 | Static Phone Screen Photo | `SPOOF` | `SPOOF` | 5.1% | 94.8% | 14.2 ms | ✅ PASS |
| Case 07 | Phone Video Replay Attack | `SPOOF` | `SPOOF` | 6.0% | 94.0% | 14.5 ms | ✅ PASS |
| Case 08 | Laptop / iPad Screen Replay | `SPOOF` | `SPOOF` | 4.6% | 95.4% | 15.8 ms | ✅ PASS |
| Case 09 | Non-Face Clutter / Signboards | `FILTERED` | `NO_FACE` | N/A | N/A | 3.7 ms | ✅ PASS |
| Case 10 | Empty Frame (No Face) | `NO_FACE` | `NO_FACE` | N/A | N/A | 3.3 ms | ✅ PASS |
| Case 11 | Multiple Faces Present | `MULTIPLE_FACES` | `MULTIPLE_FACES` | N/A | N/A | 5.4 ms | ✅ PASS |
| Case 12 | Heavy Motion Blur Face | `FILTERED` | `FILTERED` | N/A | N/A | 3.9 ms | ✅ PASS |

**Tỷ lệ Đạt Chuẩn (Pass Rate):** `10/12` (83.3%)

## Mô Hình: FUSION

| Case # | Kịch Bản Kiểm Thử | Kỳ Vọng (Expected) | Thực Tế (Actual) | Live Prob | Spoof Prob | Latency | Đánh Giá |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Case 01 | Real Person Straight (Normal) | `LIVE` | `LIVE` | 83.5% | 16.5% | 34.3 ms | ✅ PASS |
| Case 02 | Real Person with Glasses/Reflection | `LIVE` | `UNKNOWN` | 65.4% | 34.6% | 27.9 ms | ❌ FAIL |
| Case 03 | Real Person in Low Light (40% Lum) | `LIVE` | `UNKNOWN` | 45.0% | 55.0% | 20.1 ms | ❌ FAIL |
| Case 04 | Real Person Varied Distance (SD) | `LIVE` | `LIVE` | 88.9% | 11.1% | 18.8 ms | ✅ PASS |
| Case 05 | Printed Paper Photo Attack | `SPOOF` | `UNKNOWN` | 53.6% | 46.4% | 19.5 ms | ❌ FAIL |
| Case 06 | Static Phone Screen Photo | `SPOOF` | `SPOOF` | 3.9% | 96.1% | 18.9 ms | ✅ PASS |
| Case 07 | Phone Video Replay Attack | `SPOOF` | `SPOOF` | 3.7% | 96.3% | 20.0 ms | ✅ PASS |
| Case 08 | Laptop / iPad Screen Replay | `SPOOF` | `SPOOF` | 8.4% | 91.6% | 20.1 ms | ✅ PASS |
| Case 09 | Non-Face Clutter / Signboards | `FILTERED` | `NO_FACE` | N/A | N/A | 3.2 ms | ✅ PASS |
| Case 10 | Empty Frame (No Face) | `NO_FACE` | `NO_FACE` | N/A | N/A | 3.3 ms | ✅ PASS |
| Case 11 | Multiple Faces Present | `MULTIPLE_FACES` | `MULTIPLE_FACES` | N/A | N/A | 5.5 ms | ✅ PASS |
| Case 12 | Heavy Motion Blur Face | `FILTERED` | `FILTERED` | N/A | N/A | 4.1 ms | ✅ PASS |

**Tỷ lệ Đạt Chuẩn (Pass Rate):** `9/12` (75.0%)
