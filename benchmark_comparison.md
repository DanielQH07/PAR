# CAPS · Bảng đối chiếu ngày 06/12/2026

## UPAR · public validation, MetaCLIP-B/16

| Loss | Seeds | Market1501 | PA100k | PETA | Mean H (%) |
| --- | --- | --- | --- | --- | --- |
| Smooth | 3 | 88.10 | 82.83 | 82.91 | 84.62 ± 0.15 |
| Hard | 3 | 87.29 | 86.54 | 87.96 | 87.26 ± 0.07 |
| Outer | 3 | 88.05 | 86.91 | 88.17 | 87.71 ± 0.04 |
| CAPS | 3 | 88.45 | 87.92 | 87.86 | 88.08 ± 0.05 |
| ASL | 1 | 84.64 | 83.19 | 84.35 | 84.06 |
| Clip19 | 1 | 87.95 | 84.27 | 84.16 | 85.46 |

Checkpoint chọn trên cùng public validation. Scorer local và mask suy ra từ nhãn dương cần kiểm chứng trước khi gửi bài. Chưa xác minh số ngoài nhóm dùng chính xác giao thức development này.

## UPAR · LODO validation, giữ nguyên miền đích cho đánh giá

| Model | Market1501 | PA100k | PETA | Mean H (%) |
| --- | --- | --- | --- | --- |
| standard raw | 84.12 | 78.45 | 77.04 | 79.87 |
| standard cc | 85.47 | 80.37 | 80.70 | 82.18 |
| outer raw | 84.65 | 80.90 | 80.27 | 81.94 |
| outer cc | 84.50 | 80.76 | 79.43 | 81.56 |
| caps raw | 85.47 | 82.38 | 80.64 | 82.83 |
| caps cc | 85.30 | 81.80 | 80.81 | 82.64 |
| UniQuery (bài gốc) | 86.39 | — | 82.54 | — |

Các dòng local dùng MetaCLIP-B/16 seed 605. CC là contextual calibration. UniQuery dùng hai encoder và chỉ báo cáo hai fold, điểm là mốc tham khảo cho đến khi kiểm chứng scorer. [UniQuery, bảng 1](https://borowiecki.dev/pdf/2610.33639)

## UPAR · LODO toàn miền train + val

| Model | Market1501 | PA100k | PETA | Mean H (%) |
| --- | --- | --- | --- | --- |
| S0 MobileCLIP2-B (present) | 84.32 | 79.18 | 79.08 | 80.86 |
| DINOv3-L standard raw | 82.33 | 77.66 | 77.52 | 79.17 |
| DINOv3-L capped raw | 85.52 | 84.98 | 80.95 | 83.82 |
| CAPS DINOv3-L + PE-Core L/14 | 86.17 | 85.87 | 82.06 | 84.70 |

S0 lấy từ kd_pilot/results/s0_only.json. Ba dòng DINOv3 lấy từ bảng 2 bản thảo. Fold dùng cả ảnh train và val của miền giữ lại để đánh giá.

## UPAR 2027 Track 1 · hidden test

| Hệ thống | H (%) | Nguồn |
| --- | --- | --- |
| thanhnguyen · #1011235 | 80.2336 | Cao nhất trong snapshot Codabench |
| UniQuery | 80.01 | Bảng 5 |
| MetaCLIP + PE-Core | 79.93 | Bản thảo bảng 1 |
| CAPS DINOv3-L + PE-Core | 79.62 | Bản thảo bảng 1 |
| CLIP-L/14 Siddiqui et al. | 78.56 | Submission 1007093 |

Điểm lịch sử. Chênh lệch nhỏ giữa các lần submit chưa có khoảng tin cậy. [Codabench API](https://www.codabench.org/api/leaderboards/20317/) · [UniQuery](https://borowiecki.dev/pdf/2610.33639) · [Siddiqui et al.](https://github.com/FarrukhSiddiqui/farrukh-upar2027-track1-submission)
