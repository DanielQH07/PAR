# Kế hoạch đăng ký GPU cho CAPS · 07/12/2026

Ước tính cho lượt xác nhận UPAR. Đăng ký **1 × RTX A5000 24 GB trong 2 giờ 30 phút**. Đây là thời lượng đề xuất.

## Công việc trước slot · CPU

- Đối chiếu định nghĩa instance F1, cách gộp điểm giữa các miền và mask thuộc tính với scorer của ban tổ chức nếu lấy được. Chạy lại scorer trên prediction seed 605. Ghi rõ sai khác hoặc giới hạn nếu chỉ có scorer local. Nếu thay đổi mask dùng trong loss, tính lại phạm vi số run trước khi so sánh với seed cũ.

## UPAR, ngân sách 150 phút

Chạy lại đúng recipe MetaCLIP-B/16 từ q1_next_v3, batch 64, ảnh 256 × 128, 180.000 mẫu fine-tuning. Hai loss CAPS c = 0.38 và outer, hai seed còn thiếu 606 và 607, ba miền. Tổng 12 run, xếp thành từng cặp cùng seed và miền. Ưu tiên PA-100K, sau đó PETA, Market-1501. Hoàn thành seed 606 trước 607. Mỗi run lưu checkpoint, source development summary và probe held-out trước khi sang run khác.

| Thời gian thực đo từ log seed 605 (phút) | Market-1501 | PA-100K | PETA | Ba fold |
|---|---:|---:|---:|---:|
| CAPS | 9.37 | 9.60 | 8.83 | 27.80 |
| Outer | 8.45 | 9.58 | 8.80 | 26.83 |

Dự kiến 2 × (27.80 + 26.83) = **109.3 phút**. Cộng 25% cho biến động tải và I/O được 136.6 phút. Slot 150 phút có thêm khoảng 13 phút cho khởi động, kiểm tra đầu ra và dừng. Dành khoảng 5 GiB cho 12 checkpoint và prediction. Dùng seed 605 có sẵn để báo H raw chính, H sau contextual calibration phụ, chênh lệch CAPS trừ outer theo cặp ở từng miền và từng seed.

## Lịch treo và giới hạn

Đặt giờ dừng riêng cho queue, chừa 10 phút trước khi hết slot. Trước mỗi run, đối chiếu thời gian còn lại với ETA tính cả lưu kết quả.

Pilot KD và các đợt phase2, phase2b/c/d đã có dấu hoàn tất. Các job teacher và student này không nằm trong ngân sách.

Nguồn đo trong workspace gồm [log UPAR seed 605](runs/q1_next_v3) và [bảng so sánh UPAR](benchmark_comparison.md).
