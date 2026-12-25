# Reviewer33 · MetaCLIP B/16 · 25/12/2026

Đã xác thực 27/27 lượt MetaCLIP ở commit 2519833. Mỗi cấu hình gồm ba seed 605–607 và ba miền PA100k, Market1501, PETA. Sáu lượt DINOv3-L trong plan.json được hoãn.

| Cấu hình | H raw | H CC | AP (H) | AP (map) | AP (final) |
|---|---:|---:|---:|---:|---:|
| SmoothBCE | 79.173 | 78.999 | 48.661 | 48.763 | 48.661 |
| TargetNeg | 59.273 | 66.130 | 47.435 | 47.445 | 47.435 |
| TargetPos | 81.795 | 82.013 | 47.840 | 47.840 | 47.840 |

Điểm trên thang 100. H là trung bình đều 9 lượt từ [runs.csv](runs.csv). AP là trung bình đều 153 quan sát nhãn–miền–seed cho từng cách chọn checkpoint, gồm cả hai giá trị strict. [scores.csv](scores.csv) có 1.377 dòng để phân tích ghép cặp.

Pilot mất 11 phút 56 giây. Đợt tiếp theo chạy từ 22:32:29 UTC ngày 24/12 đến 02:33:35 UTC ngày 25/12. Queue xác thực lại pilot khi resume nên log có hai dòng validated cho lượt đầu.

Giới hạn CPU 4/16 lõi. Đỉnh lấy mẫu của nhóm tiến trình là 19,71% CPU và 7.042 MiB VRAM. [watch.log](watch.log) ghi giờ, CPU (%), VRAM (MiB), dung lượng output (byte) và trạng thái tạm dừng. Bộ giám sát và bộ lọc MetaCLIP được điều chỉnh cục bộ.

Mỗi lượt có log train, metrics.json và class_accounting.json. Đường dẫn thư mục người dùng được thay bằng $HOME. Probe theo ảnh lưu trên máy chạy trong $HOME/baseline_runs/reviewer33/.
