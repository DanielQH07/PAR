# Server 2 · UPAR Head-PT · seed 605

Pilot hoàn thành 9/9 lượt ngày 25/12/2026 sau khoảng 10 phút 17 giây. Trích đặc trưng từ MetaCLIP-B/16 pretrained đóng băng, huấn luyện head trên hai miền nguồn và chọn epoch theo mAP validation nguồn. Dùng CSV UPAR cục bộ và loại toàn bộ bản ghi của miền giữ lại khỏi train và validation. Bảng ghi tên loss của head, trong đó C7 là cấu hình loss của head trên đặc trưng pretrained.

| Miền giữ lại | C7 | SmoothBCE | C0 |
|---|---:|---:|---:|
| PA100k | 54,87 | 48,21 | 46,15 |
| Market1501 | 53,73 | 51,59 | 49,67 |
| PETA | 54,62 | 53,08 | 51,42 |
| Trung bình đều | 54,40 | 50,96 | 49,08 |

Tất cả điểm là source-val mAP trên thang 0–100. Cả 9 head chọn epoch 10. Bảng [source.csv](source.csv) đã sửa lỗi nhân thêm 100 trong log ban đầu. [pilot.py](pilot.py) là script đã sửa, cần đặt PYTHONPATH trỏ đến vlm_preserve_pilot/src và chạy từ thư mục làm việc riêng để lưu cache cục bộ.

Pilot dùng split từ CSV cục bộ vì Server 2 thiếu manifest chuẩn của Server 1. Exp 2/3 vẫn cần manifest và checkpoint fine-tuned cho WiSE-FT, fusion và đánh giá held-out. Exp 4 chưa chạy vì Server 2 thiếu COCO 2017.
