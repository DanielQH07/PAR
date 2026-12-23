# Chạy tiếp thí nghiệm placement

Máy gốc chạy 10 lượt C4/C5 trên PA-100K. Server thứ hai chạy các lượt còn lại theo thứ tự dưới đây. Hai máy dùng cùng split UPAR, weight khởi tạo và danh sách query đã xác định.

| Scope | Công việc | Số lượt |
|---|---|---:|
| checkpoint | C4/C5 trên MetaCLIP và DINOv3, so source H, source mAP và epoch cuối | 10 |
| factorial | C18/C19, MetaCLIP, ba miền và ba seed | 18 |
| dino | C2, DINOv3, ba miền và hai seed | 6 |
| logq1 | Log-term q=1, MetaCLIP, ba miền và ba seed | 9 |
| coco | COCO fine-tune C1/C4/C5 với seed 605 và 606 | 6 |
| q025 | Log-term và whole-example q=0,25 trên MetaCLIP | 18 |

`remaining` chạy 57 lượt từ factorial tới q025. Nếu máy thứ hai đã có UPAR và weight nhưng chưa có COCO, dùng từng scope để chạy bốn nhóm UPAR trước. Các nhóm có thể chạy trên nhiều server với thư mục kết quả riêng. Mỗi GPU chạy một queue. Xem ID gốc và tham số trong [full_plan.json](placement_inputs/full_plan.json).

## Chuẩn bị đầu vào

`PLACEMENT_DATA` trỏ tới thư mục chứa:

- `ann/train/gt.csv` và `ann/val/gt.csv` đúng bản đang chạy trên máy gốc. Giữ nguyên thứ tự các dòng vì bước chấm chỉ định năm ảnh PETA theo chỉ số.
- `images/` với các đường dẫn ảnh tương đối trong hai CSV.
- `weights_own/metaclip_b16/pytorch_model.bin` cho MetaCLIP và COCO.
- `weights_own/dinov3_l16/pytorch_model.bin` cho DINOv3.

`COCO_ROOT` trỏ tới thư mục có `train2017/`, `val2017/` và hai file `instances_*2017.json` trong `annotations/`. Code tái tạo split nội bộ bằng seed 2027. Ảnh, CSV annotation theo người và weight được chuyển riêng qua kho dữ liệu đã cấp quyền. Các lượt train ở đây khởi tạo từ weight backbone. File kết quả C4/C5 của máy gốc chỉ cần ở bước gộp phân tích.

Để đối chiếu đầu vào UPAR và weight, chạy `sha256sum -c /path/to/tct3_server/placement_inputs/input.sha256` trong `PLACEMENT_DATA`.

Dùng Python tương thích với `requirements-research.txt`, PyTorch CUDA và torchvision như máy gốc. Script dùng `nvidia-smi`, `setsid`, `flock` qua Python và GNU coreutils. Chọn GPU bằng `CUDA_VISIBLE_DEVICES` theo phân bổ của server.

```bash
cd tct3_server
export PLACEMENT_DATA=/path/to/PAR-data
export PLACEMENT_PYTHON=/path/to/venv/bin/python
export PLACEMENT_OUT=/path/to/placement-results
export COCO_ROOT=/path/to/data_coco
"$PLACEMENT_PYTHON" -m pip install -r requirements-research.txt
"$PLACEMENT_PYTHON" placement_queue.py --scope remaining --list
bash run_placement.sh --scope remaining
```

Khi dừng giữa các lượt, tạo `STOP` trong thư mục kết quả. Gỡ file này trước khi chạy lại cùng scope và cùng `PLACEMENT_OUT`. Run đã có metrics và probe hợp lệ được đọc lại, run gián đoạn được giữ trong thư mục `interrupted-*` và chạy lại. Theo dõi `queue.log`, `watch.log` và `scores.csv`. Giữ `coco/*.json` và các probe COCO nếu cần chấm lại. Thời gian tham chiếu trên GPU ít bị chia sẻ cho 57 lượt khoảng 10–11 giờ. Lấy thời gian của lượt đầu trên server đích để chỉnh lịch.

## Gộp máy gốc và server

Chép `scores.csv` từ hai máy về hai đường dẫn khác nhau. Lệnh sau tính các đối chiếu đủ cặp. Nếu chạy nhiều server, truyền thêm từng `scores.csv` riêng. Nếu nhiều scope dùng chung một thư mục kết quả trên một máy, truyền CSV của thư mục đó một lần.

```bash
"$PLACEMENT_PYTHON" placement_summary.py /path/local/scores.csv /path/remote/scores.csv --output /path/merged/contrasts.csv
```

Phân tích chính dùng 38 truy vấn có đủ support và báo thêm 51 truy vấn. Với C18/C19, AP là metric chính. C18 lấy hai hệ số của C4 và hai target của C5. C19 lấy hai hệ số của C5 và hai target của C4. Khi gộp đối chiếu ba miền, dùng kết quả H của C4/C5 mới trên PA-100K và kết quả gốc của hai miền còn lại. Đối chiếu mAP và final của C4/C5 chỉ bao phủ PA-100K. Các file `placement_inputs/*.csv` chứa chỉ số gộp theo query, seed và miền.

Dự đoán và chỉ số chính đã ghi trước khi chạy. [hypotheses.md](placement_inputs/hypotheses.md)
