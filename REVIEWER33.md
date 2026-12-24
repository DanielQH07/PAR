# 33 lượt bổ sung cho IJCAI

Dùng nhánh `Dang/tct3` và chạy `run_reviewer33.sh`. Queue dùng ba fold PA100k, Market1501 và PETA. Các lượt khởi tạo từ backbone, dùng split và lịch huấn luyện của panel placement.

| Thứ tự | Cấu hình | Backbone | Seed | Số lượt |
|---|---|---|---|---:|
| 1–9 | SmoothBCE, ε=0,1, q=0, w=1 | MetaCLIP-B/16 | 605, 606, 607 | 9 |
| 10–15 | SmoothBCE, ε=0,1, q=0, w=1 | DINOv3-L/16 | 605, 606 | 6 |
| 16–33 | TargetNeg và TargetPos, ε=0,1, q=0,75 | MetaCLIP-B/16 | 605, 606, 607 | 18 |

SmoothBCE tắt logit adjustment và cap. Hai lượt hybrid giữ hệ số C5, tức `s_pos=w` và `s_neg=1`. TargetNeg thay target âm thành `0.05*w/(0.05*w+0.95)`, giữ target dương 0,95. TargetPos thay target dương thành `0.95*w/(0.95*w+0.05)`, giữ target âm 0,05. Dùng C5 và C19 làm hai góc còn lại khi phân tích.

## Cài đặt và kiểm tra đầu vào

```bash
git fetch origin
git switch Dang/tct3
git pull --ff-only origin Dang/tct3

export PLACEMENT_DATA=/path/to/UPAR-data
export PLACEMENT_PYTHON=/path/to/venv/bin/python
export PLACEMENT_OUT=/path/to/results/reviewer33
export CUDA_VISIBLE_DEVICES=0

"$PLACEMENT_PYTHON" -m pip install -r requirements-research.txt
bash run_reviewer33.sh --list
bash run_reviewer33.sh --check
```

Với bản clone mới, dùng `git clone --branch Dang/tct3 https://github.com/DanielQH07/PAR.git`. Venv cần PyTorch và torchvision tương thích CUDA. Chọn GPU theo phân bổ thực tế. Dự trù khoảng 14 giờ trên A5000 theo log gần nhất và 30 GB trống cho thư mục kết quả.

`PLACEMENT_DATA` cần có `ann/train/gt.csv`, `ann/val/gt.csv`, `images/`, `weights_own/metaclip_b16/pytorch_model.bin` và `weights_own/dinov3_l16/pytorch_model.bin`. Dùng đúng snapshot đối chiếu với `placement_inputs/input.sha256`. Script kiểm tra hash của hai CSV và hai weights, cùng đường dẫn từng ảnh. Chuyển dữ liệu và weights riêng qua kho đã cấp quyền. Các probe NPZ là đầu ra được tạo trong lượt chạy. Không cần probe, checkpoint C4/C5/C19 hay dữ liệu COCO để bắt đầu.

## Chạy và gửi kết quả

Chạy lệnh sau trong tmux sau khi đặt các biến ở trên.

```bash
bash run_reviewer33.sh
```

Dùng `tail -f "$PLACEMENT_OUT/queue.log"` để xem tiến độ. `watch.log` ghi CPU, VRAM và dung lượng. Queue chạy tuần tự và giữ probe của ba checkpoint H, mAP và epoch cuối. Queue xong khi log có `complete reviewer33` sau 33 lượt đã xác thực.

Để dừng giữa hai lượt, tạo `"$PLACEMENT_OUT/STOP"`. Khi chạy tiếp, xóa đúng file STOP và chạy lại cùng lệnh với cùng thư mục output. Lượt hợp lệ được đọc lại, lượt thiếu probe hoặc kết quả lỗi được giữ ở thư mục `interrupted-*` để chẩn đoán rồi chạy lại.

Gửi `scores.csv`, `plan.json`, `queue.log` và các thư mục run có `metrics.json`, `class_accounting.json`, `probe.npz`, `probe_val.npz` và probe trong `map/`, `final/` về kho nội bộ. CSV đủ tính AP từng query và hiệu số ghép cặp. Probe cần cho bootstrap và phân tích source validation. Gộp với panel cũ theo backbone, seed, fold, query và quy tắc chọn checkpoint.
