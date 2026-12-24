# TCT 3 · Chạy tiếp thí nghiệm PAR trên server mới

Nhánh `Dang/tct_3` bắt đầu từ checkpoint MetaCLIP-B/16 đã fine-tune trên từng fold. 36 lượt ghép chéo với EMA 0,999 và 9 lượt trộn loss đã xong ở máy cũ. Không chạy lại các lượt đó. Bước tiếp theo là kiểm tra ảnh hưởng của EMA và thử warm-start. Chỉ dùng dữ liệu công khai đã được cấp quyền, giữ checkpoint và dự đoán từng ảnh ngoài Git.

## 1. Chuẩn bị máy đích

Linux, Bash, GNU timeout, Python có PyTorch CUDA và GPU hỗ trợ BF16. Môi trường đã kiểm tra parser và dữ liệu dùng Python 3.14, PyTorch 2.13.0+cu130, NumPy 2.4.6, pandas 3.0.6. Có thể dùng môi trường GPU sẵn có qua biến PYTHON. Nếu tạo môi trường mới, chọn wheel PyTorch phù hợp driver của máy.

~~~bash
git clone --depth 1 --single-branch -b Dang/tct_3 https://github.com/DanielQH07/PAR.git
cd PAR
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python -m pytest -q tests
./run_tct3.sh status
~~~

## 2. Chuyển đầu vào riêng

Code không tải ảnh, không chứa model hay các báo cáo. Đặt TCT_DATA trỏ tới **thư mục chứa** ann, images, weights_own và runs. Nếu bỏ trống, chương trình tìm bên trong repo. Danh sách đầy đủ đã kiểm tra có 131.118 file, khoảng 7,57 GB. Không cần sao chép toàn bộ runs. Cần đúng bộ sau.

~~~text
ann/train/gt.csv
ann/val/gt.csv
images/{Market1501,PA100k,PETA}/...
weights_own/metaclip_b16/pytorch_model.bin
runs/lodo/BB_{C7,C12all}_s{605,606,607}/{PA100k,Market1501,PETA}/best_ema.pth
runs/lodo/BB_{C7,C12all}_s{605,606,607}/{PA100k,Market1501,PETA}/probe.npz
runs/lodo/BB_C7_s605/{PA100k,Market1501,PETA}/probe_val.npz
~~~

Nếu đầu vào đã có trên máy đích, bỏ qua bước rsync. Nếu cần chuyển, trên **máy nguồn** chạy từ checkout nhánh này. Đặt SRC trỏ tới dữ liệu máy cũ. Thay đích SSH bằng máy được phép dùng dữ liệu. Đảm bảo thư mục đích đã tồn tại. Tệp danh sách có tên ảnh, chỉ lưu ngoài Git. Dùng -L để sao chép nội dung của liên kết mềm.

~~~bash
export SRC=/path/to/original/PAR
export DEST=user@server:/data/tct-input/
umask 077
list=$(mktemp)
TCT_DATA="$SRC" ./run_tct3.sh files > "$list" &&
  rsync -aL --partial --info=progress2 --files-from="$list" "$SRC/" "$DEST"
rm -f "$list"
~~~

Dùng `files --pilot-only` nếu chỉ chuyển seed 605 cho pilot. Có thể chuyển bổ sung seed 606 và 607 bằng lệnh đầy đủ sau. Không cần các file metrics cũ để train.

Để đối chiếu EMA cũ, tùy chọn sao chép riêng các file `probe.npz` từ thư mục `research_audit/week_a/runs` cũ theo cấu trúc `<seed>_<fold>_<encoder>_<head>/probe.npz`. Đặt TCT_EMA trỏ tới thư mục cha chứa 36 thư mục con này trên máy đích khi chạy summary. Nếu chưa có thì bỏ biến này.

## 3. Kiểm tra và chạy

Trên **máy đích**, dùng cùng TCT_OUT khi tiếp tục. Chừa khoảng 25 GiB cho kết quả 54 lượt và thêm khoảng 7 GiB nếu chạy BCE. Không dùng một thư mục đầu ra chung cho hai máy đang train.

~~~bash
export TCT_DATA=/data/tct-input
export TCT_OUT="$PWD/runs/tct3"
export CUDA_VISIBLE_DEVICES=0
./run_tct3.sh check
./run_tct3.sh continue
~~~

Lệnh check kiểm tra file, hash hai CSV, nhãn probe nguồn và import của train.py. Có thể chạy trên CPU. Không kiểm tra toàn bộ nội dung trọng số. Chỉ nạp checkpoint tin cậy. Dùng `check --pilot-only` và `pilot` khi chỉ có seed 605. Chạy không có đối số sẽ in kế hoạch, không khởi động train.

Để chạy nền, thay lệnh continue phía trên bằng lệnh sau. Không cần giữ kết nối SSH. Không tạo cron.

~~~bash
mkdir -p "$TCT_OUT"
nohup ./run_tct3.sh continue > "$TCT_OUT/queue.log" 2>&1 < /dev/null &
tail -f "$TCT_OUT/queue.log"
~~~

| Lệnh sau ./run_tct3.sh | Hành vi |
|---|---|
| plan | In toàn bộ câu lệnh dự kiến, gồm nhánh có điều kiện và BCE tùy chọn |
| pilot | Seed 605, P1 gồm 12 lượt reset head, P2 gồm 6 lượt giữ head C7. Khoảng 40–50 phút khi A5000 trống |
| continue | Chạy tiếp pilot còn thiếu, thêm 24 lượt P1 và 12 lượt P2 nếu qua điều kiện nguồn. Tổng 42 hoặc 54 lượt, dự trù 2 giờ 15 phút cho toàn đợt |
| bce | Đối chứng riêng 18 lượt, dùng BCE thường trên hai encoder đã khóa. Chỉ dùng khi cần so với giao thức ngắn không EMA |
| status | Đếm lượt hoàn chỉnh theo nhóm |
| summary | Chấm lại kết quả đã xong bằng CPU. Không train |

P1 và P2 cùng giữ encoder cố định, head LR 0,001, batch 64, mục tiêu 60.000 ảnh làm tròn epoch, EMA = 0. Hai head dùng C7 và C12all. P1 khởi tạo lại head, P2 tiếp tục từ head của checkpoint C7 với optimizer mới. Chỉ C12all dùng bản đồ ngưỡng theo fold trong research/tau.

P2 chỉ mở thêm seed khi chuyển sang C12all trên source-calibration đạt Late cao hơn cả giữ nguyên checkpoint C7 và tiếp tục C7, Late hơn tiếp tục C7 ở ít nhất hai miền, Early và Middle không thấp hơn checkpoint gốc quá 0,25 điểm. Quyết định dùng trung bình đều ba miền nguồn theo fold, trước khi tổng hợp điểm đích. Mã train có lưu dự đoán đích của từng lượt. Không dùng chúng để chọn lịch. P1 không phụ thuộc kết quả P2.

## 4. Dừng, tiếp tục và đọc kết quả

- Tạo `touch "$TCT_OUT/STOP"` để dừng trước lượt tiếp theo. Xóa cờ bằng `rm "$TCT_OUT/STOP"` rồi chạy lại đúng lệnh với cùng biến môi trường.
- Mỗi job có log riêng. Mặc định timeout 1.200 giây mỗi lượt, có thể đặt TCT_TIMEOUT=2400s. Lỗi sẽ dừng hàng đợi. Sửa nguyên nhân rồi chạy lại. Thư mục dở được đổi tên thành interrupted-... để giữ log và kết quả trung gian. Resume theo lượt, không resume giữa epoch.
- Chỉ bỏ qua job có DONE, metrics.json, best_ema.pth và đủ hai probe. Không trộn cấu hình mới vào TCT_OUT cũ. Không có tiến trình nền tự khởi động sau reboot.
- source_gate.csv ghi điểm nguồn của pilot. per_label.csv và summary.csv ghi điểm đích cùng joint baseline tương ứng. effects.csv ghi các tương phản P1 của khối đủ bốn ô, có thêm EMA gốc khi dùng TCT_EMA. Chỉ diễn giải sau khi đủ tất cả fold và seed cần so sánh. Một seed đủ có 51 cặp nhãn hiếm–miền cho mỗi ô.
- Đánh giá theo tỷ lệ ảnh được xem trong ba khoảng 0,1–1%, 1–10%, 10–100% và hai mốc 2%, 20%. Loại 5 dòng validation đã xác định theo đúng phiên bản CSV. Không đổi thứ tự hàng. Mã nguồn ở tct3/budget.py và tct3/runner.py.
- Kiểm tra hội tụ dài trên feature cache, Distribution-Balanced Loss và DINOv3-L là hướng sau. Chưa nằm trong hàng đợi này. Các script trong analysis/ phục vụ thí nghiệm cũ có thể cần thêm dữ liệu riêng.

## Handoff cho C4/C5, C18/C19 và các lượt tiếp theo

Xem [PLACEMENT_HANDOFF.md](PLACEMENT_HANDOFF.md) để chọn scope, cung cấp đầu vào và gộp kết quả từ hai máy.

## IJCAI reviewer follow-up

See [REVIEWER33.md](REVIEWER33.md) for the dedicated 33-run queue.
