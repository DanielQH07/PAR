# Bàn giao TCT2 · 17/12/2026 · job nhẹ: log gradient (B/16)

Mục tiêu: lặp lại phép đo gradient ở 1 seed × 1 fold hiện có. Câu hỏi: ở cùng τ_eff, C12all (trọng số
positive lớn) có bị mẫu positive chi phối gradient nhiều hơn C7/C16 không? Kết quả trên máy chính đến nay:

| Epoch | Tỉ phần gradient² từ positive, C7 | C12all |
|---|---:|---:|
| Đầu | 0,84 | 0,94 |
| Cuối | 0,65 | 0,76 |

## Job

`research/jobs_tct2.txt`: 25 job, gồm GRAD_C7, GRAD_C12all và GRAD_C16 trên ba seed và ba fold. Hàng đợi
ưu tiên seed 607, sau đó 605 rồi 606, nên dừng giữa chừng vẫn dùng được. Mỗi job là một fold B/16 khoảng
10–12 phút trên A5000, đỉnh khoảng 5,4 GB VRAM. Việc log gradient không đổi việc train (chỉ đọc `autograd.grad`).

```bash
git fetch origin && git checkout Dang/tct2
# weights: job dùng weights_own/metaclip_b16; nếu để chỗ khác thì ghi đè bằng EXTRA_ARGS (đứng cuối nên thắng)
nohup env WIN_START=always CPU_SET=0-8 THREADS=2 MIN_FREE_GB=4 \
  EXTRA_ARGS="--workers 6 --weights /duong/dan/metaclip_b16" \
  bash research/queue.sh research/jobs_tct2.txt > logs_queue_tct2.out 2>&1 &
# dừng nhẹ nhàng sau job đang chạy: touch research/STOP
```

## Lấy kết quả về

```bash
python analysis/grad_share.py        # bảng tóm tắt + analysis/grad_share.csv
tar -czf tct2_grad.tgz runs/lodo/GRAD_*/*/{metrics.json,class_accounting.json,probe.npz,probe_val.npz} analysis/grad_share.csv
```

Gửi `tct2_grad.tgz` về máy chính. File này chỉ có số liệu, không chứa ảnh. Không commit `runs/`.

## Cũng có trong nhánh

- `--caps-control {neg-target,scale}` (C16/C17) và `--log-grad-rms` trong `src/train.py`, `src/tct.py`.
- `analysis/posthoc_all.py`: audit ngưỡng cho mọi run, kể cả các run BB_/CRT_/GRAD_/E9L_.
- `analysis/coco_e8.py`: E8 trên MS-COCO, gồm feature MetaCLIP B/16 đông cứng và linear head với cùng hệ số loss. Cần khoảng 20 GB dữ liệu COCO 2017, nên chỉ chạy nếu server còn đủ SSD.
- CSV kết quả trong `analysis/`: audit, flood, tổng hợp 3 seed.
