# Bàn giao TCT · 16/12/2026

Mục tiêu: chạy treo các thí nghiệm còn thiếu của TCT (Target-Calibrated Thresholds) trên server bị giới hạn
**CPU < 30 %, VRAM < 20 GB, SSD < 30 GB**. Toàn bộ job đã sinh sẵn trong `research/jobs_next.txt`.

## Trạng thái và thứ tự tiếp tục

- Queue gốc 140/140 và bổ sung D1 24/24 đã hoàn tất. Log, điểm D1, metrics từng lượt và job bổ sung nằm trong `research/handoff/`. Các báo cáo có bảng số và liên kết tới CSV phân tích. [Báo cáo D1](docs/BAO_CAO_TCT_2026-12-15.md)
- Audit post-hoc toàn bộ chưa có CSV. Máy cũ chờ CPU hạ tải và từng bị OOM. C16/C17 chưa triển khai và chưa train. cRT, E8 và E9 còn mở. [Kế hoạch tiếp tục](docs/PLAN_TCT_2026-12-16.md)
- Chạy liên tục khi đủ tài nguyên, với VRAM tổng ≤20 GB, CPU toàn máy <30% và SSD dự án <30 GB. Nếu dùng queue, đặt `WIN_START=always`. Giữ metrics, probe và log khi dọn checkpoint.

## Khôi phục dữ liệu audit

Chuyển `/home/quanlm46/PAR-tct-probes-2026-12-16.tar` từ server cũ. File Git chỉ chứa code và kết quả dạng văn bản. Trong checkout mới với `runs/lodo` là thư mục cục bộ, giải nén từ gốc repo rồi chép metrics để queue nhận diện job đã xong.

```bash
tar -xf /path/to/PAR-tct-probes-2026-12-16.tar
mkdir -p runs/lodo
cp -a research/handoff/lodo/. runs/lodo/
```

Sau setup môi trường và `ann/train/gt.csv`, chạy audit G1 khi host đủ CPU. Script đợi CPU ở máy cũ được lưu tại `research/handoff/posthoc-resource-gate.py`. Có thể chạy trực tiếp từ gốc repo. Script viết `analysis/posthoc_all.csv` và tự dò config G1 từ probe đã chuyển. L1 cần prior và split riêng như kế hoạch.

Các mục dưới đây ghi lại cách setup và quy trình queue gốc.

## 1. Đã có gì trong nhánh này

| File | Nội dung |
|---|---|
| `src/tct.py` | threshold calculus: τ_eff của mọi loss, trọng số TCT, `tct_split` (pos/sym), `jia_weights` |
| `src/train.py` | flag TCT: `--tct-kappa`, `--tct-split {pos,sym}`, `--tct-tau-json`, `--tct-target F1`, `--tct-scope {annotated,all,effective}`, `--weight-mode {target,hard,jia}`; ghi τ_eff vào `metrics.json['tct']` |
| `src/prepare.py` | thêm tham số đường dẫn CSV (scoring không đổi) để chấm được split LOO chính thức |
| `src/make_upar_loo.py` | sinh split **UPAR LOO chính thức** (bỏ RAP2) vào `ann_loo/` |
| `research/queue.sh` | hàng đợi 1 GPU: watchdog, chạy lại, `{fold}` trong args, giới hạn CPU/threads/disk, cửa sổ giờ |
| `research/tct_grid.sh` | sinh job; `bash research/tct_grid.sh next > research/jobs_next.txt` |
| `research/tau/*.json` | τ_eff của CAPS (C7) và F* (C0) theo fold, dùng cho C12/C14 |
| `analysis/` | `tau_table.py`, `threshold_audit.py`, `paper_numbers.py`, `label_shift.py` (BCTS+EM), `make_tau_json.py`, kết quả CSV/JSON seed 605/606 |
| `tests/test_tau.py` | 57 test (calculus, TCT, sym, Jia). Chạy `pytest -q tests/` |

Tương thích ngược: khi không bật flag mới, loss và scoring giữ nguyên như code cũ.

## 2. Setup trên server mới (≈ 10–12 GB SSD)

```bash
git clone https://github.com/DanielQH07/PAR.git && cd PAR && git checkout Dang/tct-handoff-2026-12-16
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # ~5 GB
pip install -r requirements-research.txt
# dữ liệu (~1.9 GB ảnh; xoá các .zip sau khi giải nén để tiết kiệm ~0.6 GB)
git clone https://github.com/speckean/UPAR-Challenge-2027.git ../upar2027_official
(cd ../upar2027_official && python download_datasets.py --data-dir "$OLDPWD/data/public")
ln -s ../upar2027_official/data/annotations/task1 ann
ln -s data/public images
python src/download_weights.py metaclip                      # weights_own/metaclip_b16 (~0.6 GB)
# split UPAR LOO chính thức: cần dataset_all.pkl của UPAR (repo speckean/upar_dataset)
git clone https://github.com/speckean/upar_dataset.git data/rapv2/upar_reference
python src/make_upar_loo.py                                  # -> ann_loo/
pytest -q tests/                                             # 57 passed
```

Kiểm tra nhanh trước khi treo:
`ls images/Market1501 images/PA100k/release_data/release_data images/PETA/images | head`,
`nvidia-smi`, `nproc`, `df -h .`.

## 3. Chạy treo với giới hạn tài nguyên

```bash
# CPU < 30 %: chọn CPU_SET = khoảng 30 % số core (ví dụ máy 32 core -> 0-8), workers = số core đó - 1
nohup env WIN_START=always CPU_SET=0-8 THREADS=2 EXTRA_ARGS="--workers 6" MIN_FREE_GB=4 \
  bash research/queue.sh research/jobs_next.txt > logs_queue.out 2>&1 &
tail -f logs/tct/queue_gpu0.log
touch research/STOP          # dừng êm sau job đang chạy
```

- **VRAM:** B/16 256×128 batch 64 dùng khoảng 5.3 GB, an toàn dưới 20 GB. Chạy 1 job/GPU; GPU không phải nút thắt, CPU mới là nút thắt.
- **CPU:** `CPU_SET` khoá job vào số core cho phép (taskset). `EXTRA_ARGS` đứng sau cùng nên ghi đè `--workers` của mọi job, **kể cả 2 job BENCH**: muốn so tốc độ w2/w4 thì chạy BENCH trước mà không đặt `EXTRA_ARGS`.
- **SSD:** mỗi job để lại khoảng 14 MB (`metrics.json`, `probe.npz`, `probe_val.npz`, `validation_predictions.npz`). Checkpoint `.pth` khoảng 345 MB bị xoá ngay sau job (KEEP = 0). 140 job tốn khoảng 2 GB. Queue tự dừng khi ổ còn ít hơn `MIN_FREE_GB`.
- Có cửa sổ giờ (ví dụ 07:30–16:00): bỏ `WIN_START=always`, đặt `WIN_START=07:30 WIN_END=16:00`, rồi chạy `END=16:00 bash research/day_end.sh &`.

## 4. Thứ tự ưu tiên (đã sắp sẵn trong `jobs_next.txt`, 140 job)

Thời gian ước theo RTX A5000 với 4 worker: khoảng 9–10 phút/job. Trên server bị giới hạn CPU có thể chậm 1.5–2×, nên xem kết quả BENCH trước rồi mới ước lại.

| Ưu tiên | Job | Số job | Giờ GPU (A5000) | Trả lời câu hỏi |
|---|---|---|---|---|
| P0 | `BENCH_w2`, `BENCH_w4` (12.8k mẫu) | 2 | 0.1 | tốc độ ảnh/s dưới giới hạn CPU, để chọn `--workers` |
| **P1** | C11a/C11b **TCT-sym** (κ 0.5 / 0.75), C12/C12s **TCT-match-CAPS**, C13 **Jia weight**; seed 605 + 606 | 30 | ~5 | Phần CAPS hơn TCT có phải do độ lớn gradient (I6)? Baseline PAR chuẩn kẹt ở τ ≥ 0.27 |
| P2 | seed 606 còn thiếu (C6 ×2, C8d ×1, C9 ×3) + **seed 607** cho 16 config | 54 | ~9 | Bảng chính mean ± std 3 seed |
| P3 | **L1_** UPAR LOO chính thức: C0, C1, C7, C8b, C8c, C11a, C13; seed 605 + 606 | 42 | ~7.5 | So được với bảng 3 của paper UPAR (ConvNeXt-B: mA 75.4, F1 84.2) |
| P4 | C14 TCT-F1 (τ = F*/2), C15 prior theo sampler; seed 605 + 606 | 12 | ~2 | ablation |

Tổng khoảng 24 giờ GPU trên A5000. **Nếu chỉ có 1 đêm thì chạy P0 + P1.** Thứ tự trong file đã như vậy.
Nếu P1 cho thấy C11a (TCT-sym) ≥ C7 (CAPS) ở cả 2 seed thì giữ hướng (b) "bài phương pháp". Nếu không thì chuyển sang hướng (a) "bài phân tích".

## 5. Gửi kết quả về / phân tích (CPU, chạy ở máy nào cũng được)

```bash
# chỉ cần các file nhỏ (~14 MB/job), không cần .pth
rsync -av --include='*/' --include='metrics.json' --include='*.npz' --include='class_accounting.json' \
  --exclude='*' runs/lodo/ <máy-phân-tích>:PAR/runs/lodo/
python analysis/threshold_audit.py --seeds 605 606 --configs C0 C1 C2 C5 C7 C8b C8c C11a C12 C13 --out analysis/threshold_audit_next.csv
python analysis/label_shift.py --seeds 605 606 --configs C0 C1 C7 C8b C11a --out analysis/label_shift_next.csv
python analysis/label_shift.py --prefix L1 --seeds 605 --configs C0 C7 C8b --out analysis/label_shift_L1.csv
```

## 6. Ghi chú quan trọng cho paper (đã kiểm 11–12/12/2026)

- **Held-out của LODO hiện tại:** ảnh held-out của PA100k và PETA **trùng đúng split test chính thức của UPAR**. Market1501 held-out = test chính thức + val chính thức (16,458 = 13,093 + 3,365). "Source-val" hiện là ảnh test chính thức của 2 domain nguồn. Protocol `L1_` thì dùng đúng val/test chính thức.
- **Baseline label-shift (BCTS + EM, `analysis/label_shift_s605_606.csv`):** EM ước lượng prior đích tốt hơn khoảng 2× (sai số trung bình 0.064 → 0.038), nhưng H giảm. Ví dụ C8b: chỉ chỉnh ngưỡng trên source-val được 82.35, thêm EM còn 80.90. Nguyên nhân là posterior calibrate trên source không còn đúng trên domain đích (covariate shift), nên TCT-shift kiểu EM không giúp.
- Kết quả hiện có (seed 605/606, ngưỡng 0.5): TCT chọn κ trên source-val 82.03 / 82.03; CAPS 82.80 / 82.70; chỉnh ngưỡng post-hoc tốt nhất 82.57 / 82.50.
