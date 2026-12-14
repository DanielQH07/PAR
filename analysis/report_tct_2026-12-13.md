# Kết quả TCT · 12–13/12/2026

CAPS (C7) dẫn đầu trên cả Challenge LODO và UPAR LOO. TCT match-CAPS (C12) đạt **82,15 ± 0,12 H** qua ba seed Challenge LODO. Trên UPAR LOO, CAPS đạt **82,70 ± 0,13 H**, cao hơn TCT-sym (C11a) **0,73 điểm** khi ghép cùng seed và fold. C11a thấp hơn CAPS ở cả hai seed Challenge LODO 605/606. Theo tiêu chí trong [kế hoạch TCT](../TCT_HANDOFF.md#4-thứ-tự-ưu-tiên-đã-sắp-sẵn-trong-jobs_nexttxt-140-job), kết quả ủng hộ hướng bài phân tích.

## Tiến độ và điều kiện chạy

| Ưu tiên | Nội dung | Hoàn tất |
|---|---|---:|
| P0 | Benchmark 2 và 4 worker | 2/2 |
| P1 | TCT-sym, TCT match-CAPS và Jia, seed 605/606 | 30/30 |
| P2 | Các fold còn thiếu của seed 606 và grid seed 607 | 54/54 |
| P3 | UPAR LOO theo split chính thức, seed 605/606 | 42/42 |
| P4 | Ablation TCT-F1 và prior theo sampler, seed 605/606 | 12/12 |
| **Tổng** | | **140/140** |

- P1 hoàn tất lúc **12:41 UTC ngày 12/12**. Queue kết thúc thành công lúc **02:04 UTC ngày 13/12**. Tổng thời gian các lượt thành công P1–P4 là **17,12 giờ**, với trung vị **7 phút 18 giây/fold** theo log queue. Có 25 lượt bị ngắt khi SSD dùng chung xuống dưới mức dự phòng. Các fold liên quan đều chạy lại thành công.
- MetaCLIP B/16, kích thước ảnh 256 × 128, batch train và eval 64, 1 job GPU mỗi lượt. Các fold chính dùng 4 worker. Hai benchmark cùng train 12.800 mẫu, với thông lượng quan sát lần lượt là 176 và 697 ảnh/giây. Benchmark 4 worker chạy sau benchmark 2 worker nên chênh lệch có thể chịu ảnh hưởng của cache và tải trên server dùng chung.
- Đỉnh VRAM lấy mẫu theo tiến trình PAR là **6.692 MiB (7,02 GB)**. Queue dùng 4/16 CPU logic. Dung lượng SSD sau khi chạy khoảng **10,50 GB** gồm môi trường, dữ liệu, weights gốc, log và kết quả.

## Cách đọc điểm

**H raw** là trung bình điều hòa giữa mA và instance F1 trong từng fold held-out, tại ngưỡng 0,5 trước hiệu chỉnh theo ngữ cảnh. Điểm mỗi seed là trung bình đều trên các fold Market-1501, PA-100K và PETA. Cột ± dùng độ lệch chuẩn mẫu trên điểm trung bình ba fold của từng seed.

Phần Challenge LODO dùng protocol `G1_`. Phần UPAR LOO dùng protocol `L1_` theo split train/val/test của UPAR cho ba bộ ảnh hiện có, với RAPv2 bị loại. Các con số lấy từ `prepare.raw` trong `metrics.json`, ngoại trừ CAPS Challenge LODO seed 605/606 lấy từ [kết quả đợt trước](report_2026-12-11.md).

## Challenge LODO · P1 và các mốc đối chiếu

| Cấu hình | 605 | 606 | 607 | Trung bình ± SD | Số seed |
|---|---:|---:|---:|---:|---:|
| CAPS C7 | 82,80† | 82,70† | 82,87 | 82,79 ± 0,09 | 3 |
| TCT-sym C11a, κ=0,5 | 82,05 | 81,88 | 82,18 | 82,04 ± 0,15 | 3 |
| TCT-sym C11b, κ=0,75 | 82,10 | 82,14 | — | 82,12 ± 0,03 | 2 |
| TCT match-CAPS C12 | 82,19 | 82,02 | 82,25 | 82,15 ± 0,12 | 3 |
| TCT match-CAPS C12s, symmetric | 82,14 | 81,96 | — | 82,05 ± 0,13 | 2 |
| Jia C13 | 80,84 | 80,75 | 80,68 | 80,76 ± 0,08 | 3 |

† Hai điểm lấy từ đợt trước, với độ chính xác được lưu là hai chữ số thập phân. Điểm C12 nằm giữa C11a và CAPS ở cả ba seed. Hai mốc C7 đợt trước được đối chiếu từ điểm tổng hợp đã lưu.

## Challenge LODO · Bổ sung seed 606 và grid 607

Seed 606 bổ sung sáu fold. C6 đạt **80,37** trên PA-100K và **78,26** trên PETA. C8d đạt **81,35** trên PA-100K. C9 đạt **82,43 / 73,38 / 75,65** theo thứ tự Market-1501, PA-100K, PETA, trung bình **77,15**.

| Cấu hình, seed 607 | Market-1501 | PA-100K | PETA | H trung bình |
|---|---:|---:|---:|---:|
| C0 | 81,78 | 78,84 | 76,22 | 78,95 |
| C1 | 84,21 | 77,30 | 76,20 | 79,24 |
| C2 | 84,87 | 80,87 | 79,86 | 81,87 |
| C3 | 84,61 | 80,20 | 78,93 | 81,24 |
| C4 | 64,65 | 61,13 | 53,58 | 59,79 |
| C5 | 85,19 | 81,27 | 80,15 | 82,20 |
| C6 | 83,77 | 80,53 | 77,95 | 80,75 |
| C7 | 85,53 | 82,45 | 80,64 | **82,87** |
| C8a | 84,05 | 80,40 | 78,67 | 81,04 |
| C8b | 85,12 | 80,97 | 80,27 | 82,12 |
| C8c | 85,23 | 81,37 | 80,22 | 82,28 |
| C8d | 83,80 | 81,29 | 77,99 | 81,03 |
| C9 | 82,48 | 73,46 | 75,79 | 77,24 |
| C11a | 85,11 | 81,23 | 80,20 | 82,18 |
| C12 | 85,22 | 81,14 | 80,38 | 82,25 |
| C13 | 83,81 | 80,39 | 77,85 | 80,68 |

C4 seed 607 đạt mA **76,48** và instance F1 **49,20** trung bình ba fold. Instance precision raw chỉ đạt 28–40% theo miền, cùng xu hướng với C4 seed 605 và 606 trong báo cáo trước.

## UPAR LOO chính thức · P3

| Cấu hình | H 605 | H 606 | H trung bình ± SD | mA trung bình | Instance F1 trung bình |
|---|---:|---:|---:|---:|---:|
| C0 | 78,90 | 78,90 | 78,90 ± 0,00 | 74,50 | 83,84 |
| C1 | 78,65 | 78,71 | 78,68 ± 0,04 | 82,93 | 74,91 |
| CAPS C7 | 82,80 | 82,61 | **82,70 ± 0,13** | **83,69** | 81,74 |
| C8b | 81,97 | 81,90 | 81,94 ± 0,05 | 80,59 | 83,34 |
| C8c | 82,04 | 82,05 | 82,05 ± 0,01 | 82,47 | 81,65 |
| TCT-sym C11a | 82,03 | 81,91 | 81,97 ± 0,09 | 80,68 | 83,30 |
| Jia C13 | 80,80 | 80,67 | 80,74 ± 0,09 | 77,67 | 84,05 |

## Ablation · P4

| Cấu hình | H 605 | H 606 | H trung bình ± SD |
|---|---:|---:|---:|
| C14 · TCT-F1 | 80,17 | 80,17 | 80,17 ± 0,00 |
| C15 · prior theo sampler | 82,18 | 81,81 | 82,00 ± 0,26 |

## Đầu ra để đối chiếu

Mỗi lượt trong [job list](../research/jobs_next.txt) có `metrics.json`, `validation_predictions.npz`, `probe_val.npz` và `probe.npz` trong `runs/lodo/<tag>/<fold>/` trên server. Tiến độ, các lần retry và đỉnh VRAM lấy từ `logs/tct/queue_gpu0.log`. Checkpoint sinh ra trong lượt chạy đã được dọn sau khi chấm.
