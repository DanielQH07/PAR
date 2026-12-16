# TCT · Đánh giá tiến độ nghiên cứu ngày 15/12/2026

**Đề xuất chốt hướng (a) ở mục 9.5.** Đóng góp trung tâm là dự báo và kiểm chứng sự suy giảm ở ngưỡng suy luận 0,5 khi đặt trọng số lên target đã làm trơn. TCT cung cấp cách thiết kế loss theo ngưỡng mong muốn. Hiện có đủ số liệu để viết phần lý thuyết và kết quả chính trên UPAR. Độ khái quát ngoài UPAR và phạm vi của kết luận về biểu diễn còn mở.

Tài liệu đối chiếu là [báo cáo tiến độ, bản 12/12](../docs/BAO_CAO_TCT.pdf), [kết quả 140 lượt](report_tct_2026-12-13.md) và các bảng bên dưới. Trong workspace hiện tại chưa thấy bản thảo main.tex, main.pdf và bảng Excel ở phụ lục PDF. Đánh giá này tập trung vào bằng chứng thực nghiệm và cấu trúc lập luận. Chưa thẩm định đầy đủ tính mới qua tổng quan tài liệu.

## Kết quả theo câu hỏi nghiên cứu

| Câu hỏi trong PDF, tr. 1–2 | Kết quả đến ngày 15/12 | Phạm vi có thể viết |
|---|---|---|
| RQ1 · Đóng công thức và dự báo lỗi | 57 test toàn repo pass. Dự báo đúng 31/34 cảnh báo ở seed 605 và 32/34 ở 607 khi gộp C1 và C4 | Kết quả mạnh cho các loss đã kiểm tra. Phân biệt nghiệm rủi ro có điều kiện với dự đoán của mạng hữu hạn. |
| RQ2 · Thiết kế ngưỡng trước | Trên D1, C8b và C8c trung bình 82,01 và 82,10 H. Hard-weight C2 và C5 đạt 81,85 và 82,14 | κ có ý nghĩa điều khiển trade-off. Lợi thế so với chỉnh số mũ q chưa rõ. |
| RQ3 · Thắng post-hoc trên miền mới | Seed 607, κ chọn theo H source-val từng fold cho C8b/C8c/C8c, H 82,24. C8a + κ post-hoc đạt 82,68 và CAPS đạt 82,87 | TCT chưa đạt tiêu chí hơn cả CAPS và post-hoc ít nhất 0,3 H ở cả hai seed 605/606. |

### Đối chiếu các thí nghiệm ở mục 7.2

| Mục | Trạng thái | Kết quả hoặc phần còn thiếu |
|---|---|---|
| E1, E2 | Đã chạy | H raw 605/606 của C11a là 82,05/81,88, C11b 82,10/82,14, C12 82,19/82,02 và C12s 82,14/81,96. Mốc CAPS là 82,80/82,70. |
| E3 | Một phần | TCT-F1 đạt 80,17. TCT + cap chưa có thí nghiệm riêng. |
| E4, E5, E6 | Đã có Jia và BCTS + EM. Nhóm đã gác E6 | C13 đạt 80,76 trung bình ba seed. EM giảm H trong bảng 4.4. Kết quả một mình chưa xác định nguyên nhân là covariate shift. |
| E7 | Hoàn tất danh sách bổ sung | P2 đủ 54 lượt. Trên máy hiện tại còn thiếu số từng fold C6/Market1501 và C8d/Market1501, PETA của seed 606 trong các bảng cũ. Chưa thể tái tạo toàn bộ grid ba seed từ các file này. |
| D1-L | Đủ 42 lượt | CAPS 82,70, C8c 82,05, C11a 81,97. C7 thắng C11a cả 6 cặp. D1-L dùng split chính thức của ba miền, bỏ RAPv2. Hai miền có ảnh test trùng D1, miền Market là tập con. |
| E8, E9 | Chưa thấy kết quả | Cần một protocol bổ sung có bộ nhãn riêng và một backbone khác. D2 bốn miền phụ thuộc quyền truy cập RAPv2. |
| Stage 2, mục 3.3 | Chưa thấy kết quả | C9b, C10 và cRT còn mở. C15 dùng prior theo sampler đạt 82,00 trên 605/606. C10 cần --tct-scope all. cRT cần tạo lại checkpoint C4. |

## Ba kiểm tra ảnh hưởng tới lập luận chính

### 1. Chuẩn hóa định nghĩa flood trước khi đưa lên abstract

Theo [paper_numbers.py](paper_numbers.py), cảnh báo dùng τ_eff ≤ 0. Sự kiện thực nghiệm là tỷ lệ dự đoán dương >90%, loại những thuộc tính đã vượt 90% ở C0 cùng fold. Đơn vị đếm là (cấu hình, fold, thuộc tính). Cột predicted_flood trong [tau_table_D1.csv](tau_table_D1.csv) dùng ngưỡng rộng hơn, tạo 53 cảnh báo cho C1+C4.

| Seed | C1 đúng / cảnh báo | C4 đúng / cảnh báo | Gộp | Cảnh báo sai | Flood ngoài dự báo |
|---|---:|---:|---:|---:|---:|
| 605 | 3/3 | 28/31 | 31/34 | 3 | 0 |
| 607 | 3/3 | 29/31 | 32/34 | 2 | 0 |

Seed 605 lấy từ [bảng H1](paper_numbers_s605.json). Seed 607 tính từ probe và τ_eff trong metrics. Với 607, 5 cảnh báo đúng nằm ở cột có 0 nhãn dương held-out, vốn bị scorer loại. Giới hạn vào cột được chấm còn 27/29. Seed 606 có báo cáo tổng hợp cũ, cần probe để kiểm tra lại cùng quy tắc. Tránh viết “0 báo động sai” và “C4 31/34” như tr. 1, 8. Khi τ_eff = 0 và posterior thật bằng 0, nghiệm đúng bằng 0,5, nên ghi rõ quy tắc xử lý hòa.

### 2. Đối chứng cùng một mạng, chỉ đổi ngưỡng

| Seed | C4 raw | C4 offset chung | C4 ngưỡng từng thuộc tính | C5 raw |
|---|---:|---:|---:|---:|
| 606 | 60,10 | 68,99 | 82,58 | 82,06 |
| 607 | 59,79 | 68,29 | 82,54 | 82,20 |

Ngưỡng được chọn trên hai miền nguồn bằng [threshold_audit.py](threshold_audit.py). Với 607, giữ nguyên logits và thay ngưỡng từng thuộc tính phục hồi 22,76 điểm H. Đây là bằng chứng trực tiếp cho H3 trong trường hợp C4. C5 đạt gần mức này với ngưỡng suy luận cố định. C2 hơn C3 lần lượt 0,37, 0,38 và 0,62 điểm theo seed 605–607, vượt biên 0,3 của giả thuyết tương đương. Việc LS giữ nguyên ngưỡng lý thuyết trong hard mode vẫn tương thích với kết quả này.

Nguồn gồm [audit 605](threshold_audit_s605.csv), [606 phần 1](threshold_audit_s606_partial.csv), [606 phần 2](threshold_audit_s606_part2.csv), [audit 607 mới](threshold_audit_review_s607.csv) và [audit 607 trước đó](posthoc_607.csv). Lệnh tái tạo bảng mới từ thư mục gốc:

```bash
.venv/bin/python analysis/threshold_audit.py --seeds 607 --configs C4 C5 C1 C2 C8a C8b --out analysis/threshold_audit_review_s607.csv
```

H của từng chiến lược được tính trên held-out. Khi chọn kết quả chính, cố định danh sách baseline và chọn siêu tham số theo source-val. Báo cáo giá trị tốt nhất sau khi xem nhiều kết quả held-out như so sánh thăm dò. Oracle dùng nhãn đích và hai vòng tối ưu tọa độ nên chỉ là mốc tham khảo.

### 3. Phân biệt ngưỡng, thứ hạng và biểu diễn

| D1, seed 607 | H raw | Macro ROC-AUC | Macro AP |
|---|---:|---:|---:|
| C4 | 59,79 | 91,88 | 65,50 |
| C5 | 82,20 | 92,41 | 63,91 |
| CAPS C7 | 82,87 | 91,79 | 65,59 |
| Match-CAPS C12 | 82,25 | 92,29 | 64,31 |

Tính ROC-AUC và average precision từ logits held-out, trung bình đều trên thuộc tính có cả hai lớp rồi trên ba miền. C12 hơn C7 về ROC-AUC và thấp hơn về AP trên cả ba miền. Chỉ số ranking phụ thuộc tiêu chí. Cả hai đều đo đầu ra của hệ thống, chưa trực tiếp đo chất lượng backbone.

Ở 607, τ_eff của C7 và C12 khớp tới 1,11 × 10⁻¹⁶. C7 khởi tạo bias bằng prior all, C12 bằng annotated. So với C7 có 1, 6 và 5 prior khác nhau trên Market1501, PA100k và PETA. Dùng cùng file τ và --tct-scope all cho C12 để kiểm soát biến này. C12s có H thấp hơn C12 ở cả 605 và 606. Chưa đủ cơ sở quy phần dư riêng cho độ lớn gradient.

Ở tr. 8, mốc “chênh 5,5 mA tại F1 = 82” cần tính lại. Trong 61 offset seed 605, F1 tối đa của C1, C4, C6, C8d, C9 lần lượt chỉ khoảng 80,4, 60,1, 78,8, 79,1 và 79,5. Hàm np.interp trả điểm biên ngoài miền. Với tiêu chí khác là max mA khi F1 ≥ 82 trên grid cũ, 8 cấu hình có nghiệm, khoảng mA 78,69–83,42. Nên dùng frontier Pareto, đánh dấu các cấu hình không đạt mốc và nêu rõ cách gộp fold. [Frontier 607 theo fold](frontier_607.png) cho thấy C7 hơn C12 khoảng 2,25 mA trên PA100k tại mức F1 tối thiểu của C7, còn PETA chênh −0,07.

## Thứ tự trước khi nộp

1. Viết trước RQ1 và thí nghiệm phục hồi C4. Sửa bảng flood và frontier. Ghi rõ ngưỡng tối ưu theo phân phối train có sampler, giả định hệ số cho quyết định tăng theo posterior, và tính heuristic của nội suy κ cho H. Nêu CAP 0,38 từng được chọn trên D1. Tránh suy ra ý nghĩa thống kê từ hai seed.
2. Ưu tiên E8. Khóa protocol và bộ cấu hình C0/C1/C2/C4/C5/C7/C8c trước khi xem test. PA100k gốc 26 thuộc tính kiểm tra thay đổi bộ nhãn và split, có chồng lặp ảnh với UPAR. Nếu được phép dùng RAPv2, ưu tiên thêm miền ảnh mới.
3. Khôi phục probe cũ trước khi train lại. Bổ sung các fold thiếu cho bảng nhiều seed, kiểm tra AUC/AP và flood trên cùng tập thuộc tính. Với ngân sách còn lại, chạy E9 trên các cặp chẩn đoán rồi kiểm soát prior cho C12, tùy trọng tâm bài.
4. Đối chiếu lịch [IJCAI 2027 Main Track](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/). Abstract ngày 04/01 và full paper kèm appendix ngày 11/01 lúc 23:59 AoE, tương ứng 11:59 UTC ngày 05/01 và 12/01. Thân bài tối đa 7 trang và tối đa 2 trang tài liệu tham khảo.
