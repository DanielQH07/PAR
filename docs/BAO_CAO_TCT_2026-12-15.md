# TCT · Từ ngưỡng ngầm trong weighted BCE đến hiện tượng dự đoán dương hàng loạt

**Báo cáo nghiên cứu ngày 15/12/2026 · Cập nhật đến đợt D1 kết thúc ngày 15/12 và audit CPU tiếp theo · Nhánh Dang/tct**

Bản cập nhật của [báo cáo ngày 12/12](BAO_CAO_TCT.pdf). Các điểm dưới đây dùng thang 0–100. Bảng D1 chính dùng kết quả CAPS chạy lại trên server mới để có đủ logits cho phân tích ghép cặp.

## 1. Quyết định cho paper

**Chọn hướng (a) trong mục 9.5 của PDF.** Câu hỏi trung tâm là khi nào sự kết hợp giữa trọng số lớp và label smoothing làm mô hình dự đoán dương hàng loạt ở ngưỡng 0,5, và có thể phục hồi bao nhiêu bằng cách sửa loss hoặc ngưỡng suy luận. TCT là công cụ để thiết kế ngưỡng và kiểm tra cơ chế này.

Kết quả then chốt là C4 ở seed 607. Với cùng logits, H tăng từ **59,79 lên 82,54** khi chọn ngưỡng từng thuộc tính trên validation nguồn. Đổi cách nhân trọng số khi train cho C5 đạt **82,20** với ngưỡng cố định. Seed 606 lặp lại cả hai kết quả. Điều này cho thấy một điểm H rất thấp có thể che khuất khả năng phân biệt còn hữu ích của mô hình.

Điều kiện của hướng (b) là vượt cả CAPS và post-hoc ít nhất 0,3 H ở hai seed 605 và 606. Các biến thể đã thử đều chưa đạt. TCT match-CAPS (C12) kém CAPS trung bình 0,62 H qua ba seed dù khớp ngưỡng lý thuyết. Khi đồng nhất prior khởi tạo với CAPS, C12all vẫn thấp hơn 0,62 H. Phần chênh lệch còn lại chưa được quy về riêng hình dạng loss hay backbone.

## 2. Ba câu hỏi nghiên cứu

| Câu hỏi | Mức bằng chứng | Kết luận hiện tại |
|---|---|---|
| RQ1 · Có thể dự báo ngưỡng và lỗi từ loss? | Mạnh trên D1 | Công thức xác định vùng thoái hóa. Phần lớn cảnh báo trở thành flood thực nghiệm. |
| RQ2 · Chọn ngưỡng trước rồi suy ra weight có ích gì? | Có giá trị thiết kế | κ điều chỉnh cân bằng mA và instance F1. Hard-weight với số mũ q cũng đạt H tương đương. |
| RQ3 · Train TCT có thắng hiệu chỉnh trên nguồn? | Chưa đạt tiêu chí | Seed 607, chọn κ khi train theo source-val đạt 82,24. C8a kết hợp κ post-hoc đạt 82,68. CAPS đạt 82,87. |

### Công thức và giới hạn

Với một thuộc tính, đặt η = P(Y=1|X=x) dưới phân phối dùng để tối ưu loss. Với loss dạng −Aᵧ log p − Bᵧ log(1−p), nghiệm tối ưu có điều kiện là p* = E[Aᵧ|x] / E[Aᵧ+Bᵧ|x] nếu mẫu số dương. Khi (A₁−B₁)+(B₀−A₀) > 0, quyết định p* > 0,5 tương đương η > τ_eff.

| Quy tắc | Ngưỡng hiệu dụng |
|---|---|
| Công thức chung | (B₀−A₀) / [(A₁−B₁)+(B₀−A₀)] |
| pos_weight trên target đã smooth | [1/(1+w) − ε/2] / (1−ε) |
| Hard-weight với smoothing đối xứng | 1/(1+w) |
| Hard-weight đối xứng cho hai lớp | w₋/(w₊+w₋) |
| CAPS với target dương và âm t⁺, t⁻ | [1/(1+w) − t⁻] / (t⁺−t⁻) |

Với ε = 0,1, w > 19 cho ngưỡng âm. Tại w = 19, η = 0 cho p* = 0,5 và quy tắc so sánh nghiêm ngặt sẽ dự đoán âm. Công thức mô tả nghiệm lý tưởng. Mạng hữu hạn, sampling, mask và dịch chuyển miền có thể thay đổi tỷ lệ dự đoán thực tế.

TCT chọn τⱼ = πⱼ^κ · 0,5^(1−κ), rồi đặt wⱼ = (1−τⱼ)/τⱼ. Đây là nội suy hình học có động cơ thực nghiệm. Tính tối ưu của dạng này cho H còn mở. Hard-weight truyền thống với w = [(1−π)/π]^q cũng chọn một họ ngưỡng, với logit(τ) = q · logit(π). Hai họ trùng tại các đầu mút nếu dùng cùng prior, nhìn chung khác nhau ở giữa. Phải đồng nhất cách tính prior khi so sánh.

## 3. Thiết kế và tiến độ

MetaCLIP B/16, ảnh 256 × 128, batch 64. D1 dùng Challenge LODO, mỗi fold train trên hai miền và chấm miền còn lại. H là trung bình điều hòa của mA và instance F1 trong từng miền. Lấy trung bình đều ba fold cho từng seed rồi tính trung bình và độ lệch chuẩn mẫu giữa các seed. H raw dùng ngưỡng 0,5. H CC dùng hiệu chỉnh theo ngữ cảnh. ROC-AUC và AP lấy trung bình trên các thuộc tính có cả hai lớp rồi trên các miền.

| Hạng mục | Tình trạng tại thời điểm chốt |
|---|---|
| P0–P4 trong PDF | Đủ 140/140 lượt, gồm 2 benchmark và 138 fold |
| E1, E2, E4, E7 | Đã chạy TCT-sym, match-CAPS, Jia, các fold bổ sung và seed 607 |
| E3 | TCT-F1 đạt 80,17 ở cả hai seed. TCT + cap chưa thử riêng |
| E5, E6 | Đã chạy BCTS + EM. Ước lượng prior tốt hơn nhưng H giảm trên các cấu hình trong PDF. Tạm gác TCT-shift |
| D1-L | Đủ 42/42 fold theo split UPAR trên ba miền có ảnh |
| D1 bổ sung | Đã đánh giá 24/24 fold, gồm 6 CAPS, 9 C12all và 9 C10. Queue kết thúc lúc 14:28 UTC ngày 15/12 |
| E8, E9, cRT | Chưa có kết quả trên benchmark thứ hai, backbone thứ hai hoặc classifier retraining |

## 4. Kết quả và kiểm chứng

### 4.1. Flood và cách sửa

Cảnh báo lý thuyết dùng τ_eff ≤ 0. Flood quan sát là tỷ lệ dự đoán dương >90%, loại các thuộc tính vốn đã vượt 90% ở C0 trên cùng fold. Đơn vị là bộ ba cấu hình, fold và thuộc tính. Cột predicted_flood trong bảng τ cũ dùng tiêu chí rộng hơn, τ_eff < 0,02, và cho 53 cảnh báo C1+C4.

| Seed | C1 đúng/cảnh báo | C4 đúng/cảnh báo | Gộp | Cảnh báo sai | Flood ngoài dự báo |
|---|---:|---:|---:|---:|---:|
| 605 | 3/3 | 28/31 | 31/34 | 3 | 0 |
| 607 | 3/3 | 29/31 | 32/34 | 2 | 0 |

**Đính chính trang 1 và 8 của PDF.** Số 0 chỉ số flood ngoài dự báo. Seed 605 có ba cảnh báo sai. Với 607, năm cảnh báo đúng thuộc cột không có mẫu dương held-out. Giới hạn vào cột scorer chấm thì còn 27/29. Seed 606 có số tổng hợp cũ, cần probe C0/C1/C4 để kiểm tra lại cùng quy tắc. Mask nguồn hiện suy ra từ việc miền có mẫu dương cho thuộc tính, nên một cột toàn âm cần được phân biệt với thiếu annotation khi có schema gốc.

### 4.2. Đối chứng cùng logits

| Seed | C4 raw | C4 offset chung | C4 ngưỡng từng thuộc tính | C5 raw |
|---|---:|---:|---:|---:|
| 606 | 60,10 | 68,99 | 82,58 | 82,06 |
| 607 | 59,79 | 68,29 | 82,54 | 82,20 |

Ngưỡng từng thuộc tính được chọn bằng hai vòng tối ưu tọa độ trên source-val. Mức phục hồi là +22,48 và +22,76 H theo số đã làm tròn. Chỉ một offset chung phục hồi ít hơn rõ rệt. Đây là đối chứng mạnh nhất cho vai trò của ngưỡng trong C4. Khi viết bài cần tách kết quả này khỏi giả thuyết rộng hơn rằng các loss đều học biểu diễn tương đương.

### 4.3. D1 qua ba seed

| Cấu hình | 605 | 606 | 607 | H trung bình |
|---|---:|---:|---:|---:|
| C0 BCE | 79,03 | 79,04 | 78,95 | 79,01 |
| C1 target-weight q=0,5 | 79,28 | 79,21 | 79,24 | 79,24 |
| C2 hard q=0,5 | 81,97 | 81,73 | 81,87 | 81,85 |
| C3 hard q=0,5, bỏ LS | 81,59 | 81,36 | 81,24 | 81,40 |
| C4 target-weight q=0,75 | 59,86 | 60,10 | 59,79 | 59,91 |
| C5 hard q=0,75 | 82,15 | 82,06 | 82,20 | 82,14 |
| **C7 CAPS** | **82,73** | **82,72** | **82,87** | **82,78** |
| C8b κ=0,5 | 82,05 | 81,85 | 82,12 | 82,01 |
| C8c κ=0,75 | 82,05 | 81,96 | 82,28 | 82,10 |
| C11a TCT-sym | 82,05 | 81,88 | 82,18 | 82,04 |
| C12 match-CAPS | 82,19 | 82,02 | 82,25 | 82,15 |
| C12all match-CAPS, prior all | 82,14 | 82,10 | 82,23 | 82,16 |
| C10 κ=0,75, scope all | 82,10 | 82,07 | 82,20 | 82,12 |
| C13 Jia | 80,84 | 80,75 | 80,68 | 80,76 |

Trung bình tính trước khi làm tròn. C7 seed 605/606 dùng các lượt chạy lại ngày 15/12 thay cho mốc lịch sử 82,80/82,70. Mức chênh nhỏ giữa hai lần chạy cần được giữ trong hồ sơ tái lập. C2 hơn C3 khoảng 0,37/0,38/0,62 H, vượt biên tương đương 0,3 ở cả ba seed. LS giữ nguyên công thức ngưỡng trong hard mode nhưng có thể thay đổi kết quả tối ưu thực tế.

### 4.4. Cùng ngưỡng lý thuyết, điểm thực nghiệm khác nhau

Tổng hợp mới trên **9 cặp seed × fold**, với cả hai mô hình có probe. Cột thắng đếm số cặp có điểm cao hơn. Các fold tái sử dụng dữ liệu nên đây là thống kê mô tả.

| Chỉ số | C7 | C12 | Cấu hình thắng nhiều hơn |
|---|---:|---:|---|
| H raw | 82,78 ± 0,08 | 82,15 ± 0,12 | C7, 8/9 |
| H CC | 82,61 | 81,95 | C7, 9/9 |
| mA | 83,76 | 81,44 | C7, 9/9 |
| Instance F1 | 81,82 | 82,89 | C12, 9/9 |
| Macro ROC-AUC | 91,73 | 92,26 | C12, 9/9 |
| Macro AP | 65,63 | 64,26 | C7, 9/9 |

C7 hơn C12 trung bình **0,47 H trên Market1501, 1,18 trên PA100k và 0,22 trên PETA**. ROC-AUC và AP xếp hạng hai mô hình theo hai chiều đối nhau. Chưa thể quy kết chất lượng backbone từ các chỉ số đầu ra.

Ở seed 607, τ_eff khớp tới sai số 1,11 × 10⁻¹⁶. C7 và C12 khác cách khởi tạo bias theo prior all và annotated. C12all giữ file τ cố định và đổi scope sang all. Trung bình ba seed tăng 0,005 H so với C12 và vẫn thấp hơn C7 0,62 H, tính trước khi làm tròn. C10 đổi scope ở κ = 0,75, tác động cả τ và bias. So với C8c, H lần lượt thay đổi +0,05, +0,10 và −0,08 qua ba seed. Trên PA100k, mức thay đổi là +0,18, +0,33 và −0,19. Kết quả chưa cho thấy lợi ích ổn định từ scope all. C12s đạt 82,14/81,96 ở 605/606, thấp hơn C12 tương ứng. Giả thuyết về độ lớn gradient vẫn cần đối chứng riêng.

### 4.5. Frontier và thuộc tính hiếm

![Frontier mA theo mức F1 tối thiểu trên từng fold, seed 607](../analysis/frontier_607.png)

Đường biểu diễn mA cao nhất khi dịch chung offset logit và yêu cầu F1 ít nhất bằng mức trên trục ngang. Đây là phân tích hồi cứu dùng nhãn đích. Ở mức F1 raw của CAPS, chênh lệch mA giữa C7 và C12 là +0,42, +2,25 và −0,07 theo thứ tự Market1501, PA100k và PETA.

**Đính chính trang 8.** Trong grid 61 offset của seed 605, C1, C4, C6, C8d và C9 chưa đạt F1 = 82. Phép nội suy trả giá trị biên ngoài vùng quan sát. Cần bỏ con số 5,5 điểm ở cùng F1 cho toàn bộ 13 cấu hình và ghi rõ trường hợp không đạt mức yêu cầu.

Với prior annotated dưới 5% ở seed 607, nhóm hiếm chiếm khoảng 86%, 82% và 88% tổng chênh lệch mA theo từng miền. Đây là phép phân rã mA, chưa xác lập nguyên nhân hay tỷ lệ đóng góp vào H. Thử chọn offset riêng nhóm hiếm trên source-val đưa C12 từ 82,15 lên 82,37 qua ba seed. Quy tắc κ post-hoc đạt 82,43. Mốc 5% được chọn sau khi xem D1 nên còn mang tính thăm dò.

### 4.6. Đối chứng C12all trên chín cặp seed × fold

Đối chiếu probe của C7, C12 và C12all. Nhãn held-out và thứ tự thuộc tính khớp giữa các cấu hình. C12 và C12all dùng cùng τ_eff trong cả chín cặp. Phép quét xét các điểm đổi dự đoán khi dịch một offset chung và xử lý các logits bằng nhau cùng lúc. Mỗi fold dùng F1 raw của C7 làm mức tối thiểu cho cả ba cấu hình.

| PA100k, trung bình ba seed | C7 | C12 | C12all |
|---|---:|---:|---:|
| Macro AP | **60,30** | 58,98 | 58,95 |
| mA cao nhất khi F1 ≥ F1 raw của C7 | **83,34** | 81,47 | 81,47 |

C7 hơn C12all ở cả ba seed PA100k về AP và mA tại mức F1 này. Mức dẫn về mA lần lượt là 1,72, 1,62 và 2,27 điểm. Macro AP của C7 cũng cao hơn trên cả ba seed Market1501 và PETA. Phép quét frontier dùng nhãn held-out để chẩn đoán và không cung cấp offset cho triển khai.

Trên PA100k, 15 thuộc tính hợp lệ với prior annotated dưới 5% đóng góp **72% tổng chênh lệch AP có dấu** C7 − C12all. Bốn thuộc tính hợp lệ bị cap trực tiếp đóng góp **11%**. Hai nhóm có thể chồng lặp. Ba thuộc tính chênh lớn nhất nghiêng về C7 là Hair-Length-Bald (+7,12 AP), UpperBody-Color-Pink (+6,21) và Accessory-Glasses-Normal (+6,20). Đây là phân rã điểm số. Nó chưa xác định tác động nhân quả của cap lên từng thuộc tính.

Đổi prior khởi tạo và dịch chung ngưỡng chưa loại được khoảng cách trên PA100k. Kết quả bổ sung một giới hạn thực nghiệm cho việc khớp τ_eff. Nếu paper muốn quy phần dư cho backbone, đối chứng còn thiếu là cRT với cùng quy trình train classifier. [Bảng theo thuộc tính](../analysis/attributes_C7_C12_C12all.csv) · [Frontier đủ 27 lượt](../analysis/frontier_C7_C12_C12all.csv)

### 4.7. UPAR LOO trên ba miền

| Cấu hình | H trung bình 605–606 | mA | Instance F1 |
|---|---:|---:|---:|
| C0 | 78,90 | 74,50 | 83,84 |
| C7 | **82,70** | 83,69 | 81,74 |
| C8c | 82,05 | 82,47 | 81,65 |
| C11a | 81,97 | 80,68 | 83,30 |
| C13 | 80,74 | 77,67 | 84,05 |

C7 vượt C11a ở 6/6 cặp. D1-L dùng split UPAR chính thức cho ba miền có ảnh, bỏ RAPv2. Ảnh test PA100k và PETA trùng D1, còn Market1501 là tập con. Kết quả kiểm tra độ nhạy theo split. Việc so sánh với UPAR bốn miền hoặc leaderboard test ẩn cần cùng protocol.

## 5. Phần cần hoàn thành trước khi nộp
Xem [kế hoạch 16/12](PLAN_TCT_2026-12-16.md) cho thứ tự mới và điều kiện chạy GPU.

1. **Chốt bằng chứng D1.** Dùng kết quả C12all và C10 đã hoàn tất để trình bày riêng đối chứng prior khởi tạo và đối chứng đổi scope. Ghi rõ cap 0,38 từng được chọn trên D1. Cố định baseline và ngân sách chọn siêu tham số trước khi đánh giá tiếp.
2. **E8 sau audit và đối chứng cơ chế.** Kiểm tra lại C0, C1/C2, C4/C5, CAPS và TCT trên benchmark bổ sung. PA100k gốc 26 thuộc tính giúp kiểm tra bộ nhãn và split mới nhưng vẫn trùng ảnh. RAPv2 phụ thuộc quyền truy cập. Báo cả cảnh báo sai, bỏ sót và thuộc tính thiếu nhãn.
3. **E9 và cRT.** Thử backbone khác với cặp C4/C5. Nếu giữ luận điểm về biểu diễn, đóng băng backbone và train lại cùng classifier, dùng chung cách chọn ngưỡng. Checkpoint C4 của queue trước đã được dọn.
4. **Bản thảo.** Đặt hình phục hồi C4 ở phần mở đầu. Phân biệt đóng góp về tương tác weight × LS với kết quả cost-sensitive learning đã biết. Phần kết luận giới hạn theo các dataset và backbone đã kiểm tra. Workspace hiện chưa có main.tex và main.pdf được nhắc ở phụ lục PDF.

Theo [IJCAI 2027 Main Track](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/), hạn abstract là 04/01/2027 và full paper kèm appendix là 11/01/2027 lúc 23:59 AoE, tương ứng 18:59 ngày 05/01 và 12/01 giờ Việt Nam.

## 6. Nguồn kiểm tra

- [Bảng chi tiết 140 lượt](../analysis/report_tct_2026-12-13.md) và [đánh giá bằng chứng](../analysis/review_TCT_2026-12-15.md).
- [H1 và frontier seed 605](../analysis/paper_numbers_s605.json), [audit 606](../analysis/threshold_audit_s606_partial.csv), [audit 607](../analysis/threshold_audit_review_s607.csv).
- [Thuộc tính seed 607](../analysis/attributes_607.csv) và [offset C12 qua ba seed](../analysis/C12_offset_605_607.csv).
- [Bảng điểm D1 đã hoàn tất](../research/handoff/logs/d1_scores.csv) gồm baseline cũ và [24 job bổ sung](../research/handoff/d1.jobs).
