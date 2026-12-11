"""Build TCT_IJCAI27/TCT_references_and_data.xlsx: papers sheet + data/metrics sheet.

Rerun any time new runs finish:  <python with openpyxl> analysis/build_reference_xlsx.py
Numbers are read from runs/lodo/G1_*/<fold>/metrics.json, analysis/paper_numbers_s605.json
and analysis/threshold_audit_s60*.csv; summary tables are Excel formulas over the raw sheets.
"""
import csv
import glob
import json
import os
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'TCT_IJCAI27' / 'TCT_references_and_data.xlsx'
FOLDS = ['Market1501', 'PA100k', 'PETA']
CONFIGS = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8a', 'C8b', 'C8c', 'C8d', 'C9']
SEEDS = ['605', '606', '607']

F = 'Arial'
HDR = Font(name=F, bold=True, color='FFFFFF')
HFILL = PatternFill('solid', fgColor='1F4E78')
SEC = Font(name=F, bold=True, size=12, color='1F4E78')
BODY = Font(name=F, size=10)
BOLD = Font(name=F, size=10, bold=True)
LINK = Font(name=F, size=10, color='0563C1', underline='single')
NOTE = Font(name=F, size=9, italic=True, color='595959')
WRAP = Alignment(wrap_text=True, vertical='top')
THIN = Border(*(Side(style='thin', color='BFBFBF'),) * 4)
GOOD = PatternFill('solid', fgColor='E2EFDA')
TODO = PatternFill('solid', fgColor='FFF2CC')

# ---------------------------------------------------------------- papers
# (group, short, title, authors, venue, arxiv/paper url, github, summary, key result, use in TCT, bibkey)
AX = 'https://arxiv.org/abs/'
SCH = 'https://scholar.google.com/scholar?q='
PAPERS = [
    ('PAR baseline', 'Rethinking PAR', 'Rethinking of Pedestrian Attribute Recognition: Realistic Datasets with Efficient Method',
     'Jia, Huang, Chen, Huang', '2020, arXiv (code dùng rộng rãi)', AX + '2005.11909',
     'https://github.com/valencebond/Rethinking_of_PAR',
     'Chỉ ra PETA/RAP/PA100k gốc bị trùng identity giữa train/test nên kết quả bị thổi phồng; đề xuất split zero-shot (PETA-ZS, RAP-ZS) và baseline ResNet + BCE có trọng số mạnh.',
     'Baseline đơn giản ngang/hơn nhiều phương pháp phức tạp khi đánh giá đúng; loss weight kiểu DeepMAR: e^(1−r) cho positive, e^r cho negative.',
     'Baseline PAR chuẩn mà bài phải so. Theo calculus: w = e^(1−2r) ⇒ τ_eff ≥ 1/(1+e) ≈ 0.27, không bao giờ đạt ngưỡng ~prior. Đề xuất thêm config "Jia-weight". Nguồn split PETA-ZS/RAP-ZS (D3, D5).',
     'jia2020rethinking'),
    ('PAR baseline', 'SSC', 'Spatial and Semantic Consistency Regularizations for Pedestrian Attribute Recognition',
     'Jia, Chen, Huang', 'ICCV 2021', AX + '2109.05686', 'https://github.com/valencebond/Rethinking_of_PAR',
     'Thêm regularizer nhất quán không gian (attention theo thuộc tính) và ngữ nghĩa (prototype) cho PAR.',
     'Cải thiện mA trên PA100k/RAP/PETA so với baseline Jia 2020.', 'Tham chiếu SOTA PAR dùng cùng loss weight; dùng cho related work.',
     'jia2021ssc'),
    ('PAR baseline', 'DeepMAR', 'Multi-attribute Learning for Pedestrian Attribute Recognition in Surveillance Scenarios',
     'Li, Chen, Huang', 'ACPR 2015', SCH + 'DeepMAR+Multi-attribute+Learning+for+Pedestrian+Attribute+Recognition+in+Surveillance+Scenarios',
     '', 'Mạng CNN học đồng thời nhiều thuộc tính, đề xuất weighted sigmoid cross-entropy theo tần suất positive.',
     'Nguồn gốc của loss weight e^(1−r)/e^r dùng trong hầu hết code PAR sau này.',
     'Gốc của "weighted BCE" trong PAR; dùng để giải thích vì sao baseline PAR cố định một ngưỡng ngầm.', 'li2015deepmar'),
    ('PAR baseline', 'VTB', 'A Simple Visual-Textual Baseline for Pedestrian Attribute Recognition',
     'Cheng et al.', 'IEEE TCSVT 2022', SCH + 'A+Simple+Visual-Textual+Baseline+for+Pedestrian+Attribute+Recognition',
     'https://github.com/cxh0519/VTB',
     'Ghép token ảnh ViT với embedding văn bản tên thuộc tính, cho Transformer học quan hệ ảnh-thuộc tính.',
     'Baseline vision-language mạnh trên PA100k/RAP/PETA.', 'Đại diện họ phương pháp VL cho PAR; TCT trực giao (chỉ đổi loss/ngưỡng).',
     'cheng2022vtb'),
    ('PAR baseline', 'PromptPAR', 'Pedestrian Attribute Recognition via CLIP based Prompt Vision-Language Fusion',
     'Wang et al.', '2023, arXiv (sau đó lên TCSVT)', AX + '2312.10692', 'https://github.com/Event-AHU/OpenPAR',
     'Dùng CLIP, prompt cho cả nhánh ảnh và văn bản, fusion để dự đoán thuộc tính.',
     'SOTA PAR dựa trên CLIP; repo OpenPAR gom nhiều phương pháp PAR.', 'Backbone CLIP-like giống MetaCLIP của ta; nguồn baseline/code khi cần so SOTA.',
     ''),
    ('PAR baseline', 'PAR survey', 'Pedestrian Attribute Recognition: A Survey', 'Wang, Zheng, et al.',
     'Pattern Recognition 2022', AX + '1901.07474', '',
     'Tổng quan dataset, metric (mA, instance F1) và phương pháp PAR.',
     'Định nghĩa chuẩn mA (balanced accuracy trung bình) và instance-based metrics.', 'Trích dẫn khi định nghĩa metric (sheet Data_Metrics, mục B).',
     'wang2022par_survey'),
    ('Dataset', 'UPAR', 'UPAR: Unified Pedestrian Attribute Recognition and Person Retrieval',
     'Specker, Cormier, Beyerer', 'WACV 2023', AX + '2209.02522', 'https://github.com/speckean/upar_dataset',
     'Hợp nhất 40 thuộc tính nhị phân trên PA100k, PETA, RAPv2, Market1501 để nghiên cứu generalization giữa domain.',
     'Giao thức train trên một số domain, test domain khác; ngưỡng và metric khó chuyển domain.',
     'D1 (LODO 3 domain) là setting chính của bài; annotation 40 thuộc tính.', 'specker2023upar'),
    ('Dataset', 'PA100k (HydraPlus)', 'HydraPlus-Net: Attentive Deep Features for Pedestrian Analysis',
     'Liu et al.', 'ICCV 2017', AX + '1709.09930', '',
     'Giới thiệu PA100k (100k ảnh, 26 thuộc tính) và mạng attention đa tầng.', '80k/10k/10k split chuẩn.',
     'Domain trong D1; D4 (26 thuộc tính gốc) cho thí nghiệm in-domain.', 'liu2017pa100k'),
    ('Dataset', 'PETA', 'Pedestrian Attribute Recognition at Far Distance', 'Deng, Luo, Loy, Tang', 'ACM MM 2014',
     SCH + 'Pedestrian+Attribute+Recognition+at+Far+Distance+Deng+2014', '',
     'Dataset PETA 19k ảnh gộp từ 10 nguồn nhỏ, ảnh độ phân giải thấp.', 'Benchmark PAR kinh điển; có bản zero-shot PETA-ZS (Jia 2020).',
     'Domain trong D1; D5 PETA-ZS.', 'deng2014peta'),
    ('Dataset', 'Market-1501 attributes', 'Improving Person Re-identification by Attribute and Identity Learning',
     'Lin et al.', 'Pattern Recognition 2019', AX + '1703.07220', '',
     'Gán nhãn 27 thuộc tính cho Market-1501 và học chung re-ID + thuộc tính.', 'Nhãn thuộc tính Market dùng trong UPAR.',
     'Domain Market1501 trong D1.', 'lin2019market_attr'),
    ('Threshold / consistency', 'Menon 2013', 'On the Statistical Consistency of Algorithms for Binary Classification under Class Imbalance',
     'Menon, Narasimhan, Agarwal, Chawla', 'ICML 2013', 'https://proceedings.mlr.press/v28/menon13a.html', '',
     'Chứng minh classifier tối ưu cho balanced accuracy (AM) là ngưỡng hoá xác suất hậu nghiệm tại prior π.',
     'Plug-in: ước lượng η(x) rồi ngưỡng tại π là nhất quán cho AM/mA.',
     'Cơ sở lý thuyết cho τ* = π_j khi mục tiêu là mA (κ = 1 của TCT).', 'menon2013consistency'),
    ('Threshold / consistency', 'Koyejo 2014', 'Consistent Binary Classification with Generalized Performance Metrics',
     'Koyejo, Natarajan, Ravikumar, Dhillon', 'NeurIPS 2014', SCH + 'Consistent+Binary+Classification+with+Generalized+Performance+Metrics', '',
     'Với lớp metric tuyến tính-phân thức (F1, AM, …), classifier tối ưu là ngưỡng hoá η(x) tại ngưỡng phụ thuộc metric.',
     'Ngưỡng tối ưu phụ thuộc metric và phân phối; có thuật toán plug-in nhất quán.', 'Biện minh: ngưỡng tối ưu cho H (mA + F1) nằm giữa 0.5 và π ⇒ nội suy κ.',
     'koyejo2014consistent'),
    ('Threshold / consistency', 'Koyejo 2015', 'Consistent Multilabel Classification', 'Koyejo, Natarajan, Ravikumar, Dhillon',
     'NeurIPS 2015', SCH + 'Consistent+Multilabel+Classification+Koyejo+2015', '',
     'Mở rộng kết quả sang multi-label: metric macro/micro/instance có classifier tối ưu dạng ngưỡng theo từng nhãn hoặc chung.',
     'Macro-averaged metric ⇒ ngưỡng riêng từng nhãn; instance-averaged ⇒ cấu trúc khác.', 'Giải thích vì sao mA (macro) muốn ngưỡng riêng còn instance F1 thì không.',
     ''),
    ('Threshold / consistency', 'Lipton 2014', 'Thresholding Classifiers to Maximize F1 Score', 'Lipton, Elkan, Naryanaswamy',
     'ECML-PKDD 2014', AX + '1402.1892', '',
     'Ngưỡng tối ưu F1 cho classifier calibrated bằng F*/2; phân tích macro/micro F1 trong multi-label.',
     'Ngưỡng F1 tối ưu < 0.5 và gắn với F1 đạt được.', 'Dùng cho biến thể --tct-target F1 (τ_j ≈ F*_j/2).', 'lipton2014f1'),
    ('Threshold / consistency', 'Elkan 2001', 'The Foundations of Cost-Sensitive Learning', 'Elkan', 'IJCAI 2001',
     SCH + 'The+Foundations+of+Cost-Sensitive+Learning+Elkan', '',
     'Cost-sensitive classification tương đương đổi ngưỡng p* = c_FP/(c_FP+c_FN), hoặc reweight dữ liệu.',
     'Định lý: reweight ⇔ đổi ngưỡng.', 'Gốc của công thức p* = Ā/(Ā+B̄) trong calculus của ta.', 'elkan2001foundations'),
    ('Long-tail / imbalance', 'Logit adjustment', 'Long-tail Learning via Logit Adjustment',
     'Menon, Jayasumana, Rawat, Jain, Veit, Kumar', 'ICLR 2021', AX + '2007.07314',
     'https://github.com/google-research/google-research/tree/master/logit_adjustment',
     'Cộng log-prior vào logit (post-hoc hoặc trong loss) để tối ưu balanced error; thống nhất nhiều loss long-tail.',
     'Fisher-consistent cho balanced error; post-hoc LA mạnh ngang loss phức tạp.', 'C9 (--logit-adjust 0.5); so sánh trực tiếp với TCT (đổi ngưỡng qua loss vs qua logit).',
     'menon2021logitadj'),
    ('Long-tail / imbalance', 'cRT (Decoupling)', 'Decoupling Representation and Classifier for Long-Tailed Recognition',
     'Kang et al.', 'ICLR 2020', AX + '1910.09217', 'https://github.com/facebookresearch/classifier-balancing',
     'Tách học representation (sampling thường) và học lại classifier (class-balanced): cRT, τ-normalization, LWS.',
     'Chỉ retrain head đủ cho phần lớn lợi ích long-tail.', 'G2_cRT: freeze backbone, reinit head, retrain với TCT (--unfreeze 0 --reinit-head).',
     'kang2020decoupling'),
    ('Long-tail / imbalance', 'LDAM-DRW', 'Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss',
     'Cao, Wei, Gaidon, Arechiga, Ma', 'NeurIPS 2019', AX + '1906.07413', 'https://github.com/kaidic/LDAM-DRW',
     'Margin theo lớp ∝ n^(−1/4) và deferred re-weighting.', 'Re-weight muộn tốt hơn re-weight từ đầu.',
     'Related work: re-weighting và margin như các cách dịch ngưỡng.', ''),
    ('Long-tail / imbalance', 'MiSLAS', 'Improving Calibration for Long-Tailed Recognition', 'Zhong, Cui, Liu, Jia', 'CVPR 2021',
     AX + '2104.00466', 'https://github.com/dvlab-research/MiSLAS',
     'Label smoothing theo lớp (label-aware smoothing) + mixup để cải thiện calibration ở long-tail.',
     'Smoothing ảnh hưởng calibration khác nhau giữa head/tail.', 'Liên quan tương tác LS × class weight (lý do target-weight bị degenerate).',
     'zhong2021mislas'),
    ('Multi-label loss', 'DB-Loss', 'Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets',
     'Wu, Huang, Liu, Wang, Lin', 'ECCV 2020', AX + '2007.09654', 'https://github.com/wutong16/DistributionBalancedLoss',
     'Re-balanced weighting + negative-tolerant regularization cho BCE multi-label.', 'Giảm over-suppression negative ở nhãn hiếm.',
     'Baseline loss multi-label; calculus của ta áp dụng được để tính τ_eff của nó.', 'wu2020dbloss'),
    ('Multi-label loss', 'ASL', 'Asymmetric Loss for Multi-Label Classification', 'Ridnik et al.', 'ICCV 2021',
     AX + '2009.14119', 'https://github.com/Alibaba-MIIL/ASL',
     'Focusing bất đối xứng (γ+ ≠ γ−) và probability shifting cho negative.', 'SOTA multi-label đơn giản.',
     'Candidate baseline thêm; τ_eff của ASL có thể tính bằng calculus (A/B phụ thuộc p).', 'ridnik2021asl'),
    ('Label smoothing', 'Inception v3 (LS)', 'Rethinking the Inception Architecture for Computer Vision', 'Szegedy et al.',
     'CVPR 2016', AX + '1512.00567', '', 'Giới thiệu label smoothing.', 'LS cải thiện top-1 ImageNet.',
     'Nguồn LS; trong calculus LS kéo target về ε/2, 1−ε/2.', 'szegedy2016rethinking'),
    ('Label smoothing', 'When does LS help', 'When Does Label Smoothing Help?', 'Müller, Kornblith, Hinton', 'NeurIPS 2019',
     AX + '1906.02629', '', 'Phân tích LS: gom cụm biểu diễn, cải thiện calibration, hại distillation.',
     'LS thay đổi hình học logit và calibration.', 'Bối cảnh cho phát hiện: pos_weight trên target đã smooth ⇒ τ_eff âm (flood).',
     'muller2019ls'),
    ('Label shift / calibration', 'Saerens 2002 (EM)', 'Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure',
     'Saerens, Latinne, Decaestecker', 'Neural Computation 2002', SCH + 'Adjusting+the+Outputs+of+a+Classifier+to+New+a+Priori+Probabilities', '',
     'EM ước lượng prior ở domain mới từ dữ liệu không nhãn rồi hiệu chỉnh posterior.', 'Prior shift sửa được không cần nhãn target.',
     'Baseline prior-shift chưa chạy (CPU-only): EM trên held-out để ước lượng π_target rồi đặt ngưỡng.', 'saerens2002adjusting'),
    ('Label shift / calibration', 'BCTS + EM', 'Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat at Label Shift Adaptation',
     'Alexandari, Kundaje, Shrikumar', 'ICML 2020', AX + '1901.06852', 'https://github.com/kundajelab/abstention',
     'Calibrate bằng bias-corrected temperature scaling rồi EM; mạnh hơn BBSE/RLLS.', 'BCTS+EM là baseline khó thắng cho label shift.',
     'Baseline post-hoc bắt buộc nên thêm cho hướng (b): TCT phải thắng cả BCTS+EM.', 'alexandari2020labelshift'),
    ('Label shift / calibration', 'Temperature scaling', 'On Calibration of Modern Neural Networks', 'Guo, Pleiss, Sun, Weinberger',
     'ICML 2017', AX + '1706.04599', '', 'Mạng sâu hiện đại over-confident; temperature scaling đơn giản mà hiệu quả.',
     'ECE giảm mạnh chỉ với 1 tham số.', 'Phần calibration của BCTS; có thể báo ECE như metric phụ.', ''),
    ('Label shift / calibration', 'Contextual calibration', 'Calibrate Before Use: Improving Few-Shot Performance of Language Models',
     'Zhao, Wallace, Feng, Klein, Singh', 'ICML 2021', AX + '2102.09690', 'https://github.com/tonyzhaozh/few-shot-learning',
     'Dùng input content-free để ước lượng bias rồi trừ ra.', 'Hiệu chỉnh đơn giản giảm variance few-shot.',
     'Nguồn của "cc" (content-free calibration, λ = 0.1) trong prepare.py.', 'zhao2021calibrate'),
    ('Domain generalization', 'DomainBed', 'In Search of Lost Domain Generalization', 'Gulrajani, Lopez-Paz', 'ICLR 2021',
     AX + '2007.01434', 'https://github.com/facebookresearch/DomainBed',
     'Benchmark DG chuẩn; nhấn mạnh model selection phải dùng source-val, không dùng test domain.',
     'ERM được tune kỹ ngang hầu hết phương pháp DG.', 'Quy tắc chọn κ/ngưỡng chỉ trên source val (training-domain validation).',
     'gulrajani2021domainbed'),
    ('Fine-tuning', 'LP-FT', 'Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution',
     'Kumar et al.', 'ICLR 2022', AX + '2202.10054', '', 'Linear probe trước rồi fine-tune giảm méo feature, tốt hơn OOD.',
     'LP-FT > FT trên OOD.', 'Recipe của ta: --lp-epochs 1 rồi FT.', 'kumar2022lpft'),
    ('Fine-tuning', 'WiSE-FT', 'Robust Fine-tuning of Zero-shot Models', 'Wortsman et al.', 'CVPR 2022', AX + '2109.01903',
     'https://github.com/mlfoundations/wise-ft', 'Nội suy trọng số zero-shot và fine-tuned để tăng robustness.',
     'Tăng OOD không hại ID.', 'Related work (repo có cờ --wise-alphas).', 'wortsman2022wise'),
    ('Backbone', 'MetaCLIP', 'Demystifying CLIP Data', 'Xu et al.', 'ICLR 2024', AX + '2309.16671',
     'https://github.com/facebookresearch/MetaCLIP', 'Tái tạo quy trình curate dữ liệu CLIP minh bạch (metadata balancing).',
     'MetaCLIP ≥ CLIP OpenAI cùng kích thước.', 'Backbone B/16 của toàn bộ grid G1.', 'xu2024metaclip'),
    ('Backbone', 'DINOv3', 'DINOv3', 'Siméoni et al.', '2025, arXiv', AX + '2508.10104', 'https://github.com/facebookresearch/dinov3',
     'Self-supervised ViT quy mô lớn với Gram anchoring, feature dày đặc tốt.', 'SOTA feature tự giám sát.',
     'Backbone L (--arch dinov3l) cho thí nghiệm "TCT không phụ thuộc backbone".', 'simeoni2025dinov3'),
    ('Backbone', 'Perception Encoder', 'Perception Encoder: The Best Visual Embeddings Are Not at the Output of the Network',
     'Bolya et al.', '2025, arXiv', AX + '2504.13181', 'https://github.com/facebookresearch/perception_models',
     'Encoder contrastive quy mô lớn; feature tốt nhất nằm ở lớp giữa.', 'PE-core mạnh cho zero-shot và dense.',
     'Backbone L (--arch pel) dự phòng.', 'bolya2025pe'),
    ('Tooling', 'timm', 'PyTorch Image Models (timm)', 'Wightman et al.', 'Software', 'https://huggingface.co/docs/timm',
     'https://github.com/huggingface/pytorch-image-models', 'Thư viện model/loss; BinaryCrossEntropy có cả smoothing và pos_weight.',
     'Cách cài phổ biến: pos_weight nhân lên target đã smooth = "target-weight".',
     'Bằng chứng cách cài gây degenerate là phổ biến trong thực tế, không chỉ ở code của ta.', ''),
]

# ---------------------------------------------------------------- data
DATASETS = [
    # id, name, protocol, train, source val, test/held-out, #attr, status, note
    ('D1', 'UPAR LODO (Market1501 / PA100k / PETA)', 'Leave-one-domain-out, 3 fold',
     'Fold Market: 87,669 · PA100k: 18,668 · PETA: 89,001 (train split 2 domain nguồn)',
     'val split của 2 domain nguồn', 'val split domain held-out: Market 16,458 · PA100k 9,986 · PETA 6,963', 40,
     'ĐANG CHẠY (seed 605 xong, 606 gần xong, 607 xếp hàng)', 'Setting chính. Lưu ý: bản WACV ghi nhầm held-out = train+val.'),
    ('D2', 'UPAR RAPv2 (domain thứ 4)', 'Held-out thêm 1 domain', '3 domain D1', 'như D1', 'RAPv2 test 15,788 ảnh (CSV có, ẢNH CHƯA CÓ)', 40,
     'CHƯA CÓ DỮ LIỆU ẢNH', 'Cần tải ảnh RAPv2 (license) để thành 4-fold LODO.'),
    ('D3', 'RAP-ZS', 'In-domain, split zero-shot (Jia 2020)', '17,062', '4,648', '4,928', 53, 'CHƯA CHẠY (cần converter K8)',
     'Kiểm tra TCT ngoài UPAR.'),
    ('D4', 'PA100k (gốc)', 'In-domain chuẩn', '80,000', '10,000', '10,000', 26, 'CHƯA CHẠY (cần converter K8)', 'So với số SOTA công bố.'),
    ('D5', 'PETA-ZS', 'In-domain, split zero-shot (Jia 2020)', '11,241', '3,826', '3,933', 35, 'CHƯA CHẠY (cần converter K8)', ''),
]

METRICS = [
    ('H (Challenge score)', 'Trung bình điều hoà của mA và Inst-F1 trên domain held-out; challenge_score trung bình theo domain',
     'H = 2·mA·F1/(mA+F1)', 'utils/metrics/pedestrian_metrics.py', 'Metric chính, báo cáo mọi bảng'),
    ('mA', 'Mean accuracy: trung bình theo thuộc tính của (TPR+TNR)/2; bỏ thuộc tính không có positive',
     'mA = 1/J Σ_j (TPR_j + TNR_j)/2', 'pedestrian_metrics.py', 'Ngưỡng tối ưu ≈ prior π_j (Menon 2013)'),
    ('Inst-F1', 'Instance-based F1 theo cách scorer UPAR', 'F1 = 2·mean(prec)·mean(rec)/(mean(prec)+mean(rec))', 'pedestrian_metrics.py',
     'Chú ý: không phải mean của F1 từng ảnh'),
    ('AUC', 'ROC-AUC trung bình theo thuộc tính (không phụ thuộc ngưỡng)', 'mean_j AUC_j', 'analysis/paper_numbers.py',
     'Dùng để tách ảnh hưởng ranking khỏi ngưỡng (H3)'),
    ('AP', 'Average precision trung bình theo thuộc tính', 'mean_j AP_j', 'analysis/paper_numbers.py', 'Metric phụ'),
    ('Flood count', '#thuộc tính mà tỉ lệ dự đoán positive > ngưỡng flood (trừ các thuộc tính đã flood ở C0)', 'count_j[(z>0).mean > FLOOD]',
     'analysis/paper_numbers.py', 'Kiểm định H1: dự đoán flood ⇔ τ_eff ≤ 0'),
    ('τ_eff', 'Ngưỡng hiệu dụng do loss gây ra, tính đóng', 'τ_eff = (B0−A0)/((A1−B1)+(B0−A0))', 'src/tct.py, analysis/tau_table.py',
     'Cột tau_eff trong tau_table_D1.csv'),
    ('H post-hoc', 'H sau khi chỉnh ngưỡng trên source val: glob_val, attr_val, kappa_val; attr_oracle = chỉnh trên held-out (trần, không hợp lệ)',
     '—', 'analysis/threshold_audit.py', 'Kiểm định H4: TCT phải thắng post-hoc tốt nhất'),
    ('H (cc)', 'H sau content-free calibration λ = 0.1', '—', 'prepare.py (không đổi logic)', 'Báo cáo phụ'),
]

CONFIG_DEFS = [
    ('C0', '--pos-power 0 --label-smoothing 0', 'BCE thường', '0.5', 'Baseline không weight'),
    ('C1', '--pos-power 0.5 --label-smoothing 0.1', 'target-weight + LS (legacy)', '(1/(1+w) − ε/2)/(1−ε)', 'Legacy; flood khi w ≥ 19'),
    ('C2', 'C1 + --weight-mode hard', 'hard weight + LS', '1/(1+w)', 'Sửa lỗi: LS không còn dịch ngưỡng'),
    ('C3', 'C2, LS 0', 'hard weight', '1/(1+w)', 'Tách vai trò LS'),
    ('C4', '--pos-power 0.75 --label-smoothing 0.1', 'target-weight mạnh', 'degenerate với nhiều thuộc tính', 'Chứng minh flood (H1)'),
    ('C5', 'C4 + --weight-mode hard', 'hard weight mạnh', '1/(1+w) ≈ π^0.75', ''),
    ('C6', '--pos-power 1, hard', 'hard weight đầy đủ', '≈ π', 'Ngưỡng = prior (tối ưu mA)'),
    ('C7', 'C1 + --neg-pstar-cap 0.38', 'CAPS (legacy best)', '(1/(1+w) − t⁻)/(t⁺ − t⁻)', 'Config tốt nhất cũ'),
    ('C8a', '--tct-kappa 0.25', 'TCT κ = 0.25', 'π^κ·0.5^(1−κ)', ''),
    ('C8b', '--tct-kappa 0.5', 'TCT κ = 0.5', 'π^κ·0.5^(1−κ)', ''),
    ('C8c', '--tct-kappa 0.75', 'TCT κ = 0.75', 'π^κ·0.5^(1−κ)', ''),
    ('C8d', '--tct-kappa 1', 'TCT κ = 1', 'π', ''),
    ('C9', '--pos-power 0 --logit-adjust 0.5', 'Logit adjustment', '(σ(δ) − ε/2)/(1−ε)', 'Baseline Menon 2021'),
    ('C9b / C10 / G2_cRT', 'stage2 (cần κ*)', 'LA mạnh / TCT scope all / cRT', '—', 'Chưa chạy'),
    ('Jia-weight (đề xuất)', 'w = e^(1−2r)', 'Loss PAR chuẩn', 'τ_eff ≥ 0.27', 'Đề xuất thêm, chưa cài'),
]


def collect_runs():
    rows = []
    pn = json.load(open(ROOT / 'analysis/paper_numbers_s605.json'))['per_fold']
    h1 = json.load(open(ROOT / 'analysis/paper_numbers_s605.json'))['h1']
    for seed in SEEDS:
        for c in CONFIGS:
            for f in FOLDS:
                p = ROOT / f'runs/lodo/G1_{c}_s{seed}/{f}/metrics.json'
                if not p.exists():
                    continue
                m = json.load(open(p))
                raw, cc = m['prepare']['raw'], m['prepare'].get('cc', {})
                deg = m.get('tct', {}).get('degenerate')
                ndeg = len(deg) if isinstance(deg, list) else (deg or 0)
                extra = pn.get(f'{c}/{f}', {}) if seed == '605' else {}
                if extra:
                    assert abs(extra['H'] - raw['Challenge_Avg']) < 1e-9, (c, f)
                hh = h1.get(f'{c}/{f}') if seed == '605' else None
                rows.append([int(seed), c, f, raw['Challenge_Avg'], raw['mA'], raw['Inst_F1'],
                             extra.get('AUC'), extra.get('AP'), cc.get('Challenge_Avg'),
                             m.get('source_val_best'), ndeg,
                             len(hh['observed']) if hh else None,
                             round(m['total_seconds'] / 60, 1)])
    return rows


def collect_audit():
    rows = []
    for fn in sorted(glob.glob(str(ROOT / 'analysis/threshold_audit_s60*.csv'))):
        for r in csv.DictReader(open(fn)):
            rows.append([int(r['seed']), r['config'], r['fold'], r['strategy'],
                         float(r['val_H']) if r['val_H'] else None, float(r['H']), float(r['mA']), float(r['F1']),
                         float(r['kappa']) if r['kappa'] else None, float(r['offset']) if r['offset'] else None,
                         os.path.basename(fn)])
    return rows


def header(ws, row, cols, widths=None):
    for i, h in enumerate(cols, 1):
        c = ws.cell(row, i, h)
        c.font, c.fill, c.alignment, c.border = HDR, HFILL, Alignment(wrap_text=True, vertical='center'), THIN
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w


def body(c, fmt=None, font=BODY):
    c.font, c.alignment, c.border = font, WRAP, THIN
    if fmt:
        c.number_format = fmt


def section(ws, row, text):
    ws.cell(row, 1, text).font = SEC
    return row + 1


def main():
    wb = Workbook()

    # ---------------- README
    ws = wb.active
    ws.title = 'README'
    ws.column_dimensions['A'].width = 120
    lines = [
        ('TCT (Target-Calibrated Thresholds) — tổng hợp tài liệu và số liệu', SEC),
        ('Sheet "Papers": các paper chính, tóm tắt, ý chính, cách dùng trong TCT, link paper và GitHub.', BODY),
        ('Sheet "Data_Metrics": dataset/split, định nghĩa metric, config, bảng kết quả (công thức tự tính từ 2 sheet raw).', BODY),
        ('Sheet "Raw_runs" và "Raw_posthoc": số liệu thô sinh tự động từ runs/lodo/*/metrics.json và analysis/threshold_audit_*.csv.', BODY),
        ('Cập nhật: chạy lại analysis/build_reference_xlsx.py khi có run mới (file sẽ bị ghi đè; ghi chú tay nên để ở cột "Ghi chú của tui").', BODY),
        ('Quy ước: ô nền xanh lá = kết quả đã có; ô nền vàng = chưa có / cần làm. Số trong bảng là %, trung bình 3 fold LODO.', BODY),
        ('Link: "Verified" = đã kiểm tra tồn tại qua arXiv API / GitHub API ngày 11/12/2026. Link Google Scholar dùng khi paper không có arXiv.', BODY),
        ('Chú ý H2/H4: attr_oracle chỉnh ngưỡng trên chính held-out ⇒ chỉ là trần tham khảo, không phải kết quả hợp lệ.', NOTE),
    ]
    for i, (t, fnt) in enumerate(lines, 1):
        c = ws.cell(i, 1, t)
        c.font, c.alignment = fnt, Alignment(wrap_text=True)

    # ---------------- Papers
    ws = wb.create_sheet('Papers')
    cols = ['#', 'Nhóm', 'Tên ngắn', 'Tiêu đề', 'Tác giả', 'Năm / Venue', 'Tóm tắt', 'Ý chính / kết quả',
            'Dùng trong TCT như thế nào', 'Link paper', 'GitHub', 'Link verified', 'Bib key (refs.bib)', 'Ghi chú của tui']
    header(ws, 1, cols, [4, 16, 16, 38, 22, 16, 48, 40, 48, 30, 32, 12, 20, 24])
    for i, p in enumerate(PAPERS, 2):
        grp, short, title, auth, venue, url, gh, summ, key, use, bib = p
        vals = [i - 1, grp, short, title, auth, venue, summ, key, use, url, gh or '—',
                'Scholar' if 'scholar.google' in url else 'Verified', bib or '(chưa có)', '']
        for j, v in enumerate(vals, 1):
            c = ws.cell(i, j, v)
            body(c, font=BOLD if j == 3 else BODY)
            if j in (10, 11) and isinstance(v, str) and v.startswith('http'):
                c.hyperlink, c.font = v, LINK
        ws.row_dimensions[i].height = 105
    ws.freeze_panes = 'D2'
    ws.auto_filter.ref = f'A1:{get_column_letter(len(cols))}{len(PAPERS) + 1}'

    # ---------------- Raw_runs
    runs = collect_runs()
    wr = wb.create_sheet('Raw_runs')
    rcols = ['seed', 'config', 'fold', 'H', 'mA', 'F1', 'AUC', 'AP', 'H_cc', 'source_val_H', 'n_degenerate_tau', 'n_flood_observed', 'train_min']
    header(wr, 1, rcols, [7, 8, 12] + [10] * 10)
    for i, r in enumerate(runs, 2):
        for j, v in enumerate(r, 1):
            c = wr.cell(i, j, v)
            body(c, '0.0000' if 4 <= j <= 10 and v is not None else None)
    nrun = len(runs) + 1
    wr.freeze_panes = 'D2'
    wr.auto_filter.ref = f'A1:M{nrun}'
    wr.cell(nrun + 2, 1, 'Nguồn: prepare.raw (ngưỡng 0.5) trong metrics.json; AUC/AP/flood chỉ có cho seed 605 (analysis/paper_numbers_s605.json).').font = NOTE

    # ---------------- Raw_posthoc
    aud = collect_audit()
    wp = wb.create_sheet('Raw_posthoc')
    pcols = ['seed', 'config', 'fold', 'strategy', 'val_H', 'H', 'mA', 'F1', 'kappa', 'offset', 'file']
    header(wp, 1, pcols, [7, 8, 12, 12, 10, 10, 10, 10, 8, 8, 30])
    for i, r in enumerate(aud, 2):
        for j, v in enumerate(r, 1):
            body(wp.cell(i, j, v), '0.0000' if 5 <= j <= 8 and v is not None else None)
    naud = len(aud) + 1
    wp.freeze_panes = 'E2'
    wp.auto_filter.ref = f'A1:K{naud}'

    # ---------------- Data_Metrics
    ws = wb.create_sheet('Data_Metrics', 2)
    for i, w in enumerate([22, 34, 26, 30, 22, 34, 9, 30, 36], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    r = section(ws, 1, 'A. Dataset và split')
    header(ws, r, ['ID', 'Dataset', 'Giao thức', 'Train', 'Source val', 'Test / held-out', '#attr', 'Trạng thái', 'Ghi chú'])
    for d in DATASETS:
        r += 1
        for j, v in enumerate(d, 1):
            body(ws.cell(r, j, v))
        ws.cell(r, 8).fill = GOOD if d[0] == 'D1' else TODO
        ws.row_dimensions[r].height = 45
    r += 2
    r = section(ws, r, 'B. Metric sẽ báo cáo')
    header(ws, r, ['Metric', 'Định nghĩa', 'Công thức', 'Code', 'Vai trò'])
    for m in METRICS:
        r += 1
        for j, v in enumerate(m, 1):
            body(ws.cell(r, j, v))
        ws.row_dimensions[r].height = 40
    r += 2
    r = section(ws, r, 'C. Config (B/16 MetaCLIP, 256×128, unfreeze 12, LLRD 0.8, 180k samples, LP 1 + FT 3 epoch)')
    header(ws, r, ['Config', 'Flags', 'Loss', 'τ_eff', 'Ghi chú'])
    for cdef in CONFIG_DEFS:
        r += 1
        for j, v in enumerate(cdef, 1):
            body(ws.cell(r, j, v))

    # D. results summary via formulas
    r += 2
    r = section(ws, r, 'D. Kết quả LODO trên D1 (ngưỡng 0.5, %, trung bình 3 fold) — công thức AVERAGEIFS từ Raw_runs')
    seed_row = r
    ws.cell(r, 1, 'Seed:').font = BOLD
    for j, s in enumerate(SEEDS):
        c = ws.cell(r, 2 + 4 * j, int(s))
        c.font, c.fill = BOLD, PatternFill('solid', fgColor='DDEBF7')
    r += 1
    hdr = ['Config']
    for s in SEEDS:
        hdr += [f'H s{s}', f'mA s{s}', f'F1 s{s}', f'#fold s{s}']
    hdr += ['H mean seeds', 'H std seeds', 'AUC s605', 'Flood s605 (Σ3 fold)']
    header(ws, r, hdr)
    for i in range(1, len(hdr) + 1):
        ws.column_dimensions[get_column_letter(i)].width = max(ws.column_dimensions[get_column_letter(i)].width or 0, 11)
    first = r + 1
    R = f'Raw_runs!$B$2:$B${nrun}'
    S = f'Raw_runs!$A$2:$A${nrun}'
    for c in CONFIGS:
        r += 1
        body(ws.cell(r, 1, c), font=BOLD)
        hcells = []
        for j in range(3):
            base = 2 + 4 * j
            sref = f'{get_column_letter(base)}${seed_row}'
            cnt = f'COUNTIFS({R},$A{r},{S},{sref})'
            for k, col in enumerate(['D', 'E', 'F']):
                f = f'=IF({cnt}=3,100*AVERAGEIFS(Raw_runs!${col}$2:${col}${nrun},{R},$A{r},{S},{sref}),"")'
                body(ws.cell(r, base + k, f), '0.00')
            body(ws.cell(r, base + 3, f'={cnt}'), '0')
            hcells.append(f'{get_column_letter(base)}{r}')
        rng = ','.join(hcells)
        body(ws.cell(r, 14, f'=IF(COUNT({rng})=0,"",AVERAGE({rng}))'), '0.00')
        body(ws.cell(r, 15, f'=IF(COUNT({rng})<2,"",STDEV({rng}))'), '0.00')
        body(ws.cell(r, 16, f'=IFERROR(100*AVERAGEIFS(Raw_runs!$G$2:$G${nrun},{R},$A{r},{S},605),"")'), '0.00')
        body(ws.cell(r, 17, f'=IF(COUNTIFS({R},$A{r},{S},605)=0,"",SUMIFS(Raw_runs!$L$2:$L${nrun},{R},$A{r},{S},605))'), '0')
    last = r
    r += 1
    ws.cell(r, 1, 'Ô trống = seed chưa đủ 3 fold. "#fold" cho biết tiến độ. H std chỉ có khi ≥ 2 seed đủ 3 fold.').font = NOTE

    # E. post-hoc summary
    r += 2
    r = section(ws, r, 'E. Kiểm định H4: TCT vs ngưỡng post-hoc (H %, trung bình 3 fold) — công thức từ Raw_posthoc')
    strategies = ['fixed', 'glob_val', 'attr_val', 'kappa_val', 'attr_oracle']
    header(ws, r, ['Config', 'Seed'] + strategies + ['#fold'])
    PR, PS, PT = (f'Raw_posthoc!${x}$2:${x}${naud}' for x in 'BAD')
    for seed in (605, 606):
        cfgs = sorted({a[1] for a in aud if a[0] == seed}, key=CONFIGS.index)
        for c in cfgs:
            r += 1
            body(ws.cell(r, 1, c), font=BOLD)
            body(ws.cell(r, 2, seed))
            for k, st in enumerate(strategies):
                f = (f'=IF(COUNTIFS({PR},$A{r},{PS},$B{r},{PT},"{st}")=3,'
                     f'100*AVERAGEIFS(Raw_posthoc!$F$2:$F${naud},{PR},$A{r},{PS},$B{r},{PT},"{st}"),"")')
                body(ws.cell(r, 3 + k, f), '0.00')
            body(ws.cell(r, 8, f'=COUNTIFS({PR},$A{r},{PS},$B{r},{PT},"fixed")'), '0')
    r += 1
    ws.cell(r, 1, 'fixed = 0.5; glob_val = 1 offset chung chọn trên source val; attr_val = ngưỡng riêng từng thuộc tính trên source val; '
                  'kappa_val = τ = π^κ·0.5^(1−κ) với κ chọn trên source val; attr_oracle = chỉnh trên held-out (trần, KHÔNG hợp lệ).').font = NOTE
    r += 2
    r = section(ws, r, 'F. Số tổng hợp đã báo cáo (seed 605, giá trị nhập tay từ analysis/report_2026-12-11.md)')
    header(ws, r, ['Phương pháp', 'H (%)', 'Ghi chú'])
    fixed_rows = [
        ('TCT, κ chọn trên source val (Mkt C8b, PA C8c, PETA C8c)', 82.03, 'Mục tiêu hướng (b): phải > post-hoc tốt nhất'),
        ('TCT + offset κ', 82.36, ''),
        ('C0 + kappa_val (post-hoc tốt nhất trên C0)', 81.79, ''),
        ('C1 + attr_val', 82.35, 'seed 606: 82.52'),
        ('C7 CAPS (fixed 0.5)', 82.80, 'Tốt nhất hiện tại'),
        ('H1: flood dự đoán đúng', '31/34', '0 unexpected; 3 miss có τ_eff ∈ [−0.004, −0.001]'),
        ('H3: chênh mA ở F1 = 82', 5.5, 'mA spread 9.8 vs AUC spread 1.3'),
    ]
    for t in fixed_rows:
        r += 1
        for j, v in enumerate(t, 1):
            c = ws.cell(r, j, v)
            body(c, '0.00' if j == 2 and isinstance(v, float) else None)
            if j == 2:
                c.font = Font(name=F, size=10, color='0000FF')
                c.comment = Comment('Nhập tay từ analysis/report_2026-12-11.md (threshold_audit seed 605).', 'build')
    r += 2
    r = section(ws, r, 'G. Còn phải chạy để đủ bảng')
    todo = [
        'Seed 607 toàn bộ G1 (39 fold) → bảng D có mean ± std 3 seed',
        'threshold_audit cho seed 606 đủ C6–C9 và seed 607',
        'Baseline BCTS + EM (Alexandari 2020), Jia-weight; TCT biến thể F1-target, + cap, + offset',
        'Stage 2: C9b, C10, G2_cRT (cần κ* chọn trên source val)',
        'Dataset thứ 2: D3/D4/D5 (converter K8) hoặc D2 khi có ảnh RAPv2',
        'Backbone L: DINOv3-L / PE-L (benchmark xong mới ước lượng thời gian)',
    ]
    for t in todo:
        c = ws.cell(r, 1, '• ' + t)
        c.font, c.fill = BODY, TODO
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
        r += 1
    ws.freeze_panes = 'B1'

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT, len(PAPERS), 'papers', len(runs), 'runs', len(aud), 'audit rows', f'summary rows {first}-{last}')


if __name__ == '__main__':
    main()
