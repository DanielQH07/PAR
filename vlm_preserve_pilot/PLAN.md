# VLM semantic preservation · 48-hour pilot

Does fine-tuning MetaCLIP-B/16 on imbalanced multi-label data erode image–text alignment more for rare classes? Measure the loss separately from the benefit of preserving the original representation. Endpoints alone cannot establish a faster rate over time. One seed (605), public validation, exploratory evidence only.

## Server 2 · MS-COCO 2017 · Exp 4

If COCO is missing, run `bash download_coco.sh /data/coco` from this directory. The script downloads the three official COCO archives via HTTPS from the COCO S3 bucket, resumes interrupted downloads, checks SHA-256 against the archives from Server 1, and verifies image filenames and category IDs against the annotations. Allow about 40 GB for the archives and extracted data, plus space for checkpoints and feature caches. No Hugging Face token is required for COCO.

From the repository root on a CUDA BF16 machine with PyTorch, Python 3.11+, numpy, pandas, scipy, scikit-learn, matplotlib, Pillow, easydict, transformers and ftfy installed, run

```bash
git fetch origin vlm
git switch vlm
cd vlm_preserve_pilot
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export COCO_ROOT=/data/coco
export METACLIP=/weights/metaclip_b16
# Optional offline tokenizer directory, otherwise openai/clip-vit-base-patch16
# export CLIP_TOKENIZER=/weights/clip-tokenizer
# Optional existing checkpoint paths. Leave BCE unset to rebuild from scratch.
# export COCO_BCE=/weights/BCE_s605.pt
# export COCO_C7=/weights/C7_s605.pt
set -eo pipefail
python -u src/run.py coco --rebuild-bce 2>&1 | tee results/server2_coco/run.log
python -u src/score.py coco
git add results/server2_coco
git diff --cached --stat
git commit -m 'results(vlm): COCO seed 605' -- results/server2_coco
git pull --rebase origin vlm
git push origin HEAD:vlm
```

COCO_ROOT contains train2017/*.jpg, val2017/*.jpg and annotations/instances_{train2017,val2017}.json. METACLIP contains config.json and pytorch_model.bin from the Hugging Face MetaCLIP B/16 full CLIP model (facebook/metaclip-b16-fullcc2.5b, verify against the original local weights before comparison). Supply ONLY a checkpoint from the split below. torch.save dictionary keys are vision (repo src/clip_vit.CLIPVision at 224 square, state_dict) and head (torch.nn.Linear(768,80), state_dict). External checkpoint paths must exist if set. NPZ logits cannot reconstruct the encoder. If missing, --rebuild-bce fits a local BCE checkpoint in results/server2_coco/caches/COCO. No automatic C7 reconstruction. Only commit Server 2 results. Keep the entire cache local and start with an empty cache if changing inputs.

Sort category IDs and image IDs ascending. Mark presence for every instance including crowd. First floor(N/10) rows of NumPy default_rng(2027) permutation of 118287 train2017 images are source-val. Fit on the other 106459. Evaluate once on all 5000 val2017 images after sealing predictions. Rebuild follows E8 with 224 bicubic short-side resize and center crop, CLIP normalization, train flips, two epochs, batch 64, AdamW decay .05, OneCycle 5% warmup, peak backbone/head LR 1e-5/1e-3. Historical BCE ~85.40 mAP is context only. Report actual reproduction even if different.

4A compares fixed text projections of pretrained and FT CLS on three photo prompts per category, normalized before and after averaging. Report most and least prevalent 20 classes on the fit split, ties by category ID. 4B uses alpha 0/.1/.2/.3/.5 for raw and refit heads. 4C uses frozen representations and the raw FT and source-trained PT heads for uniform and gated fusion plus the dual head. Use BCE primarily, C7 if supplied. Same selection and evaluation rules as below.

## Server 1 · UPAR · Exp 1–3

Use the sibling PAR data repo, tta_pilot manifests and research_audit group registry from the original server. Worktree location is BASE/vlm. PAR_DATA defaults to BASE/PAR. In vlm_preserve_pilot run

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -u src/score.py sanity && python -u src/run.py upar && python -u src/score.py upar
```

C7 primary from PAR/runs/lodo/BB_C7_s605/FOLD/best_ema.pth, secondary rebuilt C0 from tta_pilot/FOLD/C0/best_ema.pth. Each fold holds out PA100k, Market1501 or PETA. The existing fixed manifest excludes five PETA duplicates. Seed 42 order and batch 64 on target reproduce native64 predictions exactly. Check the cached baseline first and compare fresh logits bitwise. All encoders use the same 256×128 aspect-preserving mean-padded CLIP transform with resized pretrained positional embeddings. No augmentation in frozen feature fitting. Write only results/server1_upar.

1. Compare normalized projected CLS against identical frozen Phase 3 text contrasts (configs/upar_prompts.json, positive minus negative, four templates per side, pretrained logit scale). Measure change FT minus PT in AP points by class and Spearman of log source prevalence with change on valid queries per fold. Positive correlation is consistent with more rare forgetting. Check absolute changes too.
2. Interpolate each vision tensor (1−alpha)FT + alpha PT at 0/.1/.2/.3/.4/.5. Keep the original classifier for WiseRaw. For WiseRefit fit a fresh linear classifier on pooled post-LN CLS at each alpha. Include alpha zero refit to isolate classifier effects.
3. Cache source train/val and held-out FT and PT features. Fit PT heads with C7 and unweighted smoothed BCE. 3A combines logits (1−gamma)FT + gamma PT. 3B replaces gamma with gamma times min(1,(.05/pi)^beta), beta .5/1/2. Gamma grid 0/.1/.2/.3/.4/.5/.75/1. 3C fits a joint linear head on [FT,PT] with the FT loss and reports per-class PT weight norm divided by the sum of both norms, plus Spearman vs prevalence. 3D three-way ZS fusion is optional and omitted in this pilot.

## Leakage boundary and estimation

Never use target labels, target prevalence, support or scores to select a model, epoch, alpha, gamma, beta, threshold, prompts, or stopping. Training reads disjoint source CSVs or train2017 annotations and unlabeled target paths only. Fixed legacy checkpoints are inherited, including previously studied C7 cap. Sanity is a fixed reproduction check only. Score after all manifests are sealed. Use pooled source train prevalence including zero-coded labels. Mask domain–attribute pairs without train positives for UPAR fitting. For C7 use sqrt negative/positive weights and epsilon .1 with negative optimum capped at .38 via repo tct.coefficients. Smooth uses epsilon .1 and unit weights. C0/BCE use hard labels. All new linear heads use 10 epochs AdamW LR .001, decay .01, batch 1024. Select epoch and each family’s grid on pooled source-val macro AP over nonconstant columns, first tie wins. Diagnostic rows end in a numeric grid index. Rows without indices use source selection. Tune one global probability threshold per predictor on source-val H over .05 to .95 step .05, ties closest to .5. Report logit cutoffs and default probability .5 with strict greater-than.

All scores in percentage points. AP is non-interpolated sklearn AP on logits, macro over columns containing both classes. Common UPAR prevalence ≥5%. Rare <5% with ≥50 positive target images and ≥20 positive groups for scoring only (13/11/14 queries). Mean is equal-weight mean of three domains. Early/Middle/Late are mean rare recall integrated uniformly over log review fraction within [.001,.01], [.01,.1], [.1,1] respectively, linear expected recall within ties. For columns with positives mA averages (TPR+TNR)/2. F1 is harmonic mean of mean per-image precision and mean per-image recall, empty denominators score zero. H is harmonic mean of mA and F1. Same rules on COCO, with frequency quartiles above.

Paired bootstrap 500 draws within each fold resampling registry groups (COCO images), same draws for each predictor, fixed query sets, zero AP on draws missing positives. Report 2.5/97.5 percentiles of paired AP differences for all, common and rare against raw source (ZS against PT). Average paired draws for UPAR mean. Intervals condition on this seed, domains and selected models.

## Decision after both pushes

Run python src/merge.py. Primary contrast fixed before scoring is Gated-C7 vs C7 Source on UPAR and Gated-BCE vs BCE Source on COCO. Other rows diagnostic. STRONG GO requires ≥+1.5 UPAR mean Rare AP and positive on every domain including PETA, plus positive COCO Rare-20 AP and mAP. MODERATE GO requires +0.8 through +1.5 and both COCO gains. NO-GO if UPAR ≤+0.78 or either COCO gain ≤0. Uncovered cases are inconclusive. No final decision until both tasks are complete.
