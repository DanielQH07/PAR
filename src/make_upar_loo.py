"""Write the official UPAR leave-one-out (LOO) split, restricted to the three domains with images.

UPAR (Specker et al., WACV 2023) defines LOO partitions 2/4/6/8 in dataset_all.pkl: train on three
sub-datasets, test on the official *test* split of the fourth. RAPv2 images are not available here,
so RAP2 rows are dropped: each fold trains on the official train split of the two other domains,
selects on their official val split and is scored on the official test split of the held-out domain.

Facts checked on 2026-12-11 against ann/ (challenge 2027 files):
  - challenge val  PA100k (9,986) and PETA (6,963)  == official UPAR test split (same images);
  - challenge val  Market1501 (16,458) == official test (13,093) + official val (3,365);
  - challenge train == official train, except Market1501 (10,000 of 12,924 images).
So the LODO numbers so far already use the official test images for PA100k and PETA.

Output (same CSV format as ann/, paths relative to images/):
  ann_loo/train/gt.csv              official train, Market1501 + PA100k + PETA
  ann_loo/<fold>/val/gt.csv         official val of the two source domains + official test of <fold>
Usage:  python src/make_upar_loo.py [--pkl data/rapv2/upar_reference/UPAR/dataset_all.pkl] [--out ann_loo]
Train:  src/train.py --train-csv ann_loo/train/gt.csv --val-csv ann_loo/<fold>/val/gt.csv --held-out-domain <fold>
"""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

DOMAINS = ('Market1501', 'PA100k', 'PETA')  # dataset_ids 0, 1, 2 in dataset_all.pkl (3 = RAP2)
PATH_MAP = {'PA100k/data/': 'PA100k/release_data/release_data/'}  # pkl layout -> download_datasets.py layout


def to_local(name):
    for a, b in PATH_MAP.items():
        if name.startswith(a):
            return b + name[len(a):]
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', type=Path, default=Path('data/rapv2/upar_reference/UPAR/dataset_all.pkl'))
    ap.add_argument('--header-from', type=Path, default=Path('ann/train/gt.csv'))
    ap.add_argument('--image-root', type=Path, default=Path('images'))
    ap.add_argument('--out', type=Path, default=Path('ann_loo'))
    a = ap.parse_args()
    d = pickle.load(open(a.pkl, 'rb'))
    header = next(csv.reader(open(a.header_from)))
    assert [h.strip() for h in header[1:]] == list(d.attr_name), 'attribute order differs from ann/'
    names = np.array([to_local(n) for n in d.image_name])
    ids = np.asarray(d.dataset_ids)
    labels = np.asarray(d.label)
    P = d.partition
    # partition 0 = all data: train / val lists, and test = one index list per sub-dataset
    train_idx = np.asarray(P.train[0])
    val_idx = np.asarray(P.val[0])
    test_idx = [np.asarray(t) for t in P.test[0]]

    def rows(idx):
        idx = idx[ids[idx] < 3]  # drop RAP2 (no images)
        bad = labels[idx] > 1
        if bad.any():
            raise SystemExit(f'{int(bad.sum())} label entries > 1 in non-RAP rows: decide how to map them first')
        return [[names[i]] + labels[i].astype(int).tolist() for i in idx]

    def write(path, rs):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rs)
        print(f'{path}: {len(rs)} rows')

    train_rows = rows(train_idx)
    write(a.out / 'train' / 'gt.csv', train_rows)
    for k, dom in enumerate(DOMAINS):
        src_val = [r for r in rows(val_idx) if not r[0].startswith(dom + '/')]
        held = rows(test_idx[k])
        assert all(r[0].startswith(dom + '/') for r in held)
        write(a.out / dom / 'val' / 'gt.csv', src_val + held)
    missing = [r[0] for r in train_rows[::500] if not (a.image_root / r[0]).exists()]
    print('image check (every 500th train row):', 'ok' if not missing else f'missing e.g. {missing[:3]}')


if __name__ == '__main__':
    main()
