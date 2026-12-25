"""Source labels and image manifests only. Scoring opens held-out labels separately."""

import sys, os, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
from clip_vit import CLIP_MEAN, CLIP_STD
from train_dg_2027 import Images

BASE = ROOT.parents[1]
REPO = Path(os.getenv("PAR_DATA", BASE / "PAR"))
OLD = BASE / "tta_pilot"
COCO = Path(os.getenv("COCO_ROOT", BASE / "data_coco"))
PT = Path(os.getenv("METACLIP", REPO / "weights_own/metaclip_b16"))
FOLDS = ["PA100k", "Market1501", "PETA"]


def output(coco):
    return ROOT / "results" / ("server2_coco" if coco else "server1_upar")


class CocoImages:
    def __init__(self, paths, aug=False):
        self.paths = paths
        self.aug = aug

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(COCO / self.paths[i]) as f:
            im = f.convert("RGB")
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize(
            (max(224, round(w * s)), max(224, round(h * s))), Image.Resampling.BICUBIC
        )
        l, t = (im.width - 224) // 2, (im.height - 224) // 2
        x = torch.from_numpy(
            np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255
        ).permute(2, 0, 1)
        x = (x - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[
            :, None, None
        ]
        return x.flip(-1) if self.aug and np.random.rand() < 0.5 else x


def annotations(split):
    with open(COCO / f"annotations/instances_{split}.json") as f:
        obj = json.load(f)
    names = {c["id"]: c["name"] for c in obj["categories"]}
    cols = {k: i for i, k in enumerate(sorted(names))}
    files = {i["id"]: split + "/" + i["file_name"] for i in obj["images"]}
    ids = {k: i for i, k in enumerate(sorted(files))}
    y = np.zeros((len(ids), 80), np.float32)
    for a in obj["annotations"]:
        y[ids[a["image_id"]], cols[a["category_id"]]] = 1
    return np.array([files[k] for k in ids]), y, np.array([names[k] for k in cols])


class Data:
    def __init__(self, fold):
        self.fold = fold
        self.coco = fold == "COCO"
        self.cache = output(self.coco) / "caches" / fold
        self.cache.mkdir(exist_ok=True, parents=True)
        if self.coco:
            p, y, self.names = annotations("train2017")
            assert len(y) == 118287
            v = np.zeros(len(y), bool)
            v[np.random.default_rng(2027).permutation(len(y))[: len(y) // 10]] = True
            self.y, self.val = y[~v], y[v]
            test = sorted("val2017/" + x.name for x in (COCO / "val2017").glob("*.jpg"))
            assert len(test) == 5000
            self.paths = [p[~v], p[v], np.array(test)]
            self.mask = np.ones_like(self.y)
            self.pi = self.y.mean(0, dtype=float)
            self.w = np.sqrt((1 - self.pi) / self.pi)
        else:
            d = OLD / fold
            train, val = [
                pd.read_csv(d / f"{s}.csv", index_col=0) for s in ["train", "val"]
            ]
            self.y, self.val = [a.to_numpy(np.float32) for a in (train, val)]
            self.mask = (
                train.groupby(train.index.str.split("/").str[0])
                .transform("max")
                .to_numpy(np.float32)
            )
            prior = np.load(d / "prior.npz")
            self.pi, self.w, self.names = [prior[k] for k in ["pi", "w", "names"]]
            np.testing.assert_array_equal(train.columns, self.names)
            np.testing.assert_array_equal(val.columns, self.names)
            np.testing.assert_allclose(self.pi, self.y.mean(0, dtype=float))
            m = np.load(d / "inputs.npz")
            order = np.random.default_rng(42).permutation(np.flatnonzero(m["keep"]))
            assert (~m["keep"]).sum() == 5 * (fold == "PETA")
            self.paths = [train.index.values, val.index.values, m["paths"][order]]
            assert all(
                not str(p).startswith(fold + "/") for a in self.paths[:2] for p in a
            )
            for tag in ["C0", "BB_C7"]:
                np.testing.assert_array_equal(
                    order, np.load(d / "stream" / tag / "order.npy")
                )

    def dataset(self, paths):
        return (
            CocoImages(paths)
            if self.coco
            else Images([(p,) for p in paths], REPO / "images", (256, 128))
        )

    def checkpoint(self, model):
        if self.coco:
            return Path(os.getenv("COCO_" + model, self.cache / f"{model}_s605.pt"))
        d = (
            OLD / self.fold / "C0"
            if model == "C0"
            else REPO / "runs/lodo/BB_C7_s605" / self.fold
        )
        return d / "best_ema.pth"
