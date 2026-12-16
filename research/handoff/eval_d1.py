"""Update D1 held-out metrics as the training queue finishes each fold."""
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def score(tag, fold):
    run = Path("runs/lodo") / tag / fold
    metrics = json.loads((run / "metrics.json").read_text())
    with np.load(run / "probe.npz") as probe:
        y, z = probe["labels"], probe["logits"]
    valid = (y.sum(0) > 0) & (y.sum(0) < len(y))
    y, z = y[:, valid], z[:, valid]
    raw = metrics["prepare"]["raw"]
    return {
        "tag": tag, "fold": fold, "prior_scope": metrics["tct"]["prior_scope"],
        "images": len(y), "valid_attributes": int(valid.sum()),
        "H_raw": raw["Challenge_Avg"], "H_cc": metrics["prepare"]["cc"]["Challenge_Avg"],
        "mA": raw["mA"], "Inst_F1": raw["Inst_F1"],
        "macro_auc": roc_auc_score(y, z, average="macro"),
        "macro_ap": average_precision_score(y, z, average="macro"),
    }


def main():
    with open("local/d1.jobs") as jobs:
        planned = [(tag, fold) for tag, fold, *_ in csv.reader(jobs, delimiter="\t")]
    baselines = [(f"G1_{config}_s607", fold) for config in ("C7", "C8c")
                 for fold in ("Market1501", "PA100k", "PETA")]
    baselines.extend((tag.replace("C12all", "C12"), fold)
                     for tag, fold in planned if "C12all" in tag)
    output = Path("logs/tct/d1_scores.csv")
    rows = {}
    while True:
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                                 "par-tct-d1.service"]).returncode == 0
        before = len(rows)
        for key in baselines + planned:
            tag, fold = key
            if key in rows or (Path("research/claims") / f"{tag}.{fold}.claimed").exists():
                continue
            if (Path("runs/lodo") / tag / fold / "metrics.json").exists():
                rows[key] = score(tag, fold)
        if len(rows) > before:
            temp = output.with_suffix(".tmp")
            with temp.open("w") as file:
                writer = csv.DictWriter(file, fieldnames=next(iter(rows.values())).keys())
                writer.writeheader()
                writer.writerows(rows.values())
            temp.replace(output)
            print(f"Scored {len(rows)} folds including baselines", flush=True)
        if not active:
            missing = set(planned).difference(rows)
            if missing:
                raise SystemExit(f"Missing folds: {sorted(missing)}")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
