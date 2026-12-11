"""Prepare and score the official UPAR RAP2 test partition from the repository root."""

import argparse
import csv
import json
import pickle
import time
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from evaluate_cached_head import challenge_score
from eval_heldout_variants import load
from train_dg_2027 import Images, read_rows

SOURCE_CSV = Path("ann/train/gt.csv")
REFERENCE = Path("data/rapv2/upar_reference/UPAR/dataset_all.pkl")
TEST_CSV = Path("data/rapv2/upar_rap2_test.csv")
EXPECTED_PARTITION = 15_817
EXPECTED_BINARY = 15_788


def attribute_header():
    with SOURCE_CSV.open(newline="") as stream:
        return next(csv.reader(stream))


def is_rap_path(name):
    parts = PurePosixPath(name).parts
    return len(parts) == 3 and parts[:2] == ("RAP2", "RAP_dataset") and parts[2] != ".."


def prepare():
    # This pickle is from the official UPAR repository pinned in the run plan.
    with REFERENCE.open("rb") as stream:
        annotations = pickle.load(stream)
    header = attribute_header()
    if annotations.attr_name != header[1:]:
        raise ValueError("RAP2 and UPAR 2027 attribute order differs")
    rows = []
    missing_gender = 0
    gender = header[1:].index("Gender-Female")
    for split in annotations.partition.test[0]:
        for index in split:
            name = annotations.image_name[index]
            if is_rap_path(name):
                y = annotations.label[index]
                if y[gender] == 2 and np.isin(np.delete(y, gender), [0, 1]).all():
                    missing_gender += 1
                    continue
                if not np.isin(y, [0, 1]).all():
                    raise ValueError(f"Unexpected label values for {name}")
                rows.append([name, *y.astype(int).tolist()])
    if (len(rows) + missing_gender != EXPECTED_PARTITION
        or len(rows) != EXPECTED_BINARY or len({row[0] for row in rows}) != EXPECTED_BINARY):
        raise ValueError(f"Unexpected UPAR RAP2 test partition: {len(rows)} rows")
    scratch = TEST_CSV.with_suffix(".tmp")
    with scratch.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    scratch.replace(TEST_CSV)
    print(f"{TEST_CSV}: {len(rows)} images, {len(header) - 1} attributes, "
          f"excluded {missing_gender} rows with non-binary gender labels")


def audit(image_root):
    names, rows = read_rows(TEST_CSV)
    if names != attribute_header()[1:] or len(rows) != EXPECTED_BINARY:
        raise ValueError("Unexpected CSV schema or row count")
    paths = [row[0] for row in rows]
    if len(set(paths)) != EXPECTED_BINARY or not all(map(is_rap_path, paths)):
        raise ValueError("Invalid or duplicate RAP2 paths")
    missing = [name for name in paths if not (image_root / name).is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)}/{len(paths)} RAP2 images under {image_root}; first: {missing[0]}")
    print(f"All {len(paths)} RAP2 test paths found under {image_root}")
    return names, rows


def evaluate(run, rows, names, image_root, output, device, batch_size, workers):
    started = time.monotonic()
    recipe = json.loads((run / "metrics.json").read_text())
    unsupported = ("extra_head", "attr_tokens", "fuse", "softcap", "pseudo_word_text")
    if (recipe.get("arch") != "b16" or recipe.get("head") != "linear"
        or recipe.get("held_out_domain") is not None
        or any(recipe.get(key) not in (None, 0, [], "none") for key in unsupported)):
        raise ValueError(f"Expected a plain full-source MetaCLIP-B/16 checkpoint: {run}")
    model, size, _ = load("dg", run, None)
    model.to(device).eval()
    # The loader's integer domain field is unused. Metrics use RAP2 explicitly.
    data = Images(rows, image_root, size, domain_index=0)
    loader = DataLoader(data, batch_size=batch_size, num_workers=workers,
                        multiprocessing_context="spawn" if workers else None)
    chunks = []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for images, _, _ in loader:
            chunks.append(model(images.to(device)).float().cpu())
    logits = torch.cat(chunks)
    labels = data.labels
    probabilities = logits.sigmoid().numpy()
    scores = challenge_score(labels, probabilities, ["RAP2"] * len(rows))
    valid = (labels.sum(0) > 0) & (labels.sum(0) < len(rows))
    scores.update({
        "run": str(run),
        "seed": recipe["seed"],
        "seconds": time.monotonic() - started,
        "macro_ap": float(average_precision_score(labels[:, valid], logits.numpy()[:, valid])),
        "macro_auc": float(roc_auc_score(labels[:, valid], logits.numpy()[:, valid])),
        "scorer": "local challenge_score at 0.5",
        "device": str(device),
    })
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "probe.npz", logits=logits.numpy(), labels=labels,
                        paths=data.paths, attribute_names=names)
    (output / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(run.name, f"H={100 * scores['Challenge_Avg']:.2f}, {scores['seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="stage", required=True)
    subcommands.add_parser("prepare")
    audit_parser = subcommands.add_parser("audit")
    eval_parser = subcommands.add_parser("eval")
    for subcommand in (audit_parser, eval_parser):
        subcommand.add_argument("--image-root", type=Path, default=Path("data/rapv2"))
    eval_parser.add_argument("--run", nargs="+", type=Path, required=True)
    eval_parser.add_argument("--out", type=Path, required=True)
    eval_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    eval_parser.add_argument("--batch-size", type=int, default=128)
    eval_parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        names, rows = audit(args.image_root)
        if args.stage == "eval":
            outputs = [args.out / run.name for run in args.run]
            if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
                parser.error("Each checkpoint must have a distinct, unused output directory.")
            for run, output in zip(args.run, outputs):
                evaluate(run, rows, names, args.image_root, output, torch.device(args.device),
                         args.batch_size, args.workers)


if __name__ == "__main__":
    main()
