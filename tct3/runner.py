"""Portable continuation of the MetaCLIP refits. Training requires an explicit action."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TCT_DATA", ROOT)).resolve()
OUT = Path(os.environ.get("TCT_OUT", ROOT / "runs/tct3")).resolve()
FOLDS = ("PA100k", "Market1501", "PETA")
SEEDS = (605, 606, 607)
MODELS = ("C7", "C12all")
WEIGHTS = Path("weights_own/metaclip_b16/pytorch_model.bin")
ANNOTATIONS = {
    "train": "e42084aa43b31d4074624265b8239437afc6e47a359a8c0129fae4513a77d424",
    "val": "783be600e359052c9dafe856cbfa2aee45bbd4e3eac10309394e2388bcf7c2bc",
}


def bb(seed, fold, enc):
    return Path(f"runs/lodo/BB_{enc}_s{seed}") / fold


def required(seeds):
    yield WEIGHTS
    for part, digest in ANNOTATIONS.items():
        rel = Path(f"ann/{part}/gt.csv")
        path = DATA / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or different split: {path}")
        yield rel
        with path.open() as fh:
            for row in csv.DictReader(fh):
                yield Path("images") / row["# image"]
    for seed in seeds:
        for f in FOLDS:
            for enc in MODELS:
                yield bb(seed, f, enc) / "best_ema.pth"
                yield bb(seed, f, enc) / "probe.npz"
            if seed == 605:
                yield bb(seed, f, "C7") / "probe_val.npz"


def check(seeds, listing=False):
    paths = list(dict.fromkeys(required(seeds)))
    missing = [str(p) for p in paths if not (DATA / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} missing under {DATA}: {missing[:5]}")
    if listing:
        for path in paths:
            print(path)
        return
    for f in FOLDS:
        if not (ROOT / f"research/tau/C7_{f}.json").is_file():
            raise SystemExit(f"Missing threshold map for {f}")
    import torch
    from budget import Budget
    budget = Budget(DATA)
    for f in FOLDS:
        budget.scores(DATA / bb(605, f, "C7"), f, True)
    subprocess.run([sys.executable, "src/train.py", "--help"], check=True,
                   stdout=subprocess.DEVNULL, cwd=ROOT)
    print(f"Checked {len(paths)} files, splits and source probe labels. CUDA: {torch.cuda.is_available()}")


def jobs(stage, seeds):
    for seed in seeds:
        for f in FOLDS:
            encoders = ("C7",) if stage == "P2_warm" else MODELS
            for enc in encoders:
                for head in (("C0",) if stage == "BCE" else MODELS):
                    yield stage, seed, f, enc, head


def name(job):
    return "_".join(map(str, job))


def command(job):
    stage, seed, f, enc, head = job
    argv = [sys.executable, "-u", "src/train.py",
            "--train-csv", DATA / "ann/train/gt.csv", "--val-csv", DATA / "ann/val/gt.csv",
            "--image-root", DATA / "images", "--output-dir", OUT / name(job),
            "--held-out-domain", f, "--arch", "b16", "--weights", (DATA / WEIGHTS).parent,
            "--size", "256", "128", "--llrd", "0.8", "--workers", "4", "--unfreeze", "0",
            "--ft-samples", "60000", "--epochs", "3", "--lp-epochs", "0", "--seed", seed,
            "--init-from", DATA / bb(seed, f, enc) / "best_ema.pth",
            "--label-smoothing", "0" if head == "C0" else "0.1",
            "--head-lr", "0.001", "--ema", "0"]
    if stage != "P2_warm":
        argv.append("--reinit-head")
    if head == "C7":
        argv.extend(["--pos-power", "0.5", "--neg-pstar-cap", "0.38"])
    elif head == "C12all":
        argv.extend(["--tct-tau-json", f"research/tau/C7_{f}.json", "--tct-scope", "all"])
    else:
        argv.extend(["--pos-power", "0"])
    return list(map(str, argv))


def complete(job):
    folder = OUT / name(job)
    return all((folder / file).is_file() and (folder / file).stat().st_size
               for file in ("metrics.json", "probe.npz", "probe_val.npz", "best_ema.pth", "DONE"))


def run(job):
    key = name(job)
    if complete(job):
        print("skip", key)
        return
    if (OUT / "STOP").exists():
        raise SystemExit("STOP set, stopped between runs")
    if shutil.disk_usage(OUT).free < 2 * 2**30:
        raise SystemExit("Less than 2 GiB free on output volume")
    folder = OUT / key
    if folder.exists():
        folder.rename(OUT / f"interrupted-{key}-{time.time_ns()}")
    log = OUT / f"{key}.log"
    cmd = command(job)
    print(time.strftime("%F %T"), "start", key, log)
    with log.open("a") as fh:
        print(shlex.join(cmd), file=fh, flush=True)
        result = subprocess.run(["timeout", "-k", "30s", os.getenv("TCT_TIMEOUT", "1200s"), *cmd],
                                cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"Failed {key} ({result.returncode}), inspect {log}")
    meta = json.loads((folder / "metrics.json").read_text())
    if meta["unfreeze"] or meta["ema"] or meta["reinit_head"] != (job[0] != "P2_warm"):
        raise SystemExit(f"Invalid training configuration: {key}")
    (folder / "DONE").write_text(key + "\n")
    if not complete(job):
        raise SystemExit(f"Incomplete output: {key}")
    print(time.strftime("%F %T"), "done", key)


def decide():
    """Only source calibration can unlock P2 repeats."""
    import pandas as pd
    from budget import Budget, cols
    data = Budget(DATA)
    rows = []
    for fold in FOLDS:
        base = DATA / bb(605, fold, "C7")
        for mode, path in [("joint", base)] + [
            (h, OUT / name(("P2_warm", 605, fold, "C7", h))) for h in MODELS
        ]:
            values = data.scores(path, fold, True)[cols].mean()
            rows.append(dict(fold=fold, mode=mode, **values.to_dict()))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "source_gate.csv", index=False)
    late = scores.pivot(index="fold", columns="mode", values="late")
    means = scores.groupby("mode")[cols].mean()
    passed = bool(means.loc["C12all", "late"] > means.loc[["joint","C7"],"late"].max()
                  and (late.C12all > late.C7).sum() >= 2
                  and all(means.loc["C12all", k] >= means.loc["joint", k] - .25
                          for k in ("early","middle")))
    print("P2 source gate:", "PASS" if passed else "STOP")
    return passed


def summarize():
    import pandas as pd
    from budget import Budget, cols
    data = Budget(DATA)
    all_rows = []
    for stage in ("P1_raw", "P2_warm", "BCE"):
        for job in jobs(stage, SEEDS):
            if complete(job):
                _, seed, fold, enc, head = job
                scores = data.scores(OUT / name(job), fold, False)
                all_rows.append(scores.assign(stage=stage, seed=seed, fold=fold, encoder=enc, head=head))
    if not all_rows:
        raise SystemExit("No completed TCT3 jobs")
    tested = pd.concat(all_rows)
    ema = os.getenv("TCT_EMA")
    for seed, fold, enc in tested[["seed","fold","encoder"]].drop_duplicates().itertuples(index=False, name=None):
        base = data.scores(DATA / bb(seed, fold, enc), fold, False)
        all_rows.append(base.assign(stage="joint",seed=seed,fold=fold,encoder=enc,head=enc))
    if ema:
        for _, seed, fold, enc, head in tested.loc[tested.stage=="P1_raw", ["stage","seed","fold","encoder","head"]].drop_duplicates().itertuples(index=False, name=None):
            old = data.scores(Path(ema)/f"{seed}_{fold}_{enc}_{head}", fold, False)
            all_rows.append(old.assign(stage="P1_ema",seed=seed,fold=fold,encoder=enc,head=head))
    rows = pd.concat(all_rows)
    contrasts = []
    for stage, subset in rows[rows.stage.isin(["P1_raw","P1_ema"])].groupby("stage"):
        wide = subset.pivot(index=["fold","seed","label"], columns=["encoder","head"], values=cols).dropna()
        if len(wide.columns)!=4*len(cols) or wide.empty:
            continue
        a,b,c,d = [wide.xs((e,h),level=(1,2),axis=1) for e in MODELS for h in MODELS]
        for effect, result in {"encoder":(a+b-c-d)/2, "head":(a+c-b-d)/2,
                               "interaction":a-b-c+d}.items():
            contrasts.append(result.reset_index().assign(stage=stage,effect=effect))
    if contrasts:
        pd.concat(contrasts).to_csv(OUT/"effects.csv",index=False)
    rows.to_csv(OUT / "per_label.csv", index=False)
    summary = rows.groupby(["stage","encoder","head"])[cols].mean()
    summary.to_csv(OUT / "summary.csv")
    print(summary.round(3))
    print("Rows per cell (51 per full seed):")
    print(rows.groupby(["stage","encoder","head"]).size())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="plan",
                        choices=["files","check","plan","status","pilot","continue","bce","summary"])
    parser.add_argument("--pilot-only", action="store_true", help="check/list seed 605 inputs only")
    args = parser.parse_args()
    if args.pilot_only and args.action not in ("files","check"):
        parser.error("--pilot-only applies only to files and check")
    if args.action in ("files","check"):
        return check((605,) if args.pilot_only else SEEDS, args.action=="files")
    pilot = [*jobs("P1_raw",[605]), *jobs("P2_warm",[605])]
    p1 = list(jobs("P1_raw", SEEDS[1:]))
    p2 = list(jobs("P2_warm", SEEDS[1:]))
    bce = list(jobs("BCE", SEEDS))
    if args.action in ("plan","status"):
        for group, batch in (("pilot",pilot),("P1 repeat",p1),("P2 if gate passes",p2),("optional BCE",bce)):
            print(f"{group}: {sum(map(complete,batch))}/{len(batch)}")
            if args.action=="plan":
                for job in batch:
                    print(shlex.join(command(job)))
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT / "runner.lock").open("w") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another runner is using {OUT}")
        if args.action == "summary":
            return summarize()
        check([605] if args.action=="pilot" else SEEDS)
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("No visible CUDA GPU, refusing accidental CPU training")
        if args.action=="bce":
            for job in bce:
                run(job)
        else:
            for job in pilot:
                run(job)
            passed = decide()
            if args.action=="continue":
                for job in p1 + (p2 if passed else []):
                    run(job)
        summarize()


if __name__=="__main__":
    main()
