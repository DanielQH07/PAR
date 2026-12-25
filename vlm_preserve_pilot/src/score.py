"""Offline evaluation only. Never import this module from training."""

import hashlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from data import *
from metrics import ap, decisions, bands, paired_draws, boot_ap


def evaluation(d):
    if d.coco:
        paths, y, names = annotations("val2017")
        np.testing.assert_array_equal(paths, d.paths[2])
        np.testing.assert_array_equal(names, d.names)
        order = np.argsort(d.pi, kind="stable")
        return y, np.arange(len(y)), order[:20], order[-20:]
    gt = pd.read_csv(REPO / "ann/val/gt.csv", index_col=0).loc[d.paths[2]]
    np.testing.assert_array_equal(gt.columns, d.names)
    roles = (
        pd.read_csv(BASE / "research_audit/followup/configs/source_candidate.csv.gz")
        .drop_duplicates("uid")
        .set_index("uid")
    )
    sel = roles.loc[[hashlib.sha256(p.encode()).hexdigest()[:12] for p in gt.index]]
    assert (sel.role != "exclude").all() and (sel.source == d.fold).all()
    n = gt.groupby(sel.group.values).max().sum().values
    valid = (gt.max() > gt.min()).values
    rare = valid & (d.pi < 0.05) & (n >= 20) & (gt.sum().values >= 50)
    return (
        gt.values,
        sel.group.values,
        np.flatnonzero(rare),
        np.flatnonzero(valid & (d.pi >= 0.05)),
    )


def sanity():
    rows = []
    for f in FOLDS:
        d = Data(f)
        y, _, r, _ = evaluation(d)
        z = np.load(OLD / f / "stream/BB_C7/native64.npy")
        a = ap(y, z)
        rows.append([len(r), decisions(y, z)["H"], np.nanmean(a), a[r].mean()])
    print("C7 native64", rows, np.mean(rows, 0))
    assert sum(t[0] for t in rows) == 38
    np.testing.assert_allclose(
        np.mean(rows, 0)[1:], [82.67, 65.68, 54.62], rtol=0, atol=0.005
    )


def score(coco):
    out = output(coco)
    folds = ["COCO"] if coco else FOLDS
    tags = ["BCE"] if coco else ["C7", "C0"]
    if coco and Data("COCO").checkpoint("C7").exists():
        tags.append("C7")
    assert all(
        (out / "caches" / f / t / "sealed").exists() for f in folds for t in tags
    )
    rows, details, ci = [], [], []
    for tag in tags:
        pooled = {}
        for i, f in enumerate(folds):
            d = Data(f)
            path = d.cache / tag
            y, group, r, c = evaluation(d)
            draws = paired_draws(group, 605 + i)
            share = np.load(path / "share.npy")
            boot = {}
            for rec in pd.read_csv(path / "manifest.csv").to_dict("records"):
                m = rec["method"]
                z = np.load(path / (m + ".npy"))
                a = ap(y, z)
                row = dict(
                    domain=f,
                    model=tag,
                    **rec,
                    mAP=np.nanmean(a),
                    RareAP=a[r].mean(),
                    CommonAP=a[c].mean(),
                    queries=len(r),
                    **decisions(y, z),
                )
                row.update(
                    {
                        k + "_tuned": v
                        for k, v in decisions(y, z, rec["threshold"]).items()
                    }
                )
                row.update(
                    zip(
                        ["Early", "Middle", "Late"],
                        np.mean([bands(y[:, j], z[:, j]) for j in r], 0),
                    )
                )
                rows.append(row)
                if m == "ZS-Pretrained":
                    pre = a
                if m == "ZS-FT":
                    post = a
                if m.split("-")[-1].isdigit():
                    continue
                idx = np.flatnonzero(np.isfinite(a))
                samples = np.stack([boot_ap(z[:, j], y[:, j], draws) for j in idx])
                np.testing.assert_allclose(samples[:, 0], a[idx], atol=1e-8)
                for key, subset in [("RareAP", r), ("CommonAP", c), ("mAP", idx)]:
                    boot[m, key] = samples[np.isin(idx, subset)].mean(0)
                boot[m, "RareMinusCommon"] = boot[m, "RareAP"] - boot[m, "CommonAP"]
            for j, name in enumerate(d.names):
                details.append(
                    dict(
                        domain=f,
                        model=tag,
                        label=name,
                        pi=d.pi[j],
                        rare=j in r,
                        common=j in c,
                        pt_share=share[j],
                        before=pre[j],
                        after=post[j],
                        delta=post[j] - pre[j],
                    )
                )
            for (m, key), samples in boot.items():
                ref = "ZS-Pretrained" if m.startswith("ZS") else "Source"
                diff = samples - boot[ref, key]
                pooled.setdefault((m, key, ref), []).append(diff)
                ci.append(
                    [
                        tag,
                        f,
                        m,
                        key,
                        ref,
                        diff[0],
                        *np.quantile(diff[1:], [0.025, 0.975]),
                    ]
                )
            print("scored", tag, f)
        if not coco:
            for (m, key, ref), values in pooled.items():
                assert len(values) == 3
                diff = np.mean(values, 0)
                ci.append(
                    [
                        tag,
                        "Mean",
                        m,
                        key,
                        ref,
                        diff[0],
                        *np.quantile(diff[1:], [0.025, 0.975]),
                    ]
                )
    df = pd.DataFrame(rows)
    if not coco:
        grouped = df.groupby(["model", "method"])
        avg = grouped[
            [
                "mAP",
                "RareAP",
                "CommonAP",
                "Early",
                "Middle",
                "Late",
                "mA",
                "F1",
                "H",
                "mA_tuned",
                "F1_tuned",
                "H_tuned",
            ]
        ].mean()
        avg["queries"] = grouped.queries.sum()
        assert (avg.queries == 38).all()
        df = pd.concat([df, avg.reset_index().assign(domain="Mean")], ignore_index=True)
    df.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(
        ci,
        columns=[
            "model",
            "domain",
            "method",
            "metric",
            "reference",
            "delta",
            "low",
            "high",
        ],
    ).to_csv(out / "paired_ci.csv", index=False)
    audit = pd.DataFrame(details)
    audit.to_csv(out / "audit.csv", index=False)
    report(out, tags, df, audit, coco)


def report(out, tags, df, audit, coco):
    label = "SERVER2_COCO" if coco else "SERVER1_UPAR"
    domain = "COCO" if coco else "Mean"
    lines = [
        "# " + label,
        "",
        "Seed 605. Source-only selection. Scores in percentage points. Diagnostics in scores.csv. See paired_ci.csv for paired 95% AP intervals.",
        "",
    ]
    ci = pd.read_csv(out / "paired_ci.csv")
    lines.extend(
        [
            "## Paired contrasts",
            "",
            "The forgetting contrast is ΔZS Rare AP minus ΔZS Common AP. A negative value means a less favorable change on rare labels. Check absolute changes for actual loss of alignment. The preservation contrast compares source-selected gated fusion to the original head.",
            "",
            "|Model|Domain|ΔZS rare − common [95% CI]|Gated ΔRare AP [95% CI]|Gated ΔmAP [95% CI]|",
            "|---|---|---|---|---|",
        ]
    )
    for (tag, f), part in ci.groupby(["model", "domain"], sort=False):
        gate = "Gated-" + (tag if coco else "C7")

        def cell(method, metric):
            row = part[(part.method == method) & (part.metric == metric)].iloc[0]
            return f"{row.delta:+.2f} [{row.low:+.2f}, {row.high:+.2f}]"

        lines.append(
            f"|{tag}|{f}|{cell('ZS-FT','RareMinusCommon')}|{cell(gate,'RareAP')}|{cell(gate,'mAP')}|"
        )
    lines += ["", "## Prevalence and alignment", ""]
    fig, axes = plt.subplots(
        len(tags), 1, figsize=(7, len(tags) * 3), squeeze=False, layout="constrained"
    )
    for ax, tag in zip(axes[:, 0], tags):
        sub = audit[audit.model == tag].dropna()
        for f, g in sub.groupby("domain"):
            rho = spearmanr(np.log(g.pi), g.delta).statistic
            share = spearmanr(g.pi, g.pt_share).statistic
            lines.append(
                f"* {tag} {f} · Spearman log prevalence vs ΔZS AP {rho:+.3f}, prevalence vs PT share {share:+.3f}"
            )
            ax.scatter(g.pi * 100, g.delta, label=f, alpha=0.7)
        ax.set(
            xscale="log",
            xlabel="Source prevalence (%)",
            ylabel="FT − pretrained AP (pp)",
            title=tag,
        )
        ax.axhline(0, color="grey", lw=0.8)
        ax.legend(frameon=False)
    fig.savefig(out / "fig1_forgetting_vs_prevalence.pdf")
    selected = df[~df.method.str.contains(r"-\d+$")]
    lines += [
        "",
        "## Source-selected scores",
        "",
        "|Model|Domain|Method|mAP|Common|Rare|Early|Middle|Late|mA|F1|H|mA tuned|F1 tuned|H tuned|",
        "|---|" + "---|" * 14,
    ]
    for t in selected.itertuples():
        lines.append(
            f"|{t.model}|{t.domain}|{t.method}|"
            + "".join(
                f"{v:.2f}|"
                for v in [
                    t.mAP,
                    t.CommonAP,
                    t.RareAP,
                    t.Early,
                    t.Middle,
                    t.Late,
                    t.mA,
                    t.F1,
                    t.H,
                    t.mA_tuned,
                    t.F1_tuned,
                    t.H_tuned,
                ]
            )
        )
    fig, axes = plt.subplots(
        1, len(tags), figsize=(5 * len(tags), 4), squeeze=False, layout="constrained"
    )
    for tag, ax in zip(tags, axes[0]):
        s = df[(df.domain == domain) & (df.model == tag)].set_index("method")
        for key in ["WiseRaw", "WiseRefit", "Uniform-" + (tag if coco else "C7")]:
            grid = s.loc[s.index.str.startswith(key + "-")]
            axis = (
                [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1]
                if key.startswith("Uniform")
                else ([0, 0.1, 0.2, 0.3, 0.5] if coco else np.arange(6) / 10)
            )
            ax.plot(axis, grid.RareAP, "o-", label=key)
        ax.axhline(s.loc["Source", "RareAP"], color="gray", ls="--")
        ax.set(
            title=tag + " · diagnostic grids",
            xlabel="Pretrained fraction",
            ylabel="Rare AP (%)",
        )
        ax.legend(frameon=False)
        lines += [
            "",
            f"{tag} · gated fusion ΔRare AP {s.loc['Gated-'+(tag if coco else 'C7'),'RareAP']-s.loc['Source','RareAP']:+.2f} pp. Zero-shot ΔRare AP {s.loc['ZS-FT','RareAP']-s.loc['ZS-Pretrained','RareAP']:+.2f}, ΔCommon AP {s.loc['ZS-FT','CommonAP']-s.loc['ZS-Pretrained','CommonAP']:+.2f}.",
        ]
    fig.savefig(out / "fig2_wise_and_fusion.pdf")
    (out / (label + "_REPORT.md")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ["sanity", "upar", "coco"]
    if task == "sanity":
        sanity()
    else:
        score(task == "coco")
