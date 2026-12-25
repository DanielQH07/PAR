"""No target annotations. Atomic feature caches and source-only model selection."""

import time, argparse
from data import *
from clip_vit import CLIPVision, PARModel
from heads import gate, refit
from metrics import ap, tune


def get_models(d, tag):
    pt = CLIPVision((224, 224) if d.coco else (256, 128))
    weights = torch.load(
        PT / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert weights["visual_projection.weight"].shape == (512, 768)
    pt.load_hf_state(weights)
    if d.coco:
        ft, head = CLIPVision(), torch.nn.Linear(768, 80)
        state = torch.load(d.checkpoint(tag), map_location="cpu", weights_only=True)
        ft.load_state_dict(state["vision"])
        head.load_state_dict(state["head"])
    else:
        model = PARModel()
        model.load_state_dict(
            torch.load(d.checkpoint(tag), map_location="cpu", weights_only=True)
        )
        ft, head = model.vision, model.head.net
    return pt.eval(), ft.eval(), head.cuda().eval()


@torch.no_grad()
def extract(d, name, model, head, contrast):
    path = d.cache / (name + ".npz")
    if not path.exists():
        start = time.monotonic()
        model.cuda().eval()
        pack = {}
        for k, paths in enumerate(d.paths):
            xs, zs, vs = [], [], []
            loader = torch.utils.data.DataLoader(
                d.dataset(paths),
                batch_size=128 if d.coco or k != 2 else 64,
                num_workers=2,
                pin_memory=True,
            )
            for i, batch in enumerate(loader):
                pixels = batch if d.coco else batch[0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x, v = model(pixels.cuda(non_blocking=True))
                    if k and head is not None:
                        zs.append(head(x).float().cpu())
                xs.append(x.float().cpu())
                if k and contrast is not None:
                    vs.append(v.float().cpu())
                if i % 200 == 0:
                    print(
                        d.fold,
                        name,
                        k,
                        i,
                        len(loader),
                        round(time.monotonic() - start, 1),
                    )
            pack[f"x{k}"] = torch.cat(xs).numpy()
            if zs:
                pack[f"z{k}"] = torch.cat(zs).numpy()
            if vs:
                pack[f"v{k}"] = (
                    torch.nn.functional.normalize(torch.cat(vs)).numpy() @ contrast.T
                )
        model.cpu()
        assert all(np.isfinite(v).all() for v in pack.values())
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **pack)
        path.with_suffix(".tmp").replace(path)
    with np.load(path) as a:
        return [a[f"x{k}"] for k in range(3)], {
            k: a[k] for k in a.files if not k.startswith("x")
        }


def run(d, tag, contrast):
    pt, ft, head = get_models(d, tag)
    xpt, vpt = extract(d, "pretrained", pt, None, contrast)
    path = d.cache / tag
    path.mkdir(exist_ok=True)
    (path / "sealed").unlink(missing_ok=True)
    records = []

    def save(name, v, z, **meta):
        assert np.isfinite(z).all() and z.shape == (len(d.paths[2]), len(d.pi))
        np.save(path / (name + ".npy"), z)
        records.append(
            dict(
                method=name,
                valAP=np.nanmean(ap(d.val, v)),
                threshold=tune(d.val, v),
                **meta,
            )
        )

    def grid(name, candidates):
        scores = [np.nanmean(ap(d.val, r[0])) for r in candidates]
        win = np.argmax(scores)
        for i, (v, z, meta) in enumerate(candidates):
            save(f"{name}-{i}", v, z, **meta)
        v, z, meta = candidates[win]
        save(name, v, z, **meta)
        print(d.fold, tag, name, meta, scores[win])

    save("ZS-Pretrained", vpt["v1"], vpt["v2"])
    raw, ref = [], []
    for alpha in ([0, 0.1, 0.2, 0.3, 0.5] if d.coco else [0, 0.1, 0.2, 0.3, 0.4, 0.5]):
        mix = CLIPVision((224, 224) if d.coco else (256, 128))
        origin = pt.state_dict()
        mix.load_state_dict(
            {k: torch.lerp(v, origin[k], alpha) for k, v in ft.state_dict().items()}
        )
        x, r = extract(d, f"{tag}_{alpha}", mix, head, contrast if alpha == 0 else None)
        if alpha == 0:
            xft = x
            if not d.coco:
                base = OLD / d.fold / "stream" / ("BB_C7" if tag == "C7" else tag)
                np.testing.assert_array_equal(r["z2"], np.load(base / "native64.npy"))
            save("Source", r["z1"], r["z2"])
            save("ZS-FT", r["v1"], r["v2"])
        raw.append((r["z1"], r["z2"], dict(alpha=alpha)))
        v, z, ep, _ = refit(d, x, tag)
        ref.append((v, z, dict(alpha=alpha, epoch=ep)))
    grid("WiseRaw", raw)
    grid("WiseRefit", ref)
    v0, z0, _ = raw[0]
    for kind in ([tag] if d.coco else ["C7", "Smooth"]):
        v, z, epoch, _ = refit(d, xpt, kind)
        save("PT-" + kind, v, z, epoch=epoch)
        for family, betas in [("Uniform", [0]), ("Gated", [0.5, 1, 2])]:
            candidates = []
            for gamma in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1]:
                for beta in betas:
                    g = gamma * gate(d.pi, beta)
                    candidates.append(
                        (
                            (1 - g) * v0 + g * v,
                            (1 - g) * z0 + g * z,
                            dict(gamma=gamma, beta=beta, epoch=epoch),
                        )
                    )
            grid(family + "-" + kind, candidates)
    v, z, ep, w = refit(d, [np.hstack(pair) for pair in zip(xft, xpt)], tag)
    save("Dual", v, z, epoch=ep)
    a, b = [np.linalg.norm(t, axis=1) for t in np.hsplit(w, 2)]
    np.save(path / "share.npy", b / (a + b))
    pd.DataFrame(records).to_csv(path / "manifest.csv", index=False)
    (path / "sealed").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["upar", "coco"])
    parser.add_argument("--rebuild-bce", action="store_true")
    parser.add_argument("--gpu-memory-gib", type=float, help="CUDA allocator budget in GiB")
    args = parser.parse_args()
    if args.gpu_memory_gib is not None and args.gpu_memory_gib <= 0:
        parser.error("--gpu-memory-gib must be positive")
    coco = args.task == "coco"
    torch.backends.cuda.matmul.allow_tf32 = True
    fraction = 0.85 if coco else 0.29
    if args.gpu_memory_gib is not None:
        total_memory = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.gpu_memory_gib * 2**30 / total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction)
    if coco:
        from coco import train_bce, text

        d = Data("COCO")
        contrast = text(d)
        if not d.checkpoint("BCE").exists():
            if not args.rebuild_bce or "COCO_BCE" in os.environ:
                raise FileNotFoundError(d.checkpoint("BCE"))
            train_bce(d)
        for tag in ["BCE", "C7"]:
            if d.checkpoint(tag).exists():
                run(d, tag, contrast)
            elif "COCO_" + tag in os.environ:
                raise FileNotFoundError(d.checkpoint(tag))
    else:
        contrast = np.load(OLD / "phase3/contrast.npy")
        assert json.loads(
            (ROOT / "configs/upar_prompts.json").read_text()
        ) == json.loads((OLD / "phase3/prompts.json").read_text())
        for tag in ["C7", "C0"]:
            for f in FOLDS:
                d = Data(f)
                assert list(d.names) == list(
                    json.loads((ROOT / "configs/upar_prompts.json").read_text())
                )
                if not (d.cache / tag / "sealed").exists():
                    run(d, tag, contrast)
