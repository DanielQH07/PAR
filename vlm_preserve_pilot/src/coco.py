"""Optional source-only E8 reconstruction for servers with logits but no weights."""

import functools
import time
from data import *
from clip_vit import CLIPVision
from heads import loss_fn


def worker(base, i):
    np.random.seed(base + i)


def train_bce(d):
    torch.manual_seed(605)
    np.random.seed(605)
    encoder = CLIPVision()
    encoder.load_hf_state(
        torch.load(PT / "pytorch_model.bin", map_location="cpu", weights_only=True)
    )
    head = torch.nn.Linear(768, 80)
    pi = d.y.mean(0).clip(0.0001, 0.9999)
    with torch.no_grad():
        head.weight.normal_(0, 0.01)
        head.bias.copy_(torch.from_numpy(np.log(pi / (1 - pi))))
    encoder.cuda().train()
    head.cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=encoder.parameters(), lr=1e-5),
            dict(params=head.parameters(), lr=0.001),
        ],
        weight_decay=0.05,
    )
    steps = len(d.y) // 64
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, [1e-5, 0.001], total_steps=2 * steps, pct_start=0.05
    )
    loss = loss_fn(d, "BCE")
    started = time.monotonic()
    for epoch in range(2):
        idx = np.random.permutation(len(d.y))[: steps * 64]
        loader = torch.utils.data.DataLoader(
            CocoImages(d.paths[0][idx], True),
            batch_size=64,
            num_workers=2,
            worker_init_fn=functools.partial(worker, 60500 + epoch * 10),
        )
        for k, x in enumerate(loader):
            y = torch.from_numpy(d.y[idx[k * 64 : k * 64 + 64]]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = head(encoder(x.cuda())[0]).float()
            l = loss(z, y, torch.ones_like(y))
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sch.step()
            if k % 100 == 0:
                print(
                    f"BCE epoch {epoch+1}/2 step {k+1}/{steps} loss {l.item():.4f} "
                    f"elapsed {time.monotonic()-started:.1f}s "
                    f"peak reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB"
                )
    path = d.cache / "BCE_s605.pt"
    torch.save(
        dict(vision=encoder.cpu().state_dict(), head=head.cpu().state_dict()),
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)


@torch.no_grad()
def text(d):
    from transformers import CLIPModel, CLIPTokenizer

    tokenizer_path = os.getenv("CLIP_TOKENIZER", "openai/clip-vit-base-patch16")
    local = Path(tokenizer_path)
    if (local / "vocab.json").is_file() and (local / "merges.txt").is_file():
        tokenizer = CLIPTokenizer(
            vocab=str(local / "vocab.json"), merges=str(local / "merges.txt")
        )
    else:
        tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path)
    model = CLIPModel.from_pretrained(PT, local_files_only=True).eval()
    prompts = [
        t.format(n)
        for n in d.names
        for t in [
            "a photo of a {}.",
            "a photo containing a {}.",
            "a close-up photo of a {}.",
        ]
    ]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    vec = model.text_projection(model.text_model(**tokens).pooler_output)
    norm = torch.nn.functional.normalize
    return (norm(norm(vec).view(80, 3, -1).mean(1)) * model.logit_scale.exp()).numpy()
