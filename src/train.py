"""PAR training: one leave-one-domain-out fold of CLIP ViT-B/16 fine-tuning,
scored at the end by prepare.evaluate_heldout (fixed). Seeded from src/train_dg_2027.py
(recipe of submission v6: 4 unfrozen blocks, linear head).

Each switch targets one weakness of the partial fine-tune baseline:
  --size H W            pedestrian-shaped input instead of padding to a square (W5)
  --aug strong          geometry / resolution / blur / erasing, no hue jitter (W6)
  --domain-balance a    sampler weight n_domain^-a                               (W7)
  --mask-missing        drop loss on (domain, attribute) pairs never annotated   (W7)
  --pos-power p         pos_weight = (neg/pos)^p, p=1 is the old loss            (W2)
  --label-smoothing e                                                            (W2)
  --head text           cosine head initialised from CLIP text prompts           (W8)
  --lp-epochs n         head-only epochs before unfreezing (LP-FT)               (W3)
  --ema d, cosine lr, weight decay; WiSE-FT alphas evaluated at the end          (W3)
  --domain-tags p       NMT-style domain tags: per-domain logit bias, replaced by a
                        'generic' tag with prob p; test uses the generic tag only
  --anchor b            reference anchoring (like the KL-to-reference term in RLHF):
                        b * (1 - cos) between fine-tuned and frozen pre-trained CLIP embeddings
  --crowd-colors r      crowd layer (Rodrigues & Pereira, AAAI 2018) for colour groups: per-source
                        12x12 transforms of the upper/lower colour logits, identity-initialised,
                        L2 weight r towards identity, dropped at test time
Checkpoints are selected with the Codabench metric on source-domain validation (W1).
"""

import argparse
import copy
import csv
import io
import json
import sys
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from clip_vit import CLIP_MEAN, CLIP_STD, PARModel
from evaluate_cached_head import challenge_score
from class_accounting import annotated_counts, annotated_pos_weight
import prepare
import tct

PROMPTS = {  # attribute -> phrase completing "a photo of a person ..."
    'Age-Young': 'who is a child or teenager', 'Age-Adult': 'who is an adult',
    'Age-Old': 'who is elderly', 'Gender-Female': 'who is a woman',
    'Hair-Length-Short': 'with short hair', 'Hair-Length-Long': 'with long hair',
    'Hair-Length-Bald': 'who is bald', 'UpperBody-Length-Short': 'wearing a short-sleeved top',
    'LowerBody-Length-Short': 'wearing shorts or a short skirt',
    'LowerBody-Type-Trousers&Shorts': 'wearing trousers or shorts',
    'LowerBody-Type-Skirt&Dress': 'wearing a skirt or a dress',
    'Accessory-Backpack': 'carrying a backpack', 'Accessory-Bag': 'carrying a bag',
    'Accessory-Glasses-Normal': 'wearing glasses', 'Accessory-Glasses-Sun': 'wearing sunglasses',
    'Accessory-Hat': 'wearing a hat',
}


def prompt(name):
    if name in PROMPTS:
        return f'a photo of a person {PROMPTS[name]}.'
    part, _, color = name.split('-')  # UpperBody-Color-Red
    color = 'unusually colored' if color == 'Other' else color.lower()
    garment = 'top' if part == 'UpperBody' else 'trousers or skirt'
    return f'a photo of a person wearing a {color} {garment}.'


def read_rows(path):
    with open(path, newline='') as stream:
        rows = list(csv.reader(stream))
    return rows[0][1:], rows[1:]



def motion_blur(image, length, angle):
    """Linear motion blur (walking person in video): mean of `length` copies shifted along `angle`."""
    a = np.asarray(image, dtype=np.float32)
    dx, dy = math.cos(angle), math.sin(angle)
    out = np.zeros_like(a)
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, length):
        out += np.roll(a, (round(t * dy), round(t * dx)), axis=(0, 1))
    return Image.fromarray((out / length).clip(0, 255).astype(np.uint8))

class Images(Dataset):
    def __init__(self, rows, root, size, train=False, aug='flip'):
        self.paths = np.array([r[0] for r in rows])  # compact: avoids per-worker list copies
        self.labels = np.asarray([r[1:] for r in rows], dtype=np.float32)
        self.root, self.size, self.train, self.aug = Path(root), size, train, aug
        self.mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
        self.std = torch.tensor(CLIP_STD).view(3, 1, 1)
        self.pad = tuple(round(c * 255) for c in CLIP_MEAN)
        self.groups = None
        self.wb, self.gamma, self.jpeg_prob, self.lowres_prob = 0.0, 0.0, 0.0, 0.3
        self.mevid_prob, self.synth_prob, self.crop_min, self.erase_prob = 0.0, 0.0, 0.85, 0.3

    def set_identity_pairs(self):
        """P1-id: Market file names carry the person id; each item also returns another image of the same person."""
        ids = {}
        for i, p in enumerate(self.paths):
            if p.startswith('Market1501/'):
                ids.setdefault(p.rsplit('/', 1)[-1].split('_')[0], []).append(i)
        self.groups = {i: g for g in ids.values() if len(g) > 1 for i in g}
        return len(self.groups)

    def set_identity_index(self):
        """P3: per-image Market person index (-1 elsewhere); items return it as a 4th field."""
        ids, self.person = {}, np.full(len(self.paths), -1, dtype=np.int64)
        for i, p in enumerate(self.paths):
            if p.startswith('Market1501/'):
                self.person[i] = ids.setdefault(p.rsplit('/', 1)[-1].split('_')[0], len(ids))
        return len(ids)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        x, y, d = self.load(index), self.labels[index], domain_of(str(self.paths[index]))
        if getattr(self, 'with_index', False):  # L2: ELR keeps a per-image target
            return x, y, d, index
        if getattr(self, 'person', None) is not None:
            return x, y, d, self.person[index]
        if self.groups is None:
            return x, y, d
        g = self.groups.get(index)
        if g is None:
            return x, y, d, x, y, False
        j = random.choice([k for k in g if k != index])
        return x, y, d, self.load(j), self.labels[j], True

    def load(self, index):
        path = str(self.paths[index])
        h, w = self.size
        with Image.open(self.root / path) as image:
            image = image.convert('RGB')
            strong = self.train and self.aug == 'strong'
            if strong and random.random() < 0.5:  # crop crop_min-100% of each side (default 85%)
                sw, sh = (random.uniform(self.crop_min, 1.0) for _ in range(2))
                cw, ch = max(1, round(image.width * sw)), max(1, round(image.height * sh))
                x0, y0 = random.randint(0, image.width - cw), random.randint(0, image.height - ch)
                image = image.crop((x0, y0, x0 + cw, y0 + ch))
            if strong and random.random() < self.lowres_prob:  # simulate low-resolution cameras
                f = random.uniform(0.25, 0.6)
                small = (max(8, round(image.width * f)), max(8, round(image.height * f)))
                image = image.resize(small, Image.Resampling.BILINEAR)
            if strong and random.random() < 0.2:
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
            if strong and random.random() < self.mevid_prob:  # MEVID-like video crop: motion blur -> 64-128 px tall -> JPEG q30-50
                image = motion_blur(image, random.randint(3, 9), random.uniform(0, math.pi))
                th = random.randint(64, 128)
                if image.height > th:
                    image = image.resize((max(8, round(image.width * th / image.height)), th), Image.Resampling.BILINEAR)
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=random.randint(30, 50))
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    image = compressed.convert('RGB')
            if strong and random.random() < self.synth_prob:  # rendered look: flattened texture (median filter)
                image = image.filter(ImageFilter.MedianFilter(random.choice((3, 5))))
            if strong and random.random() < self.jpeg_prob:
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=random.randint(35, 75), subsampling=0)
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    image = compressed.convert('RGB')
            scale = min(w / image.width, h / image.height)
            new = (min(w, max(1, round(image.width * scale))), min(h, max(1, round(image.height * scale))))
            image = image.resize(new, Image.Resampling.BICUBIC)
            if self.train and random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            canvas = Image.new('RGB', (w, h), self.pad)
            canvas.paste(image, ((w - image.width) // 2, (h - image.height) // 2))
            x = torch.from_numpy(np.asarray(canvas, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255
        if strong:  # brightness/contrast only: colours are labels
            x = ((x - 0.5) * random.uniform(0.8, 1.2) + 0.5) * random.uniform(0.8, 1.2)
            x = x.clamp(0, 1)
        if self.train and self.wb:  # per-channel gains: white balance of another camera (hue order kept)
            x = (x * (1 + self.wb * (2 * torch.rand(3, 1, 1) - 1))).clamp(0, 1)
        if self.train and self.gamma:  # exposure / tone curve
            x = x ** math.exp(self.gamma * (2 * random.random() - 1))
        if strong and self.synth_prob and random.random() < self.synth_prob:  # lighting ramp + mild colour cast
            ramp = torch.linspace(random.uniform(0.7, 1.0), random.uniform(1.0, 1.3), x.shape[1]).view(1, -1, 1)
            if random.random() < 0.5:
                ramp = ramp.flip(1)
            x = (x * ramp * (1 + 0.08 * (2 * torch.rand(3, 1, 1) - 1))).clamp(0, 1)
        x = (x - self.mean) / self.std
        if strong and random.random() < self.erase_prob:  # random erasing
            eh, ew = random.randint(h // 8, h // 3), random.randint(w // 8, w // 3)
            y0, x0 = random.randint(0, h - eh), random.randint(0, w - ew)
            x[:, y0:y0 + eh, x0:x0 + ew] = torch.randn(3, eh, ew)
        return x


class PKBatches:
    """Q1 stage 2: each batch = P Market people x K images each + P*K images drawn with the domain-balanced weights.
    One epoch = one pass over the people (len = people // P)."""

    def __init__(self, person, weight, p, k):
        groups = {}
        for i, q in enumerate(person):
            if q >= 0:
                groups.setdefault(int(q), []).append(i)
        self.groups = [g for g in groups.values() if len(g) >= 2]
        self.weight, self.p, self.k = weight / weight.sum(), p, k

    def __len__(self):
        return len(self.groups) // self.p

    def __iter__(self):
        for _ in range(len(self)):
            batch = []
            for gi in np.random.choice(len(self.groups), self.p, replace=False):
                g = self.groups[gi]
                batch += np.random.choice(g, self.k, replace=len(g) < self.k).tolist()
            batch += np.random.choice(len(self.weight), self.p * self.k, p=self.weight).tolist()
            yield batch


DOMAINS = ('Market1501', 'PA100k', 'PETA')
GENERIC = len(DOMAINS)  # index of the domain-agnostic tag


class QueryHead(torch.nn.Module):
    """H1: attribute queries cross-attend to the patch tokens (ML-Decoder style: no self-attention,
    one query per attribute, group FC), with a query-conditioned sigmoid gate on the attention output
    (gated attention from LLMs). Output weights start at zero, so the model starts as the CLS head."""

    def __init__(self, classes=40, width=768, heads=8, gate=True, queries=None):
        super().__init__()
        self.queries = torch.nn.Parameter(torch.randn(queries or classes, width) * 0.02)
        self.attn = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.gate = torch.nn.Linear(width, width) if gate else None
        self.norm = torch.nn.LayerNorm(width)
        self.out_w = torch.nn.Parameter(torch.zeros(classes, width))
        self.out_b = torch.nn.Parameter(torch.zeros(classes))

    def forward(self, patches):
        q = self.queries.to(patches.dtype).expand(len(patches), -1, -1)
        o, _ = self.attn(q, patches, patches, need_weights=False)
        if self.gate is not None:
            o = o * torch.sigmoid(self.gate(q))
        return (self.norm(o) * self.out_w).sum(-1) + self.out_b  # 1 query broadcasts to all attributes


BANDS = {'head': (0, 4), 'upper': (3, 10), 'lower': (8, 16)}  # rows of the 16x8 patch grid at 256x128


def band_of(name):
    if name.startswith(('Hair', 'Accessory-Hat', 'Accessory-Glasses')):
        return 'head'
    if name.startswith(('UpperBody', 'Accessory-Backpack', 'Accessory-Bag')):
        return 'upper'
    if name.startswith('LowerBody'):
        return 'lower'
    return None  # age, gender: whole body


class RegionHead(torch.nn.Module):
    """H2: learnable per-attribute spatial prior over patch positions (softmax pooling), initialised to
    body bands (SSPNet-like spatial prior, content-independent, ~0 cost). Zero-init output."""

    def __init__(self, names, grid, width=768):
        super().__init__()
        rows, cols = grid
        prior = torch.zeros(len(names), rows, cols)
        for i, n in enumerate(names):
            band = band_of(n)
            if band:
                lo, hi = BANDS[band]
                prior[i] = -4.0
                prior[i, lo:min(hi, rows)] = 0.0
        self.prior = torch.nn.Parameter(prior.flatten(1))
        self.norm = torch.nn.LayerNorm(width)
        self.out_w = torch.nn.Parameter(torch.zeros(len(names), width))
        self.out_b = torch.nn.Parameter(torch.zeros(len(names)))

    def forward(self, patches):
        w = torch.softmax(self.prior, -1).to(patches.dtype)
        feats = torch.einsum('an,bnd->bad', w, patches)
        return (self.norm(feats) * self.out_w).sum(-1) + self.out_b


class LoRALinear(torch.nn.Module):
    """Q2: frozen Linear + trainable low-rank update (W + scale * B A); merge() folds it back for export/inference."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base.requires_grad_(False), alpha / rank
        self.lora_a = torch.nn.Parameter(torch.randn(rank, base.in_features) / base.in_features ** 0.5)
        self.lora_b = torch.nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.t().to(x.dtype)) @ self.lora_b.t().to(x.dtype) * self.scale

    def merged(self):
        lin = torch.nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.data = self.base.weight.data + self.scale * self.lora_b.data @ self.lora_a.data
        if self.base.bias is not None:
            lin.bias.data = self.base.bias.data.clone()
        return lin


def add_lora(layers, rank, alpha):
    for layer in layers:
        for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2'):
            setattr(layer, name, LoRALinear(getattr(layer, name), rank, alpha))


def merge_lora(module):
    for name, child in module.named_children():
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged())
        else:
            merge_lora(child)


class TimmPEVision(torch.nn.Module):
    """P1-pe: Perception Encoder PE-Core B/16 (timm EVA with 2D RoPE, MAP pooling) with the CLIPVision interface;
    training only (a submission would ship it as TorchScript). Inputs stay CLIP-normalised, re-normalised to 0.5/0.5."""

    def __init__(self, size, name='vit_pe_core_base_patch16_224', norm=((0.5,) * 3, (0.5,) * 3), **kw):
        super().__init__()
        import timm
        kw = kw or {'num_classes': 1024}
        self.m = timm.create_model(name, pretrained=False, img_size=tuple(size), **kw)
        self.layers, self.post_layernorm = self.m.blocks, self.m.norm
        self.visual_projection = torch.nn.Identity()
        self.head = torch.nn.ModuleList([h for h in (self.m.attn_pool, self.m.fc_norm) if h is not None])
        # CLIP-normalised input -> the model's own normalisation (PE: 0.5/0.5; DINOv3: ImageNet)
        clip_std, clip_mean = torch.tensor(CLIP_STD).view(1, 3, 1, 1), torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in norm)
        self.register_buffer('in_scale', clip_std / std, persistent=False)
        self.register_buffer('in_shift', (clip_mean - mean) / std, persistent=False)
        self._rope = None

    def load_hf_state(self, state):
        from timm.models.eva import checkpoint_filter_fn
        missing = self.m.load_state_dict(checkpoint_filter_fn(state, self.m), strict=False).missing_keys
        assert not missing, missing

    grad_ckpt = False  # --grad-ckpt: recompute block activations in backward (same maths, less memory)

    def tokens(self, pixels, stop=None):
        x = self.m.patch_embed(pixels * self.in_scale.to(pixels.dtype) + self.in_shift.to(pixels.dtype))
        x, self._rope = self.m._pos_embed(x)
        x = self.m.norm_pre(x)
        for blk in self.layers[:stop]:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, rope=self._rope, use_reentrant=False)
            else:
                x = blk(x, rope=self._rope)
        return x

    def pool(self, x):
        pooled = self.m.forward_head(self.post_layernorm(x), pre_logits=True)
        return pooled, pooled

    def tail(self, x, start):
        for blk in self.layers[start:]:
            x = blk(x, rope=self._rope)
        return self.pool(x)


class TimmViTVision(torch.nn.Module):
    """Any timm VisionTransformer (TIPSv2, MobileCLIP2-B MCi, TULIP/SigLIP, AIMv2, ...) with the CLIPVision interface:
    tokens = forward_features (final norm included), pooled = forward_head(pre_logits) (token / avg / MAP as the model
    defines). Weights go through the model module's checkpoint_filter_fn (pos-embed resampling to --size).
    Inputs stay CLIP-normalised, re-normalised to the model's own mean/std inside."""

    def __init__(self, size, name, norm, **kw):
        super().__init__()
        import timm
        self.m = timm.create_model(name, pretrained=False, img_size=tuple(size), num_classes=0, **kw)
        self.layers = self.m.blocks
        self.post_layernorm = torch.nn.Identity()
        self.visual_projection = torch.nn.Identity()
        self.head = torch.nn.ModuleList([getattr(self.m, k) for k in ('norm', 'fc_norm', 'attn_pool')
                                         if getattr(self.m, k, None) is not None])
        self.width = self.m.num_features
        clip_std, clip_mean = torch.tensor(CLIP_STD).view(1, 3, 1, 1), torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in norm)
        self.register_buffer('in_scale', clip_std / std, persistent=False)
        self.register_buffer('in_shift', (clip_mean - mean) / std, persistent=False)

    @property
    def grad_ckpt(self):
        return self.m.grad_checkpointing

    @grad_ckpt.setter
    def grad_ckpt(self, on):
        self.m.set_grad_checkpointing(on)

    def load_hf_state(self, state):
        import importlib
        own = set(self.m.state_dict())
        if not any(k.startswith('m.') for k in state):  # pretrained timm checkpoint (not our own run)
            filt = getattr(importlib.import_module(type(self.m).__module__), 'checkpoint_filter_fn', None)
            state = filt(state, self.m) if filt else state
        state = {k.removeprefix('m.'): v for k, v in state.items()}
        missing = sorted(k for k in own - set(state) if not k.startswith('head.'))
        assert not missing, missing
        self.m.load_state_dict({k: v for k, v in state.items() if k in own}, strict=False)

    def tokens(self, pixels, stop=None):
        return self.m.forward_features(pixels * self.in_scale.to(pixels.dtype) + self.in_shift.to(pixels.dtype))

    def pool(self, x):
        pooled = self.m.forward_head(x, pre_logits=True)
        return pooled, pooled

    def tail(self, x, start):
        return self.pool(x)


class ConvNeXtVision(torch.nn.Module):
    """DINOv3 ConvNeXt (timm convnext_*.dinov3_lvd1689m). 'layers' = stem + every block (a stage's downsample rides with
    its first block), so --unfreeze / --llrd work per block. Pooled = timm head (avg pool + LayerNorm).
    Inputs stay CLIP-normalised, re-normalised to ImageNet."""
    grad_ckpt = False

    def __init__(self, name='convnext_large'):
        super().__init__()
        import timm
        self.m = m = timm.create_model(name, pretrained=False, num_classes=0)
        groups = [torch.nn.ModuleList([m.stem])]
        for stage in m.stages:
            for i, blk in enumerate(stage.blocks):
                groups.append(torch.nn.ModuleList([stage.downsample, blk]) if i == 0 else torch.nn.ModuleList([blk]))
        self.layers = torch.nn.ModuleList(groups)
        self.post_layernorm = torch.nn.Identity()
        self.visual_projection = torch.nn.Identity()
        self.width = m.num_features
        clip_std, clip_mean = torch.tensor(CLIP_STD).view(1, 3, 1, 1), torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        mean, std = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        self.register_buffer('in_scale', clip_std / std, persistent=False)
        self.register_buffer('in_shift', (clip_mean - mean) / std, persistent=False)

    def load_hf_state(self, state):
        state = {k.removeprefix('m.'): v for k, v in state.items()}
        own = {k for k in self.m.state_dict() if not k.startswith('head.fc')}
        missing = sorted(own - set(state))
        assert not missing, missing
        self.m.load_state_dict({k: state[k] for k in own}, strict=False)

    def tokens(self, pixels, stop=None):
        x = pixels * self.in_scale.to(pixels.dtype) + self.in_shift.to(pixels.dtype)
        for group in self.layers:
            for mod in group:
                if self.grad_ckpt and self.training and torch.is_grad_enabled() and not isinstance(mod, torch.nn.Identity):
                    x = torch.utils.checkpoint.checkpoint(mod, x, use_reentrant=False)
                else:
                    x = mod(x)
        return x

    def pool(self, x):
        pooled = self.m.forward_head(x, pre_logits=True)
        return pooled, pooled

    def tail(self, x, start):
        return self.pool(x)

TIMM_ARCHS = {  # arch: (timm name, input mean/std)
    'tipsv2': ('vit_base_patch14_reg1_tipsv2', ((0.0,) * 3, (1.0,) * 3)),
    'mobileclip2': ('vit_base_mci_224', ((0.0,) * 3, (1.0,) * 3)),
    'tulip': ('vit_base_patch16_siglip_224', ((0.5,) * 3, (0.5,) * 3)),
    'aimv2l': ('aimv2_large_patch14_224', ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))),
    'eva02l': ('eva02_large_patch14_224', ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))),
    'siglip2l': ('vit_large_patch16_siglip_256', ((0.5,) * 3, (0.5,) * 3)),
}


class HRNetVision(torch.nn.Module):
    """BPBReID backbone: timm HRNet-W32 stem + 4 stages + incre modules; the 4 branches are upsampled to the
    1/4-resolution grid and concatenated (128+256+512+1024 = 1920 channels, as in BPBReID), then average-pooled.
    'layers' are the 5 stage groups (for --unfreeze / --llrd). Inputs stay CLIP-normalised, re-normalised to ImageNet."""
    width = 1920

    def __init__(self):
        super().__init__()
        import timm
        m = timm.create_model('hrnet_w32', pretrained=False, num_classes=0)
        self.m = m
        self.layers = torch.nn.ModuleList([
            torch.nn.ModuleList([m.conv1, m.bn1, m.conv2, m.bn2]), m.layer1,
            torch.nn.ModuleList([m.transition1, m.stage2]), torch.nn.ModuleList([m.transition2, m.stage3]),
            torch.nn.ModuleList([m.transition3, m.stage4, m.incre_modules])])
        self.post_layernorm = torch.nn.Identity()
        self.visual_projection = torch.nn.Identity()
        clip_std, clip_mean = torch.tensor(CLIP_STD).view(1, 3, 1, 1), torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        mean, std = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        self.register_buffer('in_scale', clip_std / std, persistent=False)
        self.register_buffer('in_shift', (clip_mean - mean) / std, persistent=False)

    def load_hf_state(self, state):
        """BPBReID checkpoint (module.backbone_appearance_feature_extractor.*) or our own (m.*)."""
        pre = 'module.backbone_appearance_feature_extractor.'
        state = {k[len(pre):] if k.startswith(pre) else k.removeprefix('m.'): v for k, v in state.items()}
        own = {k for k in self.m.state_dict() if not k.startswith(('downsamp_modules.', 'final_layer.', 'classifier.'))}
        missing = sorted(own - set(state))
        assert not missing, missing
        self.m.load_state_dict({k: state[k] for k in own}, strict=False)

    def tokens(self, pixels, stop=None):
        m = self.m
        x = pixels * self.in_scale.to(pixels.dtype) + self.in_shift.to(pixels.dtype)
        x = m.act2(m.bn2(m.conv2(m.act1(m.bn1(m.conv1(x))))))
        y = m.stages(x)
        y = [inc(t) for inc, t in zip(m.incre_modules, y)]
        size = y[0].shape[-2:]
        return torch.cat([y[0]] + [torch.nn.functional.interpolate(t, size=size, mode='bilinear', align_corners=True)
                                   for t in y[1:]], 1)

    def pool(self, x):
        pooled = x.mean((2, 3))
        return pooled, pooled

    def tail(self, x, start):
        return self.pool(x)


class PARPlus(PARModel):
    """PARModel + optional patch-token head added to the CLS logits + optional logit soft-capping
    (c * tanh(z / c), Gemma-2 style)."""

    def __init__(self, size, head, extra=None, names=None, softcap=0.0, arch='b16'):
        super().__init__(size, head)
        if arch == 'l14':  # B1 teacher: CLIP ViT-L/14 (24 layers, width 1024, 16 heads, 768-d projection)
            from clip_vit import AttributeHead, CLIPVision
            self.vision = CLIPVision(size, width=1024, layers=24, patch=14, embed=768)
            self.head = AttributeHead(head, width=1024, embed=768)
        elif arch == 'pe':
            from clip_vit import AttributeHead
            self.vision = TimmPEVision(size)
            self.head = AttributeHead(head, embed=768)
        elif arch == 'pel':  # PE-Core L/14 (24 blocks, width 1024); use --size 252 126
            from clip_vit import AttributeHead
            self.vision = TimmPEVision(size, 'vit_pe_core_large_patch14_336')
            self.head = AttributeHead(head, width=1024, embed=1024)
        elif arch == 'h14':  # MetaCLIP H/14 (32 layers, width 1280, 16 heads, 1024-d projection); use --grad-ckpt
            from clip_vit import AttributeHead, CLIPVision
            self.vision = CLIPVision(size, width=1280, layers=32, patch=14, embed=1024, heads=16)
            self.head = AttributeHead(head, width=1280, embed=1024)
        elif arch in TIMM_ARCHS:
            from clip_vit import AttributeHead
            self.vision = TimmViTVision(size, *TIMM_ARCHS[arch])
            self.head = AttributeHead(head, width=self.vision.width, embed=self.vision.width)
        elif arch == 'dinov3':  # DINOv3 ViT-B/16 (LVD-1689M, timm; CLS token + 4 registers, RoPE)
            from clip_vit import AttributeHead
            self.vision = TimmPEVision(size, 'vit_base_patch16_dinov3', ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                                       num_classes=0, global_pool='token')
            self.head = AttributeHead(head, embed=768)
        elif arch == 'dinov3l':  # DINOv3 ViT-L/16 (LVD-1689M, timm; 24 blocks, width 1024; G3 of the TCT plan)
            from clip_vit import AttributeHead
            self.vision = TimmPEVision(size, 'vit_large_patch16_dinov3', ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                                       num_classes=0, global_pool='token')
            self.head = AttributeHead(head, width=1024, embed=1024)
        elif arch in ('mc2b', 'mc2l'):  # MetaCLIP 2 worldwide B/16 or L/14: CLIP ViT with exact GELU
            from clip_vit import AttributeHead, CLIPVision
            large = arch == 'mc2l'
            self.vision = (CLIPVision(size, width=1024, layers=24, patch=14, embed=768, act='gelu') if large
                           else CLIPVision(size, act='gelu'))
            self.head = AttributeHead(head, width=1024 if large else 768, embed=768 if large else 512)
        elif arch == 'dinocnl':  # DINOv3 ConvNeXt-L (lvd1689m)
            from clip_vit import AttributeHead
            self.vision = ConvNeXtVision('convnext_large')
            self.head = AttributeHead(head, width=self.vision.width, embed=self.vision.width)
        elif arch == 'hrnet':  # BPBReID HRNet-W32 (re-ID pretrained CNN)
            from clip_vit import AttributeHead
            self.vision = HRNetVision()
            self.head = AttributeHead(head, width=HRNetVision.width, embed=HRNetVision.width)
        elif arch == 'siglip':  # S1: SigLIP 2 ViT-B/16 (attention-pooling head, no CLS)
            from clip_vit import AttributeHead, SiglipVision
            self.vision = SiglipVision(size)
            self.head = AttributeHead(head, embed=768)
        grid = (size[0] // 16, size[1] // 16)
        self.extra = (QueryHead() if extra == 'query' else QueryHead(gate=False) if extra == 'query-nogate'
                      else QueryHead(queries=1) if extra == 'query1'
                      else RegionHead(names, grid) if extra == 'region' else None)
        self.softcap = softcap
        self.mixstyle_layers, self.mixstyle_p = (), 0.5
        self.fuse_layers, self.fuse = (), None
        self.attr_from = None
        self.pseudo_word = None

    def set_pseudo_word(self, text):
        """JGEL ablation: an image-conditioned pseudo word scores fixed attribute text embeddings."""
        width = self.head.net[0].normalized_shape[0] if self.head.kind == 'linear' else text.shape[1]
        self.pseudo_word = torch.nn.Sequential(torch.nn.LayerNorm(width),
                                               torch.nn.Linear(width, 512), torch.nn.GELU(),
                                               torch.nn.Linear(512, text.shape[1]))
        self.register_buffer('pseudo_text', torch.nn.functional.normalize(text.float(), dim=-1))
        self.pseudo_gate = torch.nn.Parameter(torch.zeros(len(text)))

    def set_attr_tokens(self, k, text=None):
        """V1 (VTB / PromptPAR-like image-text fusion): 40 attribute tokens join the last k blocks. Image tokens do not
        attend to them (the image path, hence the CLS head, is unchanged); each attribute token reads the image tokens
        and gives one logit through a zero-initialised readout. Tokens start from the attribute's CLIP text embedding
        mapped back through the visual projection (text: (40, embed)), else from the class embedding."""
        n, width = len(self.vision.layers), self.vision.class_embedding.shape[0]
        self.attr_from = n - k
        init = self.vision.class_embedding.detach().expand(40, -1).clone()
        if text is not None:
            t = torch.nn.functional.normalize(text.float(), dim=-1) @ self.vision.visual_projection.weight.detach()
            init = init + t / t.norm(dim=-1, keepdim=True) * self.vision.class_embedding.detach().norm()
        self.attr_tokens = torch.nn.Parameter(init)
        self.attr_w = torch.nn.Parameter(torch.zeros(40, width))
        self.attr_b = torch.nn.Parameter(torch.zeros(40))

    def set_fuse(self, layers, classes=40):
        """F1: add CLS tokens of intermediate blocks (1-based) through a zero-initialised linear head."""
        self.fuse_layers = tuple(layers)
        width = self.vision.class_embedding.shape[0]
        self.fuse = torch.nn.Sequential(torch.nn.LayerNorm(width * len(layers)), torch.nn.Linear(width * len(layers), classes))
        torch.nn.init.zeros_(self.fuse[1].weight); torch.nn.init.zeros_(self.fuse[1].bias)

    def mixstyle(self, x):
        """MixStyle (Zhou et al. 2021) on ViT tokens: mix per-sample token mean/std across the batch (training only)."""
        if not self.training or torch.rand(()) > self.mixstyle_p:
            return x
        mu, sig = x.mean(1, keepdim=True), (x.var(1, keepdim=True) + 1e-6).sqrt()
        mu, sig = mu.detach(), sig.detach()
        lam = torch.distributions.Beta(0.1, 0.1).sample((len(x), 1, 1)).to(x.device, x.dtype)
        perm = torch.randperm(len(x), device=x.device)
        return (x - mu) / sig * (lam * sig + (1 - lam) * sig[perm]) + lam * mu + (1 - lam) * mu[perm]

    def forward(self, pixels):
        mids = []
        a = None
        if (self.mixstyle_layers and self.training) or self.fuse_layers or self.attr_from is not None:
            x = self.vision.tokens(pixels, 0)
            for i, layer in enumerate(self.vision.layers):
                if i == self.attr_from:
                    t = x.shape[1]
                    x = torch.cat((x, self.attr_tokens.to(x.dtype).expand(len(x), -1, -1)), 1)
                    mask = torch.ones(t + 40, t + 40, dtype=torch.bool, device=x.device)
                    mask[:t, t:] = False  # image tokens never see the attribute tokens
                x = masked_layer(layer, x, mask) if self.attr_from is not None and i >= self.attr_from else layer(x)
                if self.training and i + 1 in self.mixstyle_layers:
                    x = self.mixstyle(x)
                if i + 1 in self.fuse_layers:
                    mids.append(x[:, 0])
            if self.attr_from is not None:
                x, a = x[:, :-40], x[:, -40:]
        else:
            x = self.vision.tokens(pixels)
        self.last_tokens = x  # R1: final hidden tokens for feature distillation
        pooled, self.last_embed = self.vision.pool(x)  # last_embed: used by the caption loss (T1)
        z = self.head(pooled, self.last_embed)
        if self.extra is not None:
            z = z + self.extra(self.vision.post_layernorm(x[:, 1:]))
        if self.fuse is not None:
            z = z + self.fuse(torch.cat(mids, -1))
        if a is not None:
            z = z + (self.vision.post_layernorm(a) * self.attr_w).sum(-1) + self.attr_b
        if self.pseudo_word is not None:
            word = torch.nn.functional.normalize(self.pseudo_word(self.last_embed), dim=-1)
            z = z + (word @ self.pseudo_text.T) * self.pseudo_gate
        return self.softcap * torch.tanh(z / self.softcap) if self.softcap else z


def lipsum_bank(weights, n=4096, length=8):
    """Lipsum-FT (Nam et al., ICLR 2024): normalised CLIP text features of n random token sequences."""
    from transformers import CLIPModel
    model = CLIPModel.from_pretrained(weights, local_files_only=True).eval()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 49406, (n, length), generator=g)  # 49406/49407 = BOS/EOS of the CLIP tokenizer
    ids = torch.cat((torch.full((n, 1), 49406), ids, torch.full((n, 1), 49407)), 1)
    with torch.no_grad():
        feats = torch.cat([model.get_text_features(input_ids=ids[i:i + 512]) for i in range(0, n, 512)])
    return torch.nn.functional.normalize(feats.float(), dim=-1)


def masked_layer(layer, x, mask):
    """clip_vit.EncoderLayer.forward with a boolean attention mask (True = may attend)."""
    b, t, w = x.shape
    h = layer.layer_norm1(x)
    q, k, v = (proj(h).view(b, t, layer.heads, w // layer.heads).transpose(1, 2)
               for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
    x = x + layer.out_proj(torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                           .transpose(1, 2).reshape(b, t, w))
    h = layer.fc1(layer.layer_norm2(x))
    return x + layer.fc2(h * torch.sigmoid(1.702 * h))


def newton_schulz(g, steps=5):
    """Approximate orthogonalisation U V^T of g (Muon, Jordan et al. 2024; quintic coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    x = x / (x.norm() + 1e-7)
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if tall else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for 2-D weights with the Moonlight scaling (update * 0.2 * sqrt(max(m, n))), so the update RMS
    matches AdamW and the AdamW learning rate / weight decay can be reused (Liu et al. 2025, Moonlight)."""

    def __init__(self, params, lr, weight_decay=0.0, momentum=0.95):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault('buf', torch.zeros_like(p.grad))
                buf.mul_(group['momentum']).add_(p.grad)
                g = p.grad.add(buf, alpha=group['momentum'])  # Nesterov
                u = newton_schulz(g) * 0.2 * max(p.shape) ** 0.5
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(u, alpha=-group['lr'])


def domain_of(path):
    return DOMAINS.index(path.split('/')[0])


def text_embeddings(weights, tokenizer, names):
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(weights, local_files_only=True).eval()
    tokens = CLIPTokenizer.from_pretrained(tokenizer, local_files_only=True)(
        [prompt(n) for n in names], padding=True, return_tensors='pt')
    with torch.no_grad():
        return model.get_text_features(**tokens)


def caption(y, annotated, names):
    """T1: one sentence describing the person from its (annotated) labels."""
    on = lambda n: n in names and annotated[names.index(n)] and y[names.index(n)] > 0.5
    known = lambda n: n in names and annotated[names.index(n)]
    who = 'woman' if on('Gender-Female') else 'man' if known('Gender-Female') else 'person'
    age = 'young ' if on('Age-Young') else 'elderly ' if on('Age-Old') else 'adult ' if on('Age-Adult') else ''
    hair = ('bald' if on('Hair-Length-Bald') else 'long hair' if on('Hair-Length-Long')
            else 'short hair' if on('Hair-Length-Short') else '')
    colours = lambda part: ' and '.join(n.split('-')[-1].lower().replace('other', 'multicoloured')
                                        for n in names if n.startswith(part + '-Color') and on(n))
    up = colours('UpperBody')
    top = ' '.join(w for w in (up, 'short-sleeved' if on('UpperBody-Length-Short') else 'long-sleeved'
                               if known('UpperBody-Length-Short') else '', 'top') if w)
    low = colours('LowerBody')
    garment = ('skirt or dress' if on('LowerBody-Type-Skirt&Dress')
               else 'shorts' if on('LowerBody-Length-Short') else 'trousers')
    bottom = ' '.join(w for w in (low, garment) if w)
    extras = [t for n, t in (('Accessory-Backpack', 'carrying a backpack'), ('Accessory-Bag', 'carrying a bag'),
                             ('Accessory-Hat', 'wearing a hat'), ('Accessory-Glasses-Sun', 'wearing sunglasses'),
                             ('Accessory-Glasses-Normal', 'wearing glasses')) if on(n)]
    art = 'an' if (age or who)[0] in 'aeiou' else 'a'
    s = f'a photo of {art} {age}{who}' + (f' with {hair}' if hair and hair != 'bald' else ' who is bald' if hair else '')
    return s + f', wearing a {top} and {bottom}' + (', ' + ', '.join(extras) if extras else '') + '.'


def caption_bank(weights, tokenizer, rows_labels, rows_domains, annotated, names, device):
    """Unique captions of the training rows -> normalised CLIP text features; returns (features, key->index)."""
    from transformers import CLIPModel, CLIPTokenizer
    keys, texts = {}, []
    for y, d in zip(rows_labels, rows_domains):
        k = (int(d), np.packbits(y > 0.5).tobytes())
        if k not in keys:
            keys[k] = len(texts)
            texts.append(caption(y, annotated[d] > 0, names))
    model = CLIPModel.from_pretrained(weights, local_files_only=True).eval().to(device)
    tok = CLIPTokenizer.from_pretrained(tokenizer, local_files_only=True)
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), 512):
            t = tok(texts[i:i + 512], padding=True, truncation=True, max_length=77, return_tensors='pt').to(device)
            feats.append(torch.nn.functional.normalize(model.get_text_features(**t).float(), dim=-1))
    del model
    print(f'caption bank: {len(texts)} unique captions, e.g. "{texts[0]}" | "{texts[len(texts) // 2]}"', flush=True)
    return torch.cat(feats), keys


def predict(model, loader, device, return_logits=False):
    raw = []
    model.eval()
    probs, labels, domains = [], [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                enabled=device.type in ('cuda', 'mps')):
        for x, y, d in loader:
            logits = model(x.to(device, non_blocking=True)).float()
            if hasattr(model, 'domain_bias'):
                logits = logits + model.domain_bias[GENERIC]
            if return_logits:
                raw.append(logits.cpu().numpy())
            probs.append(logits.sigmoid().cpu().numpy())
            labels.append(y.numpy())
            domains.append(d.numpy())
    result = np.concatenate(probs), np.concatenate(labels), np.array(DOMAINS)[np.concatenate(domains)]
    return (*result, np.concatenate(raw)) if return_logits else result


def backbone_hash(module):
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def save_probe_val(model, loader, size, device, path):
    """K4: source-val logits (same layout as prepare's probe.npz + domains) for threshold tuning / kappa choice."""
    model.eval()
    logits, labels, domains = [], [], []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for x, y, d in loader:
            z = model(x.to(device, non_blocking=True)).float()
            if hasattr(model, 'domain_bias'):
                z = z + model.domain_bias[GENERIC]
            logits.append(z.cpu().numpy())
            labels.append(y.numpy())
            domains.append(d.numpy())
        cf = model(prepare.content_free(tuple(size)).to(device)).float().cpu().numpy()
    np.savez(path, logits=np.concatenate(logits), labels=np.concatenate(labels),
             domains=np.array(DOMAINS)[np.concatenate(domains)], content_free=cf)


def wise(model, pretrained_state, finetuned_state, alpha):
    """WiSE-FT: interpolate between pre-trained and fine-tuned weights. A linear head
    has no meaningful pre-trained value, so only the text head is interpolated."""
    mix = lambda k, v: k in pretrained_state
    model.load_state_dict({k: (1 - alpha) * pretrained_state[k].to(v.device).float() + alpha * v.float()
                           if mix(k, v) else v for k, v in finetuned_state.items()}, strict=False)


def export(state, lora_scale=None):
    """Fold the generic domain-tag bias into the head bias (and LoRA updates into their weights) so the saved
    state is a plain PARModel."""
    state = dict(state)
    for k in [k for k in state if k.endswith('.lora_a')]:
        pre = k[:-len('lora_a')]
        a, b = state.pop(k), state.pop(pre + 'lora_b')
        state[pre + 'weight'] = state.pop(pre + 'base.weight') + lora_scale * b @ a
        if pre + 'base.bias' in state:
            state[pre + 'bias'] = state.pop(pre + 'base.bias')
    state.pop('crowd', None)  # per-source label transforms are training-only
    if 'domain_bias' in state:
        bias = state.pop('domain_bias')[GENERIC]
        key = 'head.net.1.bias' if 'head.net.1.bias' in state else 'head.bias'
        state[key] = state[key] + bias
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, help='CLIP tokenizer dir (default: --weights)')
    p.add_argument('--train-csv', type=Path, required=True)
    p.add_argument('--val-csv', type=Path, required=True)
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--held-out-domain', choices=DOMAINS, help='LODO fold; omit to train the final model on all domains')
    p.add_argument('--train-on-val', action='store_true', help='final model: train on train+val')
    p.add_argument('--size', type=int, nargs=2, default=(256, 128))
    p.add_argument('--aug', choices=('flip', 'strong'), default='strong')
    p.add_argument('--head', choices=('linear', 'text'), default='linear')
    p.add_argument('--extra-head', choices=('none', 'query', 'query1', 'query-nogate', 'region'), default='none',
                   help='patch-token head added to the CLS logits (zero-init)')
    p.add_argument('--heldout-every-epoch', action='store_true',
                   help='diagnostic: score the EMA on the held-out domain (prepare.py) after every epoch')
    p.add_argument('--teacher', nargs='+', help="B2: run dir of a frozen teacher (best_ema.pth + metrics.json); '{held}' is "
                   'replaced by the held-out domain, e.g. runs/lodo/B1l14/{held}')
    p.add_argument('--kd-weight', type=float, default=0.25, help='B2: weight of MSE(student logits, teacher logits)')
    p.add_argument('--kd-loss', choices=('mse', 'bernoulli-kl'), default='mse',
                   help='teacher loss; Bernoulli KL matches each independent attribute probability')
    p.add_argument('--fuse', type=int, nargs='*', default=(), help='F1: also use CLS of these blocks (1-based), zero-init head')
    p.add_argument('--attr-tokens', type=int, default=0, help='V1: 40 attribute tokens in the last k blocks')
    p.add_argument('--attr-text', type=Path, help='V1: full HF CLIP dir whose text tower initialises the tokens')
    p.add_argument('--pseudo-word-text', type=Path,
                   help='JGEL: HF CLIP dir providing fixed attribute text embeddings for a joint pseudo-word residual')
    p.add_argument('--pk', type=int, nargs=2, metavar=('P', 'K'),
                   help='Q1 stage 2: batches of P Market people x K images + P*K domain-balanced images')
    p.add_argument('--init-from', help='Q1 stage 2: checkpoint to start from ({held} = held-out domain)')
    p.add_argument('--ft-samples', type=int, default=0,
                   help='F1: set the number of fine-tuning epochs to round(ft_samples / training images)')
    p.add_argument('--wb-jitter', type=float, default=0.0, help='W1: per-channel gain jitter +-a (camera white balance)')
    p.add_argument('--gamma-jitter', type=float, default=0.0, help='W1: gamma = exp(U(-b, b)) (exposure)')
    p.add_argument('--mevid-prob', type=float, default=0.0, help='MEVID-like degradation: motion blur + 64-128 px + JPEG q30-50')
    p.add_argument('--synth-prob', type=float, default=0.0, help='Synth-like look: median-filter flattening, lighting ramp, colour cast')
    p.add_argument('--crop-min', type=float, default=0.85, help='random crop keeps this..100%% of each side')
    p.add_argument('--erase-prob', type=float, default=0.3, help='random erasing probability')
    p.add_argument('--attr-pw', default='', help='per-attribute pos_weight multipliers, e.g. Age-Young=2,Age-Old=1.5')
    p.add_argument('--lowres-prob', type=float, default=0.3,
                   help='training-only probability of the low-resolution camera down/up-sampling (strong aug)')
    p.add_argument('--jpeg-prob', type=float, default=0.0,
                   help='training-only JPEG recompression probability (quality 35-75, full chroma)')
    p.add_argument('--exact-samples', action='store_true',
                   help='T1: with --ft-samples, stop after exactly that many images (truncate the last epoch)')
    p.add_argument('--id-proto', type=float, default=0.0,
                   help='P3: weight of logit MSE to the per-person running-mean prediction (Market ids)')
    p.add_argument('--id-consistency', type=float, default=0.0,
                   help='P1-id: weight of logit MSE between two images of the same Market person (agreeing labels only)')
    p.add_argument('--consistency', type=float, default=0.0,
                   help='C1: weight of MSE between logits of two differently augmented views (2x compute)')
    p.add_argument('--mixstyle', type=int, nargs='*', default=(), help='MixStyle after these block indices (1-based), p 0.5')
    p.add_argument('--llrd', type=float, default=1.0, help='layer-wise lr decay per block below the top (1 = off)')
    p.add_argument('--arch', choices=('b16', 'l14', 'siglip', 'pe', 'pel', 'dinov3', 'dinov3l', 'mc2b', 'mc2l', 'hrnet', 'h14', 'tipsv2', 'mobileclip2', 'tulip', 'aimv2l', 'dinocnl', 'eva02l', 'siglip2l'), default='b16', help='l14: CLIP ViT-L/14 (teacher experiments)')
    p.add_argument('--muon', action='store_true', help='Muon for the unfrozen 2-D backbone weights (AdamW for the rest)')
    p.add_argument('--softcap', type=float, default=0.0, help='logit soft-capping c; 0 = off')
    p.add_argument('--unfreeze', type=int, default=4, help='number of last blocks to train')
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--lp-epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--eval-batch-size', type=int, default=256, help='val/held-out batch (lower for H/14: 256 OOMs on 16 GB)')
    p.add_argument('--cuda-allocator-gb', type=float, help='cap PyTorch CUDA allocator in decimal GB and require CUDA')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--backbone-lr', type=float, default=2e-5)
    p.add_argument('--head-lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--freeze-top', type=int, default=0, help='S2: number of last blocks kept frozen')
    p.add_argument('--rev-llrd', action='store_true', help='S1: layer-wise lr decays from the first block upwards')
    p.add_argument('--lora', type=int, default=0, help='Q2: LoRA rank on all block Linears (0 = full fine-tune)')
    p.add_argument('--lora-alpha', type=float, default=0.0, help='Q2: LoRA alpha (default = rank)')
    p.add_argument('--feat-teacher', help='R1: dir of a frozen PE-Core checkpoint whose tokens the student matches')
    p.add_argument('--feat-kd', type=float, default=1.0, help='R1: weight of the token-level cosine distillation')
    p.add_argument('--elr', type=float, default=0.0, help='L2: ELR weight lambda (0 = off)')
    p.add_argument('--elr-beta', type=float, default=0.7, help='L2: ELR temporal-ensemble momentum')
    p.add_argument('--group-ce', type=float, default=0.0,
                   help='A1: weight of an auxiliary softmax CE over the upper/lower colour groups (one-colour images)')
    p.add_argument('--focal', type=float, default=0.0, help='G8: focal gamma on the BCE (0 = off)')
    p.add_argument('--pos-power', type=float, default=0.5)
    p.add_argument('--neg-pstar-cap', type=float, default=0.0,
                   help='(from ttt v28) cap the optimal p(negative) w*t/(w*t+1-t) of smoothed rare-attribute negatives; 0 = off')
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--domain-balance', type=float, default=0.5)
    p.add_argument('--mask-missing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--min-positives', type=int, default=1,
                   help='A3: a (domain, attribute) pair with fewer positives counts as unannotated (masked)')
    p.add_argument('--caption-loss', type=float, default=0.0,
                   help='T1: weight of a multi-positive image-caption contrastive loss; captions built from the labels')
    p.add_argument('--logit-adjust', type=float, default=0.0,
                   help='A6: domain-aware logit adjustment (Menon et al. 2021): train on z + tau*logit(prior of the '
                        "image's source domain), predict with z; use with --pos-power 0")
    p.add_argument('--pw-effective', action='store_true',
                   help='A4: pos_weight from the sampler-weighted, annotation-masked training distribution')
    p.add_argument('--loss-control', choices=['standard', 'outer', 'clip19', 'asl', 'spa', 'db_focal', 'two_way', 'asl_grad', 'focal_grad'], default='standard')
    p.add_argument('--pw-annotated', action='store_true',
                   help='Count only available label pairs; do not apply sampler weighting')
    p.add_argument('--smooth-positives-only', action='store_true',
                   help='A2: label smoothing only lowers positive targets (1 -> 1-eps/2); negatives stay 0')
    p.add_argument('--wise-alphas', type=float, nargs='*', default=())
    p.add_argument('--crowd-colors', type=float, default=0.0, help='crowd-layer regulariser; 0 = off')
    p.add_argument('--lipsum', type=float, default=0.0,
                   help='L1 Lipsum-FT weight: MSE between fine-tuned and frozen image-text logits on random texts')
    p.add_argument('--lipsum-text', type=Path, help='full HF CLIP dir for the random-text features (default: --weights)')
    p.add_argument('--anchor', type=float, default=0.0, help='weight of reference anchoring; 0 = off')
    p.add_argument('--domain-tags', type=float, default=0.0, help='prob of generic tag; 0 = off')
    p.add_argument('--grad-ckpt', action='store_true', help='ViT archs (CLIP / PE / DINOv3): gradient checkpointing, '
                   'e.g. PE-L 280x140 at batch 64 on a 16 GB GPU (identical updates, ~30%% slower)')
    p.add_argument('--save-alpha', type=float, help='also save WiSE-FT weights at this alpha as final.pth')
    p.add_argument('--limit', type=int, default=0, help='smoke test: rows per split')
    p.add_argument('--seed', type=int, default=605)
    p.add_argument('--drop-fold', type=int, nargs=2, metavar=('I', 'K'),
                   help='k-fold soup expert: leave out training fold I of K (split by image, per domain)')
    p.add_argument('--train-domains', nargs='+', choices=DOMAINS, help='domain expert: train on these only')
    p.add_argument('--weight-mode', choices=['target', 'hard', 'jia'], default='target',
                   help='K1: target = PyTorch pos_weight on the smoothed target (legacy); hard = weight w on the whole '
                        'BCE of positive images (label smoothing then does not move the threshold); jia = standard PAR '
                        'baseline weights (Li 2015 / Jia 2020): e^(1-r) on positives, e^r on negatives, hard mode, '
                        'r = positive ratio under --pw-scope (ignores --pos-power)')
    p.add_argument('--pw-scope', choices=tct.SCOPES, default=None,
                   help='K2: images counted for pos_weight and the head-bias prior. all = every image (legacy), '
                        'annotated = only domains annotating the attribute, effective = alias of --pw-effective')
    p.add_argument('--tct-kappa', type=float, default=None,
                   help='K3: TCT, tau_j = pi_j^kappa 0.5^(1-kappa), w_j = (1-tau_j)/tau_j; forces --weight-mode hard '
                        'and --pw-scope annotated, ignores --pos-power')
    p.add_argument('--tct-target', choices=['mA', 'F1'], default='mA')
    p.add_argument('--tct-scope', choices=['annotated', 'all', 'effective'], default='annotated',
                   help='K3/C10 ablation: count the TCT prior over all images instead of annotated ones; effective = '
                        'annotated and weighted by the domain-balanced sampler (the distribution the loss sees)')
    p.add_argument('--tct-split', choices=['pos', 'sym'], default='pos',
                   help='E1: pos = w=(1-tau)/tau on positives (K3); sym = sqrt(w) on positives and 1/sqrt(w) on '
                        'negatives (same tau_eff, smaller gradient scale on rare attributes)')
    p.add_argument('--tct-tau-json', type=Path,
                   help="E2: explicit per-attribute target thresholds {attribute: tau} (e.g. CAPS' tau_eff, see "
                        "analysis/make_tau_json.py); enables TCT without --tct-kappa. '{held}' = held-out domain")
    p.add_argument('--tct-f1-json', type=Path, help='K3 F1 target: json {attribute: F*} from a previous source-val run')
    p.add_argument('--caps-control', choices=['neg-target', 'scale'],
                   help='controls at the tau_eff of CAPS (C7: --pos-power 0.5 --label-smoothing 0.1 --neg-pstar-cap 0.38). '
                        'neg-target (C16): hard BCE with the CAPS weight, t+ = 0.95 and the negative target that keeps '
                        'tau_eff; scale (C17): needs --tct-tau-json (C12all), multiplies the loss of attribute j by '
                        'M_caps,j / M_tct,j, the expected BCE mass under the sampler')
    p.add_argument('--log-grad-rms', type=int, default=0, metavar='N',
                   help='every N steps accumulate the RMS of dloss/dlogit per attribute, positives and negatives apart')
    p.add_argument('--reinit-head', action='store_true', help='K7 cRT: re-initialise the head after --init-from')
    p.add_argument('--placement-cell',choices=['C18','C19','TargetNeg','TargetPos'])
    p.add_argument('--audit-selection', action='store_true')
    args = p.parse_args()
    if args.audit_selection:
        from selection_audit import source_map
        if not args.held_out_domain or args.train_on_val or args.lora or args.domain_tags:
            p.error('Selection audit requires a source validation split and an ordinary head')
        best_map = -1.0
    if args.pw_annotated and args.pw_effective:
        p.error('--pw-annotated and --pw-effective are mutually exclusive')
    legacy_scope = 'effective' if args.pw_effective else 'annotated' if args.pw_annotated else 'all'
    if args.pw_scope and (args.pw_effective or args.pw_annotated) and args.pw_scope != legacy_scope:
        p.error(f'--pw-scope {args.pw_scope} contradicts the legacy flag (= {legacy_scope})')
    prior_scope = args.pw_scope or 'all'  # legacy runs always used the all-image prior, even with --pw-effective
    args.pw_scope = args.pw_scope or legacy_scope
    if args.tct_tau_json is not None:
        args.tct_tau_json = Path(str(args.tct_tau_json).replace('{held}', args.held_out_domain or ''))
        if args.tct_kappa is not None:
            p.error('--tct-tau-json and --tct-kappa are mutually exclusive')
    tct_on = args.tct_kappa is not None or args.tct_tau_json is not None
    if tct_on:
        if args.tct_kappa is not None and not 0 <= args.tct_kappa <= 1:
            p.error('--tct-kappa must be in [0, 1]')
        if '--pos-power' in sys.argv:
            print(f'WARNING: TCT ignores --pos-power {args.pos_power}', flush=True)
        if args.weight_mode != 'hard' and '--weight-mode' in sys.argv:
            print('WARNING: --tct-kappa forces --weight-mode hard', flush=True)
        args.weight_mode, args.pw_scope, prior_scope = 'hard', args.tct_scope, args.tct_scope
        if args.tct_target == 'F1' and not args.tct_f1_json:
            p.error('--tct-target F1 needs --tct-f1-json')
    if args.caps_control:
        if args.label_smoothing != 0.1 or args.smooth_positives_only or args.neg_pstar_cap or args.attr_pw or args.focal:
            p.error('--caps-control fixes the CAPS recipe: --label-smoothing 0.1 and no other loss modifier')
        if args.caps_control == 'scale' and (args.tct_tau_json is None or args.tct_scope != 'all'
                                             or args.tct_split != 'pos'):
            p.error('--caps-control scale needs --tct-tau-json <CAPS tau> --tct-scope all --tct-split pos')
        if args.caps_control == 'neg-target':
            if tct_on or args.weight_mode != 'hard' or args.pw_scope != 'all' or args.pos_power != 0.5:
                p.error('--caps-control neg-target needs --weight-mode hard --pos-power 0.5 and no TCT flag')
    if args.tct_split != 'pos' and not tct_on:
        p.error('--tct-split needs --tct-kappa or --tct-tau-json')
    if args.weight_mode in ('hard', 'jia'):
        if args.neg_pstar_cap:
            p.error('--neg-pstar-cap only makes sense with --weight-mode target (in hard mode the negative optimum '
                    'is t- itself, there is nothing to cap)')
        if args.loss_control != 'standard':
            p.error('--weight-mode hard replaces --loss-control; use --loss-control standard')
    if args.reinit_head and not args.init_from:
        p.error('--reinit-head needs --init-from')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if args.cuda_allocator_gb is not None:
        if device.type != 'cuda' or not math.isfinite(args.cuda_allocator_gb) or args.cuda_allocator_gb <= 0:
            p.error('--cuda-allocator-gb requires CUDA and a positive finite limit')
        cuda_index = torch.cuda.current_device()
        total_bytes = torch.cuda.get_device_properties(cuda_index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_allocator_gb * 10**9 / total_bytes), cuda_index)
    print(f'device {device}', flush=True)

    names, train_rows = read_rows(args.train_csv)
    _, val_rows = read_rows(args.val_csv)
    if args.limit:
        train_rows, val_rows = (random.sample(r, min(args.limit, len(r))) for r in (train_rows, val_rows))
    held = args.held_out_domain
    held_rows = [r for r in val_rows if held and r[0].startswith(held + '/')]
    train_rows = [r for r in train_rows if not (held and r[0].startswith(held + '/'))]
    val_rows = [r for r in val_rows if not (held and r[0].startswith(held + '/'))]
    if args.train_domains:  # selection still uses the validation images of all source domains
        train_rows = [r for r in train_rows if r[0].split('/')[0] in args.train_domains]
    if args.drop_fold:
        i, k = args.drop_fold
        order = np.random.default_rng(12345).permutation(len(train_rows))  # fixed split, independent of --seed
        train_rows = [train_rows[j] for n, j in enumerate(order) if n % k != i]
    if args.train_on_val:
        train_rows = train_rows + val_rows
    size = tuple(args.size)

    labels = np.asarray([r[1:] for r in train_rows], dtype=np.float32)
    domains = np.asarray([domain_of(r[0]) for r in train_rows])
    counts = np.bincount(domains, minlength=3).astype(float)
    sample_weight = counts[domains] ** -args.domain_balance
    sampler = WeightedRandomSampler(sample_weight, num_samples=len(train_rows), replacement=True)
    positive = labels.sum(0)
    # (domain, attribute) pairs with no positive in training data were not annotated there
    annotated = np.stack([labels[domains == d].sum(0) >= args.min_positives if counts[d] else np.ones(40, bool)
                          for d in range(3)]).astype(np.float32)
    if not args.mask_missing:
        annotated[:] = 1
    tau_target = None
    neg_weight = np.ones(len(names))
    if tct_on:  # K3: TCT weights from the annotation-scoped prior (E2: or explicit thresholds)
        s_pos, s_all = tct.scope_counts(labels, domains, annotated, args.tct_scope, sample_weight)
        pi = np.clip(s_pos / np.maximum(s_all, 1e-12), 1e-4, 1 - 1e-4)
        if args.tct_tau_json is not None:
            tau_map = json.loads(args.tct_tau_json.read_text())
            tau_target = np.clip(np.asarray([tau_map[n] for n in names], dtype=np.float64), 1e-4, 0.9999)
        else:
            f1 = None
            if args.tct_target == 'F1':
                f1_map = json.loads(args.tct_f1_json.read_text())
                f1 = np.asarray([f1_map[n] for n in names])
            tau_target = tct.tct_tau(pi, args.tct_kappa, args.tct_target, f1)
        pos_weight, neg_weight = tct.tct_split(tau_target, args.tct_split)
    elif args.weight_mode == 'jia':  # E4: standard PAR weighted BCE
        j_pos, j_all = tct.scope_counts(labels, domains, annotated, args.pw_scope, sample_weight)
        pos_weight, neg_weight = tct.jia_weights(j_pos / np.maximum(j_all, 1e-12))
    elif args.pw_scope == 'effective':  # A4: neg/pos under the distribution the loss actually sees (sampler weights, masked pairs)
        w = sample_weight[:, None] * annotated[domains]
        eff_pos, eff_all = (w * labels).sum(0), w.sum(0)
        pos_weight = ((eff_all - eff_pos) / np.maximum(eff_pos, 1e-8 + eff_all * 1e-6)) ** args.pos_power
    elif args.pw_scope == 'annotated':
        pos_weight = annotated_pos_weight(labels, domains, annotated, args.pos_power)
    else:
        pos_weight = ((len(labels) - positive) / np.maximum(positive, 1)) ** args.pos_power
    if args.loss_control == 'clip19':
        pos_weight = np.minimum(pos_weight, 19)
    observed_pos, observed_neg = annotated_counts(labels, domains, annotated)
    (args.output_dir / 'class_accounting.json').write_text(json.dumps({
        'attribute_names': names, 'positive': observed_pos.tolist(), 'negative': observed_neg.tolist(),
        'pos_weight': pos_weight.tolist(), 'availability': annotated.tolist(),
        'availability_provenance': 'training-positive heuristic; not a verified annotation schema',
        'weight_mode': {'effective': 'sampler_annotated', 'annotated': 'annotated', 'all': 'legacy'}[args.pw_scope],
    }, indent=2) + '\n')
    # K2: prior of the head-bias init under prior_scope (legacy: all images); `prior` below stays the all-image
    # prior because prepare.evaluate_heldout uses it for the cc calibration (scoring must not change)
    i_pos, i_all = tct.scope_counts(labels, domains, annotated, prior_scope, sample_weight)
    init_prior = np.clip(i_pos / np.maximum(i_all, 1e-12), 1e-4, 1 - 1e-4)
    if args.focal or args.loss_control != 'standard' or args.crowd_colors or args.logit_adjust:
        tau_eff = np.full(len(names), np.nan)  # not a pure weighted BCE: no closed form
    else:
        tau_eff = tct.tau_eff_for(pos_weight, args.label_smoothing,
                                  'hard' if args.weight_mode == 'jia' else args.weight_mode, args.neg_pstar_cap,
                                  args.smooth_positives_only, neg_weight)
    tct_info = {'weight_mode': args.weight_mode, 'pw_scope': args.pw_scope, 'prior_scope': prior_scope,
                'tct_kappa': args.tct_kappa, 'tct_target': args.tct_target, 'attribute_names': names,
                'pos_weight': np.asarray(pos_weight, float).tolist(), 'prior': init_prior.tolist(),
                'tct_split': args.tct_split, 'tct_tau_json': None if args.tct_tau_json is None else str(args.tct_tau_json),
                'neg_weight': np.asarray(neg_weight, float).tolist(),
                'tau_target': None if tau_target is None else tau_target.tolist(),
                'tau_eff': [None if np.isnan(t) else float(t) for t in tau_eff],
                'degenerate': [n for n, t in zip(names, tau_eff) if t <= 0]}
    if args.placement_cell:
        from placement import parameters, crossed_loss
        if (args.label_smoothing!=.1 or args.pos_power!=.75 or args.weight_mode!='target'
                or args.pw_scope!='all' or args.loss_control!='standard' or args.caps_control
                or args.smooth_positives_only or args.neg_pstar_cap or args.attr_pw or args.focal
                or args.crowd_colors or args.logit_adjust or tct_on):
            p.error('Crossed cell requires standard uncapped all-image weights, q=.75 and smoothing .1')
        s1,s0,r1,r0=parameters(np.asarray(pos_weight,dtype=float),args.placement_cell)
        tau=tct.tau_eff(s1*r1,s1*(1-r1),s0*r0,s0*(1-r0))
        tct_info.update(placement_cell=args.placement_cell, mass_pos=s1.tolist(),mass_neg=s0.tolist(),
                        effective_pos=r1.tolist(),effective_neg=r0.tolist(),tau_eff=tau.tolist(),
                        degenerate=[n for n,t in zip(names,tau) if t<=0])
    caps_neg_t = loss_scale = None
    if args.caps_control:
        w_caps, coef_caps, tau_caps = tct.caps_reference(positive, len(labels))
        e_pos, e_all = tct.scope_counts(labels, domains, annotated, 'effective', sample_weight)
        pi_eff = e_pos / np.maximum(e_all, 1e-12)
        tct_info.update(caps_control=args.caps_control, tau_caps=tau_caps.tolist(), prior_effective=pi_eff.tolist())
        if args.caps_control == 'neg-target':
            assert np.allclose(w_caps, pos_weight, rtol=1e-5)
            pos_weight, caps_neg_t = tct.matched_neg_target(w_caps, tau_caps)
            tp = 1 - args.label_smoothing / 2
            coef = (pos_weight * tp, pos_weight * (1 - tp), caps_neg_t, 1 - caps_neg_t)
            tau_eff = tct.tau_eff(*coef)
            tct_info.update(tau_eff=tau_eff.tolist(), pos_weight=pos_weight.tolist(), neg_target=caps_neg_t.tolist(),
                            degenerate=[n for n, t in zip(names, tau_eff) if t <= 0])
        else:
            coef = tct.coefficients(pos_weight, args.label_smoothing, 'hard')
            loss_scale = np.where(e_all > 0, tct.loss_mass(pi_eff, *coef_caps) / tct.loss_mass(pi_eff, *coef), 1.0)
            scaled = tuple(loss_scale * c for c in coef)
            assert np.allclose(tct.loss_mass(pi_eff, *scaled)[e_all > 0], tct.loss_mass(pi_eff, *coef_caps)[e_all > 0])
            assert np.abs(tct.tau_eff(*scaled) - tau_eff).max() < 1e-9
            tct_info['loss_scale'] = loss_scale.tolist()
        if not args.limit:  # --limit changes the counts, so the tau json of the full split cannot match
            assert np.abs(tau_eff - tau_caps).max() < 1e-6, 'tau_eff differs from CAPS'
        print(f'caps-control {args.caps_control}: max |tau - tau_caps| {np.abs(tau_eff - tau_caps).max():.2e}', flush=True)
    if tct_info['degenerate']:
        print(f"WARNING: tau_eff <= 0 (predicts positive everywhere) for {tct_info['degenerate']}", flush=True)

    # spawn: workers do not inherit the parent's CPU copies of the CLIP weights (shared server RAM)
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == 'cuda',
                     multiprocessing_context='spawn' if args.workers else None)
    train_set = Images(train_rows, args.image_root, size, True, args.aug)
    train_set.wb, train_set.gamma = args.wb_jitter, args.gamma_jitter
    train_set.jpeg_prob = args.jpeg_prob
    train_set.lowres_prob = args.lowres_prob
    train_set.mevid_prob, train_set.synth_prob = args.mevid_prob, args.synth_prob
    train_set.crop_min, train_set.erase_prob = args.crop_min, args.erase_prob
    if args.elr:  # L2: early-learning regularisation (Liu et al., NeurIPS 2020), binary per attribute
        train_set.with_index = True
        elr_t = torch.zeros(len(train_rows), 40, device=device)
        elr_seen = torch.zeros(len(train_rows), dtype=torch.bool, device=device)
    if args.id_proto or args.pk:
        n_people = train_set.set_identity_index()
        proto = torch.zeros(n_people, 40, device=device)
        seen = torch.zeros(n_people, dtype=torch.bool, device=device)
        print(f'identity prototypes: {n_people} people', flush=True)
    if args.id_consistency:
        print(f'identity pairs: {train_set.set_identity_pairs()} images with a same-person partner', flush=True)
    if args.pk:  # Q1 stage 2: person-grouped batches
        train_loader = DataLoader(train_set, batch_sampler=PKBatches(train_set.person, sample_weight, *args.pk),
                                  persistent_workers=args.workers > 0, **loader_kw)
    else:
        train_loader = DataLoader(train_set,
                                  batch_size=args.batch_size, sampler=sampler, drop_last=True,
                                  persistent_workers=args.workers > 0, **loader_kw)
    # val loader keeps its workers: spawned once, not every epoch (worker segfaults at spawn hang the run)
    eval_loader = lambda rows, keep=False: DataLoader(Images(rows, args.image_root, size), batch_size=args.eval_batch_size,
                                                      persistent_workers=keep and args.workers > 0, **loader_kw)
    val_loader = eval_loader(val_rows, True) if val_rows and not args.train_on_val else None
    held_loader = eval_loader(held_rows) if held_rows else None

    model = PARPlus(size, args.head, args.extra_head, names, args.softcap, args.arch)
    model.mixstyle_layers = tuple(args.mixstyle)
    if args.fuse:
        model.set_fuse(args.fuse)
    weights_file = args.weights if args.weights.is_file() else args.weights / 'pytorch_model.bin'
    state = torch.load(weights_file, map_location='cpu', weights_only=True)  # HF CLIP or our shared.pth
    state = {k: v.float() for k, v in state.items()}
    model.vision.load_hf_state(state)
    if args.grad_ckpt:
        assert hasattr(model.vision, 'grad_ckpt'), 'this arch has no gradient checkpointing'
        model.vision.grad_ckpt = True
    prior = np.clip(positive / len(labels), 1e-4, 1 - 1e-4)
    bias_prior = prior if prior_scope == 'all' else init_prior  # K2 (legacy: exactly the old float32 prior)

    def init_head():
        with torch.no_grad():
            if args.head == 'text':
                model.head.text.copy_(text_embeddings(args.weights, args.tokenizer or args.weights, names))
                # bias so that the zero-shot mean similarity maps to the class prior
                model.head.bias.copy_(torch.tensor(np.log(bias_prior / (1 - bias_prior)), dtype=torch.float32)
                                      - model.head.logit_scale.exp() * 0.2)
            else:
                model.head.net[1].bias.copy_(torch.tensor(np.log(bias_prior / (1 - bias_prior)) * (1 - args.logit_adjust)))
    init_head()
    del state
    lora_scale = None
    if args.lora:  # Q2: low-distortion fine-tuning; merged before checkpoints are written
        add_lora(model.vision.layers, args.lora, args.lora_alpha or args.lora)
        lora_scale = (args.lora_alpha or args.lora) / args.lora
    if args.init_from:  # Q1 stage 2: continue from a finished run of this fold
        init = Path(str(args.init_from).format(held=held))
        model.load_state_dict({k: v.float() for k, v in torch.load(init, map_location='cpu', weights_only=True).items()},
                              strict=False)
        print(f'initialised from {init}', flush=True)
        if args.reinit_head:  # K7 cRT: fresh classifier on the frozen representation
            for m in model.head.modules():
                if m is not model.head and hasattr(m, 'reset_parameters'):
                    m.reset_parameters()
            init_head()
            print('head re-initialised', flush=True)
    if args.attr_tokens:
        text = text_embeddings(args.attr_text, args.tokenizer or args.attr_text, names) if args.attr_text else None
        model.set_attr_tokens(args.attr_tokens, text)
    if args.pseudo_word_text:
        model.set_pseudo_word(text_embeddings(args.pseudo_word_text, args.tokenizer or args.pseudo_word_text, names))
    if args.domain_tags:
        model.domain_bias = torch.nn.Parameter(torch.zeros(GENERIC + 1, 40))
    colour_groups = [[i for i, n in enumerate(names) if n.startswith(part + '-Color')]
                     for part in ('UpperBody', 'LowerBody')]
    if args.crowd_colors:
        model.crowd = torch.nn.Parameter(torch.zeros(len(DOMAINS), 2, 12, 12))  # delta from identity
    keep = lambda k: args.head == 'text' or k.startswith('vision.')
    pretrained_state = {k: v.detach().clone().half() for k, v in model.state_dict().items()
                        if v.is_floating_point() and keep(k)}
    model.to(device)
    first = len(model.vision.layers) - args.unfreeze
    reference = copy.deepcopy(model.vision).eval().requires_grad_(False) if args.anchor or args.lipsum else None
    bank = lipsum_bank(args.lipsum_text or args.weights).to(device) if args.lipsum else None
    model.vision.requires_grad_(False)
    top = [model.vision.post_layernorm, model.vision.visual_projection, *([model.vision.head] if hasattr(model.vision, 'head') else [])]
    tuned = list(model.vision.layers[-args.unfreeze:]) if args.unfreeze else []  # K7: 0 = frozen (was: all blocks)
    if not args.unfreeze:
        top = []
    if args.freeze_top:  # S2: keep the last blocks at their pretrained weights (surgical fine-tuning)
        tuned = tuned[:-args.freeze_top]
    blocks = [*tuned, *top]
    lora_blocks = set(map(id, model.vision.layers)) if args.lora else set()
    backbone_params = [q for b in blocks for n, q in b.named_parameters() if id(b) not in lora_blocks or 'lora_' in n]
    feat_teacher = None
    if args.feat_teacher:  # R1 (AM-RADIO-style): match every token of a frozen foundation model through an adaptor
        feat_teacher = TimmPEVision(size)
        feat_teacher.load_hf_state(torch.load(Path(args.feat_teacher) / 'pytorch_model.bin', map_location='cpu', weights_only=True))
        feat_teacher = feat_teacher.to(device).eval().requires_grad_(False)
        width = model.vision.post_layernorm.normalized_shape[0]
        model.adaptor = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, 1024), torch.nn.GELU(),
                                            torch.nn.Linear(1024, 768)).to(device)
        print(f'feature teacher {args.feat_teacher}', flush=True)
    head_params = (list(model.head.parameters()) + (list(model.extra.parameters()) if model.extra else [])
                   + (list(model.fuse.parameters()) if model.fuse is not None else [])
                   + ([model.attr_tokens, model.attr_w, model.attr_b] if args.attr_tokens else [])
                   + (list(model.pseudo_word.parameters()) + [model.pseudo_gate] if model.pseudo_word is not None else [])
                   + (list(model.adaptor.parameters()) if feat_teacher is not None else []) + ([model.domain_bias] if args.domain_tags else [])
                   + ([model.crowd] if args.crowd_colors else []))
    muon_params = [q for q in backbone_params if q.ndim == 2] if args.muon else []
    adam_backbone = [q for q in backbone_params if not any(q is m for m in muon_params)]
    if args.llrd < 1.0:  # layer-wise lr decay: top unfrozen block gets backbone_lr, each lower one x llrd
        depth = {id(q): 0 for b in top for q in b.parameters()}
        order = tuned if args.rev_llrd else list(reversed(tuned))  # S1: reverse = lowest block gets the full lr
        for i, layer in enumerate(order):
            depth.update({id(q): i for q in layer.parameters()})
        groups = {}
        for q in adam_backbone:
            groups.setdefault(depth[id(q)], []).append(q)
        backbone_groups = [{'params': g, 'lr': args.backbone_lr * args.llrd ** k, 'weight_decay': args.weight_decay}
                           for k, g in sorted(groups.items())]
    else:
        backbone_groups = [{'params': adam_backbone, 'lr': args.backbone_lr, 'weight_decay': args.weight_decay}]
    optimizer = torch.optim.AdamW(backbone_groups + [{'params': head_params, 'lr': args.head_lr, 'weight_decay': 0.0}])
    muon = Muon(muon_params, lr=args.backbone_lr, weight_decay=args.weight_decay) if muon_params else None
    if args.ft_samples:  # F1: fine-tuning length in images seen, not epochs (held-out peaks at ~180k images)
        args.epochs = max(1, round(args.ft_samples / len(train_rows)))
        print(f'ft-samples {args.ft_samples} -> {args.epochs} fine-tuning epochs of {len(train_rows)} images', flush=True)
    steps_per_epoch = len(train_loader)
    total = args.epochs * steps_per_epoch
    ft_steps = None
    if args.ft_samples and args.exact_samples:  # T1: stop after exactly ft_samples images (last epoch truncated)
        ft_steps = max(1, args.ft_samples // args.batch_size)
        args.epochs, total = math.ceil(ft_steps / steps_per_epoch), ft_steps
        print(f'exact: {ft_steps} fine-tuning steps over {args.epochs} epochs', flush=True)
    ft_done = 0
    warmup = steps_per_epoch // 2

    def lr_factor(step):  # LP epochs use the head lr only; backbone gets warmup + cosine
        s = step - args.lp_epochs * steps_per_epoch
        if s < 0:
            return 1.0
        return min(1.0, (s + 1) / max(warmup, 1)) * 0.5 * (1 + math.cos(math.pi * s / max(total, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    muon_scheduler = torch.optim.lr_scheduler.LambdaLR(muon, lr_factor) if muon else None
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    for item in filter(None, args.attr_pw.split(',')):  # targeted rare-attribute boost (not the global --pos-power)
        name, mult = item.split('=')
        pos_weight[names.index(name)] *= float(mult)
    pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    if args.placement_cell:
        placement_params=parameters(pos_weight_t,args.placement_cell)
    neg_weight_t = torch.tensor(neg_weight, dtype=torch.float32, device=device)
    if args.loss_control in ('db_focal', 'two_way', 'asl_grad', 'focal_grad'):
        from par_losses import db_focal, two_way
        if args.label_smoothing or args.pos_power or args.focal or args.weight_mode in ('hard','jia'):
            p.error('Use hard labels, pos-power 0 and no extra weighting for baselines')
        if args.loss_control == 'db_focal':
            mask = annotated[domains]
            db_counts = tuple(torch.as_tensor(a, device=device) for a in ((labels * mask).sum(0), mask.sum(0)))
    annotated_t = torch.tensor(annotated, device=device)
    caps_neg_tt = None if caps_neg_t is None else torch.tensor(caps_neg_t, dtype=torch.float32, device=device)
    loss_scale_t = None if loss_scale is None else torch.tensor(loss_scale, dtype=torch.float32, device=device)
    teachers = []  # B2/K1: frozen teachers see the same augmented batch (resized to their input size); logits averaged
    for tpath in args.teacher or []:
        tdir = Path(tpath.format(held=held))
        tmeta = json.loads((tdir / 'metrics.json').read_text())
        tsize = tuple(tmeta['size'])
        teacher = PARPlus(tsize, tmeta['head'], arch=tmeta.get('arch', 'b16'))
        tw = Path(tmeta['weights'])
        tw = tw if tw.is_file() else tw / 'pytorch_model.bin'
        teacher.vision.load_hf_state({k: v.float() for k, v in torch.load(tw, map_location='cpu', weights_only=True).items()})
        teacher.load_state_dict({k: v.float() for k, v in torch.load(tdir / 'best_ema.pth', map_location='cpu',
                                                                   weights_only=True).items()}, strict=False)
        teachers.append((teacher.to(device).eval().requires_grad_(False), tsize))
        print(f'teacher {tdir} arch {tmeta.get("arch", "b16")} size {tsize}', flush=True)
    if args.caption_loss:
        cap_feats, cap_keys = caption_bank(args.weights, args.tokenizer or args.weights, labels, domains,
                                           annotated, names, device)
    # per-domain prior (pooled prior where the pair is not annotated) -> tau * logit offset per training domain
    dom_prior = np.stack([np.where(annotated[k] > 0, labels[domains == k].mean(0) if counts[k] else prior, prior)
                          for k in range(3)])
    dom_prior = np.clip(dom_prior, 1e-4, 1 - 1e-4)
    la_offset = torch.tensor(args.logit_adjust * np.log(dom_prior / (1 - dom_prior)), dtype=torch.float32, device=device)
    eps = args.label_smoothing

    history, best, best_epoch = [], -1.0, 0
    ema_bias_snapshot = None
    started = time.monotonic()
    frozen_hash = None
    if not args.unfreeze:  # K7: verify the backbone really is frozen
        n_train = sum(q.numel() for q in backbone_params)
        assert n_train == 0, f'--unfreeze 0 but {n_train} backbone parameters are in the optimizer'
        frozen_hash = backbone_hash(model.vision)
        print(f'backbone frozen: 0 trainable backbone params, head params '
              f'{sum(q.numel() for q in head_params)}, hash {frozen_hash[:12]}', flush=True)
    for epoch in range(1, args.lp_epochs + args.epochs + 1):
        lp = epoch <= args.lp_epochs
        for q in backbone_params:
            q.requires_grad_(not lp)
        model.train()
        t0, loss_sum, seen_n = time.monotonic(), 0.0, 0
        step_i, grad_stats = 0, torch.zeros(4, len(names), dtype=torch.float64, device=device)
        grad_conc = torch.zeros(4, len(names), dtype=torch.float64, device=device)  # per-sample concentration
        for batch in train_loader:
            x, y, d = batch[:3]
            x, y, d = x.to(device, non_blocking=True), y.to(device, non_blocking=True), d.to(device)
            anchor = lipsum = torch.zeros((), device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ('cuda', 'mps')):
                if reference is None or lp:
                    logits = model(x).float()
                else:
                    with torch.no_grad():  # layers below `first` are frozen and shared
                        shared = model.vision.tokens(x, first)
                        _, ref_embed = reference.tail(shared, first)
                    pooled, embed = model.vision.tail(shared, first)
                    logits = model.head(pooled, embed).float()
                    anchor = 1 - torch.nn.functional.cosine_similarity(
                        embed.float(), ref_embed.float(), dim=-1).mean()
                    if bank is not None:
                        t = bank[torch.randint(len(bank), (80,), device=device)]
                        energy = lambda e: 100 * torch.nn.functional.normalize(e.float(), dim=-1) @ t.T
                        lipsum = (energy(embed) - energy(ref_embed)).pow(2).mean()
            if args.domain_tags:
                tag = torch.where(torch.rand(len(d), device=device) < args.domain_tags,
                                  torch.full_like(d, GENERIC), d)
                logits = logits + model.domain_bias[tag]
            if args.crowd_colors:
                noisy = logits.clone()
                for g, idx in enumerate(colour_groups):
                    clean = logits[:, idx]
                    noisy[:, idx] = clean + torch.einsum('bi,bij->bj', clean, model.crowd[d, g])
                logits = noisy
            if args.logit_adjust:
                logits = logits + la_offset[d]
            target = y * (1 - eps / 2) if args.smooth_positives_only else y * (1 - eps) + eps / 2
            if args.neg_pstar_cap:  # optimum p(negative) = w t / (w t + 1 - t), capped at neg_pstar_cap (ttt v28)
                c = args.neg_pstar_cap
                old_t = 0.0 if args.smooth_positives_only else eps / 2
                pstar = pos_weight_t * old_t / (pos_weight_t * old_t + 1 - old_t)
                neg_t = torch.where(pstar > c, c / (pos_weight_t * (1 - c) + c), torch.full_like(pstar, old_t))
                target = torch.where(y > 0.5, target, neg_t.expand_as(y))
            if caps_neg_tt is not None:  # C16
                target = torch.where(y > 0.5, target, caps_neg_tt.expand_as(y))
            if args.placement_cell:
                loss=crossed_loss(logits,y,placement_params)
            elif args.weight_mode in ('hard', 'jia'):  # K1: weight on the hard label, smoothing does not move tau_eff
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
                loss = loss * torch.where(y > 0.5, pos_weight_t, neg_weight_t)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, target, pos_weight=pos_weight_t, reduction='none')
            if args.loss_control == 'outer':
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
                loss = loss * torch.where(y > 0.5, pos_weight_t, 1.0)
            elif args.loss_control == 'db_focal':
                loss = db_focal(logits, y, annotated_t[d], db_counts)
            elif args.loss_control == 'focal_grad':
                loss = loss * (1 - torch.sigmoid((2*y-1)*logits.float())).square()
            elif args.loss_control in ('asl', 'asl_grad'):
                prob = logits.float().sigmoid()
                neg = (1 - prob + 0.05).clamp(max=1)
                # Hard targets, gamma_pos=1, gamma_neg=4, detached focusing factor.
                pt = torch.where(y > 0.5, prob, neg)
                loss = -pt.clamp_min(1e-8).log() * (1 - (pt.detach() if args.loss_control == 'asl' else pt)).pow(4 - 3 * y)
            elif args.loss_control == 'spa':
                # Cheng & Vasconcelos CVPR 2024, eq. 16 with (zeta+, k+, b+, zeta-, k-, b-) = (1, 1, 0, 5, 3, 1)
                z = logits.float()
                loss = torch.where(y > 0.5, torch.nn.functional.softplus(-z),
                                   torch.nn.functional.softplus(3 * (z - 1)) / 5)
            if args.focal:  # G8: focal modulation (1 - p_t)^gamma on top of pos_weight (hard, e.g. occluded, examples)
                p_t = torch.where(y > 0.5, torch.sigmoid(logits), torch.sigmoid(-logits))
                loss = loss * (1 - p_t).detach().pow(args.focal)
            weight = annotated_t[d]
            if loss_scale_t is not None:  # C17
                loss = loss * loss_scale_t
            if args.log_grad_rms and step_i % args.log_grad_rms == 0:
                g2 = torch.autograd.grad((loss * weight).sum(), logits, retain_graph=True)[0].double().pow(2)
                for k, m in enumerate((y * weight, (1 - y) * weight)):
                    grad_stats[k] += (g2 * m).sum(0)
                    grad_stats[k + 2] += m.double().sum(0)
                g2w = g2 * weight.double()  # per-sample squared logit gradient (masked by annotation weight)
                grad_conc[0] += g2w.sum(0)           # sum g^2   -> Kish ESS = (sum g^2)^2 / sum g^4 per batch
                grad_conc[1] += g2w.pow(2).sum(0)    # sum g^4
                grad_conc[2] += g2w.max(0).values / g2w.sum(0).clamp(min=1e-30)  # top-1 sample share in batch
                grad_conc[3] += 1
            step_i += 1
            if args.loss_control == 'two_way':
                loss = two_way(logits, y, weight)
            else:
                loss = (loss * weight).sum() / weight.sum()
            loss = loss + args.anchor * anchor + args.lipsum * lipsum
            if args.consistency and not lp:  # C1: second view = flip + brightness/contrast + random erasing (GPU)
                x2 = x.flip(-1)
                g = 1 + 0.2 * (torch.rand(len(x), 1, 1, 1, device=device) - 0.5)
                x2 = (x2 - x2.mean((2, 3), keepdim=True)) * g + x2.mean((2, 3), keepdim=True) + 0.2 * (torch.rand(len(x), 1, 1, 1, device=device) - 0.5)
                h, w = x2.shape[-2:]
                eh, ew = h // 4, w // 4
                y0, x0 = int(torch.randint(0, h - eh, ())), int(torch.randint(0, w - ew, ()))
                x2[:, :, y0:y0 + eh, x0:x0 + ew] = 0
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ('cuda', 'mps')):
                    logits2 = model(x2).float()
                loss = loss + args.consistency * (logits - logits2).pow(2).mean()
            if args.id_consistency and not lp and batch[5].any():  # P1-id: same person, other image
                has = batch[5].to(device)
                x2, y2 = batch[3].to(device, non_blocking=True)[has], batch[4].to(device)[has]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ('cuda', 'mps')):
                    logits2 = model(x2).float()
                agree = (y[has] == y2).float() * annotated_t[d[has]]  # only where both images carry the same label
                loss = loss + args.id_consistency * ((logits[has] - logits2).pow(2) * agree).sum() / agree.sum().clamp(min=1)
            if args.id_proto and not lp:  # P3: pull each image towards its person's mean prediction (EMA bank)
                pid = batch[3].to(device)
                m = pid >= 0
                if m.any():
                    pm = pid[m]
                    with torch.no_grad():
                        cur = logits[m].detach()
                        proto[pm] = torch.where(seen[pm, None], 0.9 * proto[pm] + 0.1 * cur, cur)
                        seen[pm] = True
                    loss = loss + args.id_proto * (logits[m] - proto[pm]).pow(2).mean()
            if args.elr and not lp:  # pull towards the temporal ensemble of this image's own earlier predictions
                ii = batch[3].to(device)
                prob = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
                with torch.no_grad():
                    cur = prob.detach()
                    elr_t[ii] = torch.where(elr_seen[ii, None], args.elr_beta * elr_t[ii] + (1 - args.elr_beta) * cur, cur)
                    elr_seen[ii] = True
                agree = prob * elr_t[ii] + (1 - prob) * (1 - elr_t[ii])
                loss = loss + args.elr * torch.log(1 - agree).mean()
            if args.group_ce and not lp:  # A1: colour groups are ~categorical (98.8-99.8 % one colour): auxiliary
                for idx in colour_groups:      # softmax CE on images with exactly one annotated colour in the group
                    yg = y[:, idx]
                    one = (yg.sum(1) == 1) & (annotated_t[d][:, idx].min(1).values > 0)
                    if one.any():
                        loss = loss + args.group_ce * torch.nn.functional.cross_entropy(logits[one][:, idx], yg[one].argmax(1))
            if feat_teacher is not None and not lp:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    tt = feat_teacher.post_layernorm(feat_teacher.tokens(x)).float()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    st = model.adaptor(model.last_tokens).float()
                n = min(st.shape[1], tt.shape[1])  # same grid; CLS + patches
                loss = loss + args.feat_kd * (1 - torch.nn.functional.cosine_similarity(st[:, -n:], tt[:, -n:], dim=-1)).mean()
            if teachers:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    t_logits = sum(t(x if ts == size else torch.nn.functional.interpolate(
                        x, size=ts, mode='bilinear', align_corners=False)).float() for t, ts in teachers) / len(teachers)
                kd = ((logits - t_logits).pow(2).mean() if args.kd_loss == 'mse' else
                      torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.sigmoid(t_logits)))
                loss = loss + args.kd_weight * kd
            if args.caption_loss and not lp:
                yb, db = y.cpu().numpy(), d.cpu().numpy()
                ids = torch.tensor([cap_keys[(int(k), np.packbits(v > 0.5).tobytes())] for v, k in zip(yb, db)],
                                   device=device)
                img = torch.nn.functional.normalize(model.last_embed.float(), dim=-1)
                txt = cap_feats[ids]
                same = (ids[:, None] == ids[None, :]).float()  # identical captions are all positives
                sim = 30.0 * img @ txt.t()
                loss = loss + args.caption_loss * -(same / same.sum(1, keepdim=True) * sim.log_softmax(1)).sum(1).mean()
            if args.crowd_colors:
                loss = loss + args.crowd_colors * model.crowd.pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            if muon:
                muon.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if muon:
                muon.step()
                muon_scheduler.step()
            loss_sum += float(loss.detach()) * len(x)
            seen_n += len(x)
            decay = 0.0 if lp else args.ema  # EMA only tracks the fine-tuning phase
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.copy_(m) if decay == 0.0 or not e.is_floating_point() else e.lerp_(m, 1 - decay)
            ft_done += not lp
            if ft_steps is not None and ft_done >= ft_steps:
                break
        row = {'epoch': epoch, 'phase': 'lp' if lp else 'ft', 'train_loss': loss_sum / max(seen_n, 1),
               'train_seconds': time.monotonic() - t0}
        if val_loader is not None:
            if args.audit_selection:
                probs, truth, doms, raw = predict(ema, val_loader, device, return_logits=True)
                score, by_domain = source_map(truth, raw, doms)
                row.update(source_map=score, source_map_domains=by_domain)
                if not lp and score > best_map:
                    best_map, map_epoch = score, epoch
                    map_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            else:
                probs, truth, doms = predict(ema, val_loader, device)
            metrics = challenge_score(truth, probs, doms)
            row.update({k: metrics[k] for k in ('mA', 'Inst_F1', 'Challenge_Avg')})
            if metrics['Challenge_Avg'] > best and not lp:
                best, best_epoch = metrics['Challenge_Avg'], epoch
                torch.save(export(ema.state_dict(), lora_scale), args.output_dir / 'best_ema.pth')
        if args.domain_tags:
            ema_bias_snapshot = ema.domain_bias.detach().cpu().tolist()
        if args.heldout_every_epoch:  # diagnostic only; selection still uses source validation
            h = prepare.evaluate_heldout(ema, size, held, prior, device, args.workers,
                                         val_csv=str(args.val_csv), train_csv=str(args.train_csv),
                                         image_root=str(args.image_root), batch_size=args.eval_batch_size)
            row.update(heldout_cc=h['cc']['Challenge_Avg'], heldout_raw=h['raw']['Challenge_Avg'])
        print(json.dumps(row), flush=True)
        if args.log_grad_rms:  # sums of squares and counts, so epochs/attributes can be pooled later
            row['grad_sq_pos'], row['grad_sq_neg'], row['grad_n_pos'], row['grad_n_neg'] = grad_stats.tolist()
            row['grad_sum2'], row['grad_sum4'], row['grad_top1_share'], row['grad_steps'] = grad_conc.tolist()
        history.append(row)
    if frozen_hash is not None:
        assert backbone_hash(model.vision) == frozen_hash, 'backbone weights changed under --unfreeze 0'
        print('backbone hash unchanged after training', flush=True)
    if val_loader is None or best_epoch == 0:  # no selection split: keep the final EMA
        torch.save(export(ema.state_dict(), lora_scale), args.output_dir / 'best_ema.pth')
        best_epoch = history[-1]['epoch']

    result = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              'train_images': len(train_rows), 'best_epoch': best_epoch, 'source_val_best': best,
              'pos_weight_max': float(pos_weight.max()), 'annotated': annotated.tolist(),
              'total_seconds': time.monotonic() - started, 'history': history, 'tct': tct_info}
    if args.audit_selection:
        result['selected_epochs'] = {'H': best_epoch, 'map': map_epoch, 'final': history[-1]['epoch']}
        for selector in ('final', 'map'):
            if selector == 'map':
                ema.load_state_dict(map_state)
            dest = args.output_dir / selector
            dest.mkdir()
            save_probe_val(ema, held_loader, size, device, dest / 'probe.npz')
        del map_state
    finetuned = torch.load(args.output_dir / 'best_ema.pth', map_location='cpu', weights_only=True)  # cpu: H/14 OOMs with a 2nd GPU copy
    if hasattr(ema, 'domain_bias'):
        ema.domain_bias.data.zero_()  # already folded into the head bias by export()
        result['domain_bias'] = ema_bias_snapshot
    if args.lora:
        merge_lora(ema)  # the saved best checkpoint holds merged weights
    missing = ema.load_state_dict(finetuned, strict=False).missing_keys
    assert not [k for k in missing if k.startswith('vision.')], missing[:5]
    if val_loader is not None:
        probs, truth, doms = predict(ema, val_loader, device)
        np.savez_compressed(args.output_dir / 'validation_predictions.npz',
                            probabilities=probs, labels=truth, domains=np.asarray(doms),
                            paths=np.asarray([r[0] for r in val_rows]))
        result['validation'] = challenge_score(truth, probs, doms)
        save_probe_val(ema, val_loader, size, device, args.output_dir / 'probe_val.npz')  # K4
    if held:
        t_eval = time.monotonic()
        result['prepare'] = prepare.evaluate_heldout(ema, size, held, prior, device, args.workers,
                                                     save=args.output_dir / 'probe.npz', val_csv=str(args.val_csv),
                                                     train_csv=str(args.train_csv), image_root=str(args.image_root),
                                                     batch_size=args.eval_batch_size)
        result['heldout_eval_seconds'] = time.monotonic() - t_eval
    if device.type == 'cuda':
        result['peak_vram_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        result['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
    if held_loader is not None and args.wise_alphas:
        result['heldout'] = {}
        for alpha in args.wise_alphas:
            wise(ema, pretrained_state, finetuned, alpha)
            probs, truth, doms = predict(ema, held_loader, device)
            metrics = challenge_score(truth, probs, doms)
            metrics.pop('domains')
            result['heldout'][str(alpha)] = metrics
            np.save(args.output_dir / f'heldout_probs_a{alpha}.npy', probs)
            print(f'held-out {held} alpha={alpha}: {json.dumps(metrics)}', flush=True)
        np.save(args.output_dir / 'heldout_labels.npy', truth)
    if args.save_alpha is not None:
        wise(ema, pretrained_state, finetuned, args.save_alpha)
        torch.save(export(ema.state_dict(), lora_scale), args.output_dir / 'final.pth')
    (args.output_dir / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    if held:
        prepare.print_summary(held, result['prepare'], result['total_seconds'])


if __name__ == '__main__':
    main()
