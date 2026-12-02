"""Utility comuni per i notebook di rilevazione (Day 2): campionamento fotogrammi e cache di feature CLIP."""

import random, numpy as np, cv2
from pathlib import Path
from dfl_config import SYNTH_DATA as SYNTH

REAL_DIRS = [SYNTH / "Celeb_Celeb-real", SYNTH / "Celeb_YouTube-real"]
FAKE_DIR = SYNTH / "SynthForensics" / "videos" / "canonical"


def video_list(n_real=80, n_per_gen=40, seed=0, skip=()):
    """Elenco (path, label, generatore). Le prime n_per_gen'-esime dopo shuffle: nessuna sovrapposizione con il dataset del corso (usa 'skip')."""
    rng = random.Random(seed)
    out = []
    reals = sorted(p for d in REAL_DIRS for p in d.glob("*.mp4"))
    rng.shuffle(reals)
    out += [(p, 0, "real") for p in reals if p.name not in skip][:n_real]
    for g in sorted(d.name for d in FAKE_DIR.iterdir() if d.is_dir()):
        v = sorted((FAKE_DIR / g).glob("*.mp4"))
        rng.shuffle(v)
        out += [(p, 1, g) for p in v[:n_per_gen]]
    return out


def frames(path, k=3, size=224):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    res = []
    for i in range(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 1) / (k + 1) * n))
        ok, im = cap.read()
        if not ok:
            continue
        h, w = im.shape[:2]
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        res.append(
            cv2.cvtColor(
                cv2.resize(im[y : y + s, x : x + s], (size, size), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
        )
    return res


def clip_features(items, k=3, batch=64, model="ViT-L-14", pretrained="openai", cache=None):
    """items: lista da video_list. Restituisce X (N,d), y, gen, vid (indice video). Cache in .npz."""
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"], z["g"], z["v"]
    import torch, open_clip

    m, _, pre = open_clip.create_model_and_transforms(model, pretrained=pretrained)
    m = m.cuda().eval().half()
    X, y, g, v, buf = [], [], [], [], []
    from PIL import Image

    def flush():
        if buf:
            t = torch.stack([pre(Image.fromarray(a)) for a in buf]).cuda().half()
            with torch.no_grad():
                f = m.encode_image(t)
                f = f / f.norm(dim=-1, keepdim=True)
            X.append(f.float().cpu().numpy())
            buf.clear()

    for vi, (p, lab, gen) in enumerate(items):
        for a in frames(p, k):
            buf.append(a)
            y.append(lab)
            g.append(gen)
            v.append(vi)
            if len(buf) == batch:
                flush()
    flush()
    X = np.concatenate(X)
    y, g, v = np.array(y), np.array(g), np.array(v)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, y=y, g=g, v=v)
    return X, y, g, v


_CLIP = {}


def embed_arrays(arrs, model="ViT-L-14", pretrained="openai", batch=64):
    """Embedding CLIP normalizzato di una lista di immagini RGB uint8."""
    import torch, open_clip
    from PIL import Image

    if model not in _CLIP:
        m, _, pre = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        _CLIP[model] = (m.cuda().eval().half(), pre)
    m, pre = _CLIP[model]
    out = []
    for i in range(0, len(arrs), batch):
        t = torch.stack([pre(Image.fromarray(a)) for a in arrs[i : i + batch]]).cuda().half()
        with torch.no_grad():
            f = m.encode_image(t)
            out.append((f / f.norm(dim=-1, keepdim=True)).float().cpu().numpy())
    return np.concatenate(out)


def load_frames(items, k=3, size=224):
    IM = []
    for p, lab, gen in items:
        IM += frames(p, k, size)
    return np.array(IM)


def train_resnet(IM, y, idx, epochs=4, seed=0, arch="resnet18"):
    """Fine-tuning rapido di una CNN (pesi ImageNet) come detector reale/sintetico. Restituisce (net, mean, std)."""
    import torch, timm, torch.nn as nn

    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    net = timm.create_model(arch, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    Y = torch.tensor(y, dtype=torch.float32).cuda()
    for ep in range(epochs):
        net.train()
        perm = rs.permutation(idx)
        for i in range(0, len(perm), 32):
            bi = perm[i : i + 32]
            x = (torch.from_numpy(IM[bi]).permute(0, 3, 1, 2).float().cuda() / 255 - mean) / std
            if rs.rand() < 0.5:
                x = x.flip(3)
            loss = nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), Y[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, std


def boot_ci(y, s, fn, n=1000, seed=0):
    """Intervallo di confidenza bootstrap al 95% di una metrica fn(y, s) (ricampionando gli esempi)."""
    rs = np.random.RandomState(seed)
    v = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        v.append(fn(y[i], s[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def video_frames(path, idx=(15, 30, 45, 60, 75, 90), size=224):
    cap = cv2.VideoCapture(str(path))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            out.append(
                cv2.cvtColor(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            )
    return out
