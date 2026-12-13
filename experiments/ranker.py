"""Pool candidate representations and optimize a chat-level loss."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import binary_cross_entropy_with_logits


def design(f):
    col = [
        c
        for c in f.columns
        if not (
            c.startswith("score")
            or c
            in [
                "chat",
                "label",
                "ix",
                "raw",
                "local",
                "dialog",
                "feedback",
                "prior",
                "split",
                "vertical",
                "baseline",
            ]
        )
    ]
    return f[col].to_numpy(dtype=np.float32)


class ListModel(nn.Module):
    def __init__(self, numeric):
        super().__init__()
        self.txt = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(1872, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3)
        )
        self.num = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(numeric, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2)
        )
        self.mix = nn.Sequential(nn.Linear(224, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.2))
        self.score = nn.Sequential(nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x, chats, n):
        y = self.mix(torch.cat([self.txt(x[:, :1872]), self.num(x[:, 1872:])], dim=-1))
        pool = y.new_zeros(n, 96).scatter_reduce(
            0, chats[:, None].expand(-1, 96), y, "amax", include_self=False
        )
        return self.score(torch.cat([y, pool[chats]], 1)).view(-1)


def batches(ids, order):
    for start in range(0, len(order), 128):
        g = order[start : start + 128]
        ix = np.concatenate([ids[i] for i in g])
        yield ix, torch.tensor(np.repeat(np.arange(len(g)), [len(ids[i]) for i in g])), len(g)


def fit(f, x, train, seed=12, epochs=7):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z = torch.tensor(StandardScaler().fit(x[train]).transform(x), dtype=torch.float32).clip(-6, 6)
    y = torch.tensor(f.label.to_numpy(), dtype=torch.float32)
    ids = list(f.groupby("chat").indices.values())
    tr = [i for i, a in enumerate(ids) if train[a[0]]]
    va = [i for i, a in enumerate(ids) if not train[a[0]]]
    model = ListModel(x.shape[1] - 1872)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=0.0002)
    for epoch in range(epochs):
        model.train()
        rng.shuffle(tr)
        for ix, c, n in batches(ids, tr):
            optim.zero_grad(set_to_none=True)
            t = y[ix]
            p = model(z[ix], c, n)
            cnt = p.new_zeros(n).scatter_add(0, c, t)
            ps = p.exp()
            # The extra unit of mass represents abstention (NONE), with logit zero.
            mass = 1 + p.new_zeros(n).scatter_add(0, c, ps)
            numerator = (cnt == 0).float() + p.new_zeros(n).scatter_add(0, c, t * ps)
            loss = 0.7 * (
                mass.log() - numerator.log()
            ).mean() + 0.3 * binary_cross_entropy_with_logits(p, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            result = np.zeros(len(f))
            for ix, c, n in batches(ids, va):
                p = model(z[ix], c, n)
                ps = p.exp()
                mass = 1 + p.new_zeros(n).scatter_add(0, c, ps)
                result[ix] = (0.6 * ps / mass[c] + 0.4 * p.sigmoid()).numpy()
        yield result
