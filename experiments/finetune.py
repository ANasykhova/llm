"""Fine-tune a context classifier on top of RuBERT-tiny2."""

import re
import time

import numpy as np
from features import clean, nearest
from prices import mentions


def snippets(rows):
    names = {
        "Goods": "товар",
        "Transport": "автомобиль",
        "Services": "услуга",
        "Realty": "недвижимость",
    }
    for row in rows:
        msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
        for c in mentions(msgs):
            t = c.turn
            s = msgs[t]["text"]
            a = clean(s[: c.start])[-66:]
            b = clean(s[c.end :])[:66]
            v = names[row["vertical"]]
            prior = nearest(msgs, t, -1, True)[-66:]
            reply = nearest(msgs, t, 1, True)[:66]
            earlier = nearest(msgs, t, -1, False)[-48:]
            later = nearest(msgs, t, 1, False)[:48]
            label = int(c.raw == row.get("target"))
            text = f"{v} : {a} [MASK] {clean(c.raw)} {b}"
            text += f" [SEP] {prior} [SEP] {reply} [SEP] {earlier} [SEP] {later}"
            yield re.sub(" +", " ", text), label


def run(rows, train_n, directory, epochs=3, seed=276):
    import torch
    from transformers import BertModel, BertTokenizerFast

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = BertTokenizerFast.from_pretrained(directory)
    enc = BertModel.from_pretrained(directory, add_pooling_layer=False)
    enc.embeddings.requires_grad_(False)
    head = torch.nn.Sequential(
        torch.nn.LayerNorm(624), torch.nn.Dropout(0.18), torch.nn.Linear(624, 1)
    )
    optim = torch.optim.AdamW(
        [
            {"params": enc.encoder.parameters(), "lr": 5e-5},
            {"params": head.parameters(), "lr": 6e-4},
        ],
        weight_decay=0.012,
    )
    texts, ys = zip(*snippets(rows))
    count = sum(len(mentions(r["payload"])) for r in rows[:train_n])
    y = torch.tensor(ys, dtype=torch.float)
    seq = tok(
        list(texts),
        max_length=84,
        truncation=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    size = np.array(list(map(len, seq)))
    ids = [torch.tensor(s) for s in seq]

    def forward(ix):
        x = torch.nn.utils.rnn.pad_sequence([ids[i] for i in ix], batch_first=True)
        a = enc(x, attention_mask=x.ne(0)).last_hidden_state
        pos = x.eq(tok.mask_token_id).long().argmax(1)
        return head(torch.cat([a[:, 0], a[torch.arange(len(ix)), pos]], 1)).flatten()

    def batches(order):
        bucket = []
        n = 0
        for i in order:
            if bucket and (len(bucket) >= 60 or (1 + len(bucket)) * max(n, size[i]) > 2180):
                yield bucket
                bucket = []
                n = 0
            bucket.append(i)
            n = max(n, size[i])
        if bucket:
            yield bucket

    tests = list(batches(np.arange(count, len(ids))[np.argsort(size[count:])]))
    learning = list(batches(np.argsort(size[:count], kind="stable")))
    steps = len(learning) * epochs

    def rate(n):
        return min(1, (n + 1) / max(1, 0.08 * steps)) * max(0.12, 1 - n / steps)

    sched = torch.optim.lr_scheduler.LambdaLR(optim, rate)
    start = time.monotonic()
    print("spans", len(ids), "train", count, "batches", len(learning), flush=True)
    for epoch in range(epochs):
        enc.train()
        head.train()
        loss_sum = 0
        for j, g in enumerate(rng.permutation(len(learning))):
            ix = learning[g]
            optim.zero_grad(set_to_none=True)
            out = forward(ix)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            optim.step()
            sched.step()
            loss_sum += loss.item() * len(ix)
            if j % 150 == 0:
                print("training", epoch, j, round(time.monotonic() - start, 1), flush=True)
        enc.eval()
        head.eval()
        pred = np.zeros(len(ids))
        with torch.inference_mode():
            for ix in tests:
                pred[ix] = torch.sigmoid(forward(ix)).numpy()
        print(
            "epoch",
            epoch + 1,
            "loss",
            round(loss_sum / count, 4),
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
        yield pred[count:]
