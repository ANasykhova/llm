"""Embed candidate context with frozen RuBERT-tiny2."""

import time

import numpy as np
from features import clean, nearest
from prices import mentions


def docs(rows):
    for row in rows:
        messages = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
        for c in mentions(messages):
            text = messages[c.turn]["text"]
            left = clean(text[: c.start])[-85:]
            right = clean(text[c.end :])[:85]
            reply = nearest(messages, c.turn, 1, True)[:85]
            prev = nearest(messages, c.turn, -1, True)[-80:]
            yield (left + " [MASK] " + right + " [SEP] " + reply + " [SEP] " + prev).strip()


def embeddings(rows, directory):
    import torch
    from transformers import BertModel, BertTokenizerFast

    torch.set_num_threads(2)
    tok = BertTokenizerFast.from_pretrained(directory)
    model = BertModel.from_pretrained(directory, add_pooling_layer=False).eval()
    texts = list(docs(rows))
    ids = tok(
        texts,
        max_length=64,
        truncation=True,
        return_token_type_ids=False,
        return_attention_mask=False,
    )["input_ids"]
    print("encoded", len(ids), flush=True)
    ordered = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = np.empty((len(ordered), 312 * 6), dtype=np.float16)
    t = time.time()
    with torch.inference_mode():
        for j in range(0, len(ids), 80):
            ix = ordered[j : j + 80]
            x = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(ids[i]) for i in ix], batch_first=True
            )
            h = model(x, attention_mask=x.ne(0), output_hidden_states=True)
            a = h.last_hidden_state
            pos = x.eq(tok.mask_token_id).long().argmax(1)
            ix0 = torch.arange(len(ix))
            sep = x.eq(tok.sep_token_id).long().argmax(1)
            avg = (a * x.ne(0).unsqueeze(-1)).sum(dim=1) / x.ne(0).sum(dim=1, keepdim=True)
            out[ix] = torch.cat(
                [
                    a[ix0, pos],
                    a[ix0, (pos - 1).clamp(min=0)],
                    a[ix0, (pos + 1).clamp(max=a.shape[1] - 1)],
                    h.hidden_states[1][ix0, pos],
                    a[ix0, sep],
                    avg,
                ],
                dim=1,
            ).numpy()
            if j % 4000 == 0:
                print(j, time.time() - t, flush=True)
    return out
