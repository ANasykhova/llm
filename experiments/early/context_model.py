"""Fine-tune a small Russian BERT using a marker at each potential answer."""

import random
import time

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

from .features import clean, nearest
from .prices import mentions

TOPIC = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Services": "услуги",
    "Realty": "недвижимость",
}


def contexts(rows):
    for row in rows:
        messages = [dict(msg, clean=clean(msg["text"])) for msg in row["payload"]]
        for c in mentions(messages):
            text = messages[c.turn]["text"]
            left = clean(text[: c.start])[-85:]
            right = clean(text[c.end :])[:85]
            prev = nearest(messages, c.turn, -1, True)[-65:]
            reply = nearest(messages, c.turn, 1, True)[:65]
            earlier = nearest(messages, c.turn, -1, False)[-50:]
            later = nearest(messages, c.turn, 1, False)[:50]
            yield (
                f"{TOPIC[row['vertical']]} [SEP] {left} [MASK] {clean(c.raw)} [MASK] {right}"
                f" [SEP] ответ {reply} [SEP] ранее {prev} [SEP] {earlier} [SEP] {later}"
            )


def encode(rows, tokenizer):
    batch = tokenizer(
        list(contexts(rows)),
        truncation=True,
        max_length=56,
        return_token_type_ids=False,
        return_attention_mask=False,
    )
    return [torch.tensor(item) for item in batch["input_ids"]]


class Classifier(nn.Module):
    def __init__(self, path, marker):
        super().__init__()
        self.bert = BertModel.from_pretrained(path, add_pooling_layer=False)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.marker = marker
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(312, 1))

    def forward(self, tokens):
        states = self.bert(tokens, attention_mask=tokens.ne(0)).last_hidden_state
        positions = (tokens == self.marker).long().argmax(1)
        return self.classifier(states[torch.arange(len(tokens)), positions]).flatten()


def batches(encoded, order, size=48):
    for i in range(0, len(order), size):
        indices = order[i : i + size]
        tokens = nn.utils.rnn.pad_sequence([encoded[j] for j in indices], batch_first=True)
        yield indices, tokens


def fit_context(train, target, labels, path, epochs=3, seed=133):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = BertTokenizerFast.from_pretrained(path)
    encoded = encode(train, tokenizer)
    unseen = encode(target, tokenizer)
    model = Classifier(path, tokenizer.mask_token_id)
    labels = torch.tensor(labels, dtype=torch.float)
    assert len(labels) == len(encoded)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": 0.00009},
            {"params": model.classifier.parameters(), "lr": 0.001},
        ]
    )
    steps = ((len(labels) + 47) // 48) * epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / 50, (steps - step) / (steps - 50))
    )
    order = list(range(len(encoded)))
    test_order = sorted(range(len(unseen)), key=lambda j: len(unseen[j]))
    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        rng.shuffle(order)
        order.sort(key=lambda j: len(encoded[j]) // 8)
        chunks = [order[i : i + 48] for i in range(0, len(order), 48)]
        rng.shuffle(chunks)
        for step, indices in enumerate(chunks):
            tokens = nn.utils.rnn.pad_sequence([encoded[j] for j in indices], batch_first=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % 150 == 0:
                print(
                    f"epoch {epoch + 1}, batch {step}, elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        model.eval()
        scores = np.zeros(len(unseen))
        with torch.no_grad():
            for indices, tokens in batches(unseen, test_order):
                scores[indices] = torch.sigmoid(model(tokens)).numpy()
        yield scores
