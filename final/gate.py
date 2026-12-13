"""Independent offer detection at the conversation level, with a second view per span."""

import re

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from features import clean, nearest, normalized
from prices import mentions
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

EXCLUDE = {"chat", "raw", "label", "local", "dialog", "feedback"}


def render(rows, indices):
    """The short view always contains the candidate, even in a long conversation."""
    windows, dialogs = [], []
    for i in indices:
        row = rows[i]
        turns = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
        buyer = [m["clean"] for m in turns if not m["side"]]
        owner = [m["clean"] for m in turns if m["side"]]
        dialogs.append(
            normalized(row["vertical"] + " " + " / ".join(buyer) + " < " + " / ".join(owner))
        )
        for c in mentions(turns):
            k = c.turn
            s = turns[k]["text"]
            a = clean(s[: c.start])[-85:]
            b = clean(s[c.end :])[:85]
            prev, reply = nearest(turns, k, -1, True)[-100:], nearest(turns, k, 1, True)[:100]
            below = nearest(turns, k, 1, False)[:65]
            above = nearest(turns, k, -1, False)[-65:]
            tag = re.sub(r"\d+", "0", clean(c.raw))
            windows.append(normalized(f"{above} / {prev} < {a} [{tag}] {b} > {reply} / {below}"))
    return windows, dialogs


def sparse_block(texts, n):
    tf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=85000,
        min_df=4,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return tf.fit(texts[:n]).transform(texts)


def scaled(table, count):
    values = table.to_numpy(dtype=np.float32)
    x = StandardScaler().fit(values[:count]).transform(values)
    return csr_matrix(np.clip(x, -4.0, 4.0) * 0.065)


def crossfit(matrix, y, groups, n):
    folds = GroupKFold(n_splits=4, shuffle=True, random_state=617)
    p = np.zeros(matrix.shape[0])
    for tr, va in folds.split(matrix[:n], y, groups):
        lr = LogisticRegression(solver="liblinear", C=5, max_iter=350, random_state=61)
        lr.fit(matrix[tr], y[tr])
        p[va] = lr.predict_proba(matrix[va])[:, 1]
        p[n:] += lr.predict_proba(matrix[n:])[:, 1] / folds.n_splits
    return p


def check_offers(rows, frame, offset):
    """Use a separate target for offer presence, including unextractable positives."""
    chats = frame.chat.to_numpy()
    keys = np.unique(chats)
    n = np.searchsorted(chats, offset)
    m = np.searchsorted(keys, offset)
    y = np.array([rows[i]["target"] != "NONE" for i in keys[:m]], dtype=int)
    short, full = render(rows, keys)
    numeric = frame.drop(columns=list(EXCLUDE)).copy()
    without_svm = numeric[[k for k in numeric if not k.startswith("score_")]]
    # Each candidate gets a probability from a model that did not see its chat's labels.
    x = hstack([sparse_block(short, n), scaled(without_svm, n)], format="csr")
    span = crossfit(x, frame.label.to_numpy()[:n], chats[:n], n)
    del x
    # Pool evidence over competing amounts. Per-chat features have no target-derived flags.
    focus = numeric.assign(span=span)
    grouped = focus.groupby(chats, sort=True)
    top = focus.loc[grouped.span.idxmax()].reset_index(drop=True)
    cols = [c for c in focus if c.startswith("cue_") or c.startswith("score_")]
    cols += [
        "digits",
        "value",
        "has_money",
        "has_scale",
        "question",
        "only",
        "range_end",
        "reply_refusal",
        "previous_request",
        "l_hard_limit",
        "around_budget",
    ]
    high = grouped[cols].max().reset_index(drop=True).add_prefix("any_")
    table = pd.concat([top, high], axis=1)
    table["support"] = grouped.span.sum().to_numpy() - top.span
    table["mean"] = grouped.span.mean().to_numpy()
    table["repeated"] = frame.raw.groupby(chats).nunique().to_numpy()
    # Independently score the dialogue from both speakers' text.
    chat_x = sparse_block(full, m)
    table["conversation"] = crossfit(chat_x, y, keys[:m], m)
    clf = CatBoostClassifier(
        iterations=390,
        learning_rate=0.061,
        depth=5,
        random_seed=616,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    clf.fit(table.iloc[:m], y)
    gate = clf.predict_proba(table.iloc[m:])[:, 1]
    result = np.zeros(len(rows) - offset)
    result[keys[m:] - offset] = gate
    return result, span[n:]
