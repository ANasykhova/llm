"""Independent candidate scores for retrieval, label reweighting and pair ranking."""

import re

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold


def template(text):
    text = re.sub(r"\b(?:здравствуй\w*|добрый день|доброе утро|привет|добрый вечер)\b", " ", text)
    return re.sub(r"[^а-яa-z0-9#?!]+", " ", text).strip()


def nearest_examples(f, mask):
    """Vote among the most similar labelled proposals in the same vertical."""
    mask = np.asarray(mask)
    out = np.zeros(np.sum(~mask))
    confidence = np.zeros_like(out)
    for v in ("Transport", "Goods", "Services", "Realty"):
        train = f.loc[mask & f[v].eq(1)]
        test = f.loc[~mask & f[v].eq(1)]
        ix = np.flatnonzero(f.loc[~mask, v].to_numpy())
        cols = []
        for col, w in [("local", 0.56), ("feedback", 0.18), ("dialog", 0.26)]:
            tf = TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_df=0.45,
                sublinear_tf=True,
                dtype=np.float32,
            )
            terms = (train[col].map(template) + " ").map(lambda x: "^" + x + "$")
            a = tf.fit_transform(terms)
            b = tf.transform(("^" + test[col].map(template) + " $"))
            cols.append((a * w**0.5, b * w**0.5))
        corpus = hstack([m[0] for m in cols], format="csr").T.tocsr()
        queries = hstack([m[1] for m in cols], format="csr")
        labels = train.label.to_numpy()
        for start in range(0, len(ix), 128):
            dest = ix[start : start + 128]
            sim = (queries[start : start + 128] @ corpus).toarray()
            top = np.argpartition(-sim, 8, axis=1)[:, :8]
            weights = np.take_along_axis(sim, top, axis=1)
            confidence[dest] = weights.max(axis=1)
            weights = weights**5
            out[dest] = ((weights * labels[top]).sum(axis=1) + 0.0001) / (
                weights.sum(axis=1) + 0.0002
            )
    return out, confidence


def tree(n, seed):
    return CatBoostClassifier(
        iterations=n,
        depth=6,
        learning_rate=0.085,
        verbose=False,
        random_seed=seed,
        thread_count=2,
        allow_writing_files=False,
    )


def numeric(f):
    drop = ["chat", "label", "local", "feedback", "dialog", "raw"]
    return f.drop(columns=drop).astype("float32")


def reweight(f, mask):
    """Downweight training annotations contradicted by out-of-fold predictions."""
    x = numeric(f)
    xt = x.loc[mask]
    y = f.loc[mask, "label"].to_numpy()
    xf = xt.loc[:, ~xt.columns.str.startswith("score_")]
    pred = np.zeros(len(y))
    folds = GroupKFold(3, shuffle=True, random_state=28)
    for train, valid in folds.split(xf, y, f.loc[mask, "chat"]):
        model = tree(190, 76).fit(xf.iloc[train], y[train])
        pred[valid] = model.predict_proba(xf.iloc[valid])[:, 1]
    agreement = np.where(y, pred, 1 - pred)
    weights = 0.15 + 0.85 * np.minimum(1.0, agreement / 0.62)
    return tree(465, 59).fit(xt, y, sample_weight=weights).predict_proba(x.loc[~mask])[:, 1]


def pair_indices(f, train):
    """-1 is the abstention option. Only compare different strings in a chat."""
    label = f.label.to_numpy() if train else None
    raw = f.raw.to_numpy()
    left = []
    right = []
    for group in f.groupby("chat", sort=False).indices.values():
        members = list(group)
        if train:
            pos = [i for i in members if label[i]] or [-1]
            neg = [i for i in members if not label[i]]
            if pos[0] != -1:
                neg.append(-1)
            for i in pos:
                for j in neg:
                    left.append(i)
                    right.append(j)
        else:
            for k, i in enumerate(members):
                left.append(i)
                right.append(-1)
                for j in members[k + 1 :]:
                    if raw[i] != raw[j]:
                        left.append(i)
                        right.append(j)
    return np.array(left), np.array(right)


def pair_matrix(f, i, j):
    columns = [
        "value",
        "number",
        "order",
        "turn",
        "has_money",
        "has_scale",
        "cue_budget",
        "cue_closing",
        "cue_quote",
        "cue_extra",
        "cue_other_price",
        "cue_direct_bid",
        "cue_ceiling",
        "score_local",
        "score_dialog",
        "score_feedback",
    ]
    x = numeric(f)
    z = np.vstack([x.to_numpy(), np.zeros((1, x.shape[1]), np.float32)])
    partial = z[:, x.columns.get_indexer(columns)]
    delta = partial[i] - partial[j]
    # Implicit thousands often disappear in the next message.
    d = delta[:, 0]
    ratio = d - np.round(d / np.log(1000)) * np.log(1000)
    return np.column_stack([z[i], z[j], delta, ratio, i == -1, j == -1]).astype("float32")


def pairwise(f, mask):
    train = f.loc[mask]
    valid = f.loc[~mask]
    i, j = pair_indices(train, True)
    y = np.r_[np.ones(len(i)), np.zeros(len(i))]
    model = tree(390, 73).fit(pair_matrix(train, np.r_[i, j], np.r_[j, i]), y)
    i, j = pair_indices(valid, False)
    scores = model.predict(
        pair_matrix(valid, np.r_[i, j], np.r_[j, i]), prediction_type="RawFormulaVal"
    )
    # Average both presentations. Retain the hardest competitor for each candidate.
    p = expit((scores[: len(i)] - scores[len(i) :]) / 2)
    win = np.ones(len(valid))
    np.minimum.at(win, i, p)
    np.minimum.at(win, j[j != -1], 1 - p[j != -1])
    return win
