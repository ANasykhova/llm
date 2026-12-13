"""Train candidate classifiers and write exact-span predictions."""

import csv
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from .features import extract


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["payload"] = json.loads(row["payload"])
    ids = {row["chat_id"] for row in rows}
    if not all(ids) or (path.name != "train.csv" and len(ids) != len(rows)):
        raise ValueError(f"Check IDs in {path}")
    return rows


def make_features(rows):
    return pd.DataFrame.from_records(
        record for i, row in enumerate(rows) for record in extract(row, i)
    )


def add_scores(frame, train_mask):
    groups = frame.loc[train_mask, "chat"].to_numpy()
    y = frame.loc[train_mask, "label"].to_numpy()
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=8).split(groups, y, groups))
    for column, sizes in [("local", (2, 5)), ("feedback", (3, 5)), ("dialog", (3, 5))]:
        print("Text model", column, flush=True)
        tfidf = TfidfVectorizer(
            analyzer="char",
            ngram_range=sizes,
            min_df=4,
            max_features=130000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        matrix = tfidf.fit_transform(frame.loc[train_mask, column])
        holdout = tfidf.transform(frame.loc[~train_mask, column])
        oof = np.zeros(len(y))
        predictions = np.zeros(holdout.shape[0])
        for fit, valid in folds:
            model = LinearSVC(C=2.0, dual=True, random_state=17, tol=0.002)
            model.fit(matrix[fit], y[fit])
            oof[valid] = model.decision_function(matrix[valid])
            predictions += model.decision_function(holdout) / len(folds)
        name = "score_" + column
        frame.loc[train_mask, name] = oof
        frame.loc[~train_mask, name] = predictions
        frame[name + "_gap"] = frame.groupby("chat")[name].transform("max") - frame[name]


def train_model(frame, train_mask, stack=True, seed=13):
    omit = ["chat", "raw", "label", "local", "dialog", "feedback"]
    if not stack:
        omit.extend(c for c in frame if c.startswith("score_"))
    x = frame.drop(columns=omit)
    model = CatBoostClassifier(
        iterations=520,
        learning_rate=0.075,
        depth=6,
        random_seed=seed,
        verbose=False,
        thread_count=2,
        allow_writing_files=False,
        l2_leaf_reg=3,
    )
    model.fit(x.loc[train_mask], frame.loc[train_mask, "label"])
    return model.predict_proba(x.loc[~train_mask])[:, 1]


def choose(rows, candidates, offset, thresholds):
    answers = ["NONE"] * len(rows)
    best = candidates.loc[candidates.groupby("chat")["score"].idxmax()]
    for candidate in best.itertuples():
        index = candidate.chat - offset
        if candidate.score >= thresholds[rows[index]["vertical"]]:
            answers[index] = candidate.raw
    return answers


def evaluate(rows, answers):
    results = []
    for vertical in sorted({r["vertical"] for r in rows}):
        pairs = [
            (r["target"], answer)
            for r, answer in zip(rows, answers, strict=True)
            if r["vertical"] == vertical
        ]
        p = sum(a != "NONE" for t, a in pairs)
        t = sum(t != "NONE" for t, a in pairs)
        c = sum(a == target != "NONE" for target, a in pairs)
        f1 = 2 * c / (p + t) if p + t else 0
        print(f"{vertical:10s} P={p:4d} T={t:4d} C={c:4d} F1={f1:.5f}")
        results.append(f1)
    print(f"macro-F1 {np.mean(results):.6f}", flush=True)
