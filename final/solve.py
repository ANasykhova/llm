"""Train candidate classifiers and write exact-span predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from checks import compare_uncertainty
from decision import decisions
from dialogue import reconcile
from features import extract
from gate import check_offers
from lightgbm import LGBMClassifier
from negotiation import negotiate
from refine import refine
from review import verify
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC
from wording import wording

THRESHOLDS = {"Goods": 0.50, "Realty": 0.35, "Services": 0.35, "Transport": 0.30}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["payload"] = json.loads(row["payload"])
    ids = {row["chat_id"] for row in rows}
    if not all(ids) or (path.name != "train.csv" and len(ids) != len(rows)):
        raise ValueError(f"Check IDs in {path}")
    if path.name == "train.csv":
        # Keep one copy of consistent repeats and discard conflicting labels.
        targets = {}
        for row in rows:
            targets.setdefault(row["chat_id"], set()).add(row["target"])
        unique = {row["chat_id"]: row for row in rows}
        return [r for key, r in unique.items() if len(targets[key]) == 1]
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


def train_models(frame, train_mask):
    omit = ["chat", "raw", "label", "local", "dialog", "feedback"]
    x = frame.drop(columns=omit)
    y = frame.loc[train_mask, "label"]
    models = [
        CatBoostClassifier(
            iterations=520,
            learning_rate=0.075,
            depth=6,
            random_seed=13,
            verbose=False,
            thread_count=2,
            allow_writing_files=False,
        ),
        CatBoostClassifier(
            iterations=700,
            learning_rate=0.055,
            depth=5,
            random_seed=42,
            verbose=False,
            thread_count=2,
            allow_writing_files=False,
        ),
        LGBMClassifier(
            n_estimators=290,
            learning_rate=0.045,
            num_leaves=22,
            colsample_bytree=0.7,
            reg_lambda=2,
            min_child_samples=15,
            n_jobs=2,
            verbosity=-1,
            random_state=0,
        ),
        ExtraTreesClassifier(n_estimators=250, n_jobs=2, random_state=42, min_samples_leaf=2),
    ]
    predictions = []
    for model in models:
        print("Fitting", type(model).__name__, flush=True)
        model.fit(x.loc[train_mask], y)
        predictions.append(model.predict_proba(x.loc[~train_mask])[:, 1])
    return np.mean(predictions, axis=0)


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


def predict(train, target, validate=False, compare=False):
    frame = make_features(train + target)
    train_mask = frame.chat < len(train)
    add_scores(frame, train_mask)
    scores = train_models(frame, train_mask)
    candidates = frame.loc[~train_mask, ["chat", "raw", "label"]].copy()
    candidates["score"] = scores
    if validate:
        total = sum(row["target"] != "NONE" for row in target)
        covered = candidates.loc[candidates.label == 1, "chat"].nunique()
        print(f"Coverage {covered}/{total}")
        print("Before context and amount rules")
        evaluate(target, choose(target, candidates, len(train), THRESHOLDS))
    candidates["score"] = decisions(target, candidates, scores, len(train))
    baseline = choose(target, candidates, len(train), THRESHOLDS)
    previous = refine(target, candidates, len(train), baseline)
    v3 = reconcile(target, candidates, len(train), previous)
    roles = negotiate(target, candidates, len(train), v3)
    v4 = wording(target, roles)
    print("Checking offers at dialogue and candidate levels", flush=True)
    gate, local = check_offers(train + target, frame, len(train))
    answers, reasons = verify(target, candidates, len(train), v4, previous, gate, scores, local)
    print(f"V4 to V6: {sum(reason != 'keep' for reason in reasons)} changes", flush=True)
    if compare:
        return v4, answers
    if validate:
        print("Version 4")
        evaluate(target, v4)
        print("Version 6")
        evaluate(target, answers)
        compare_uncertainty(target, v4, answers)
    return answers


def cross_validate(rows):
    """Compare the two decision policies with identical outer folds."""
    strata = [row["vertical"] + str(row["target"] != "NONE") for row in rows]
    folds = StratifiedKFold(n_splits=4, random_state=20263, shuffle=True)
    truth, old, new = [], [], []
    for k, (fit, valid) in enumerate(folds.split(rows, strata), 1):
        train = [rows[i] for i in fit]
        target = [rows[i] for i in valid]
        previous, current = predict(train, target, compare=True)
        print(f"Fold {k}, version 4")
        evaluate(target, previous)
        print(f"Fold {k}, version 6")
        evaluate(target, current)
        truth.extend(target)
        old.extend(previous)
        new.extend(current)
    print("Pooled out-of-fold predictions, version 4")
    evaluate(truth, old)
    print("Pooled out-of-fold predictions, version 6")
    evaluate(truth, new)
    compare_uncertainty(truth, old, new)


def export(path, rows, answers):
    header = ["chat_id", "target_price"]
    records = []
    for row, answer in zip(rows, answers, strict=True):
        if not answer or answer != answer.strip():
            raise ValueError(f"Empty or untrimmed answer for {row['chat_id']}")
        if answer != "NONE" and not any(
            answer in message["text"] for message in row["payload"] if not message["side"]
        ):
            raise ValueError(f"Unmatched answer in {row['chat_id']}")
        records.append([row["chat_id"], answer])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)
    with tmp.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != header or list(reader) != records:
            raise ValueError("CSV round-trip failed")
    tmp.replace(path)
    print(f"Wrote {len(answers)} rows, {sum(x != 'NONE' for x in answers)} prices to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Evaluate on val.csv")
    mode.add_argument(
        "--holdout", action="store_true", help="Evaluate on a 20 percent split of train.csv"
    )
    mode.add_argument(
        "--cv",
        action="store_true",
        help="Compare versions using four stratified folds on train.csv",
    )
    args = parser.parse_args()
    train = read_rows(args.data / "train.csv")
    if args.cv:
        cross_validate(train)
        return
    if args.holdout:
        strata = [(row["vertical"], row["target"] != "NONE") for row in train]
        fit, holdout = train_test_split(train, test_size=0.20, random_state=2026, stratify=strata)
        predict(fit, holdout, validate=True)
        return
    val = read_rows(args.data / "val.csv")
    if args.validate:
        predict(train, val, validate=True)
        return
    test = read_rows(args.data / "test.csv")
    if len(test) != 3349:
        raise ValueError(f"Expected 3349 test chats, got {len(test)}")
    answers = predict(train + val, test)
    export(args.output, test, answers)


if __name__ == "__main__":
    main()
