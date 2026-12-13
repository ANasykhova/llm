"""Evaluate the frozen encoder, chat-level ranker and Services model on val or train folds."""

import argparse
from pathlib import Path

import numpy as np
from decision import decisions
from dialogue import reconcile
from refine import refine
from sklearn.model_selection import StratifiedKFold
from solve import (
    THRESHOLDS,
    add_scores,
    choose,
    evaluate,
    make_features,
    read_rows,
    train_models,
)

from .embed import embeddings
from .ranker import design, fit
from .services import compute


def shuffled_frame(train, val, frame):
    # Reuse the order of the four held-out train folds for neural minibatches.
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
    folds = StratifiedKFold(n_splits=4, random_state=20263, shuffle=True)
    order = [i for _, held in folds.split(train, strata) for i in held]
    order.extend(range(len(train), len(train) + len(val)))
    shuffled = frame.copy()
    shuffled["ix"] = shuffled.index
    shuffled["chat"] = np.argsort(order)[frame.chat.to_numpy()]
    shuffled["split"] = np.where(shuffled.chat < len(train), "fold", "val")
    return shuffled.sort_values("chat", kind="stable").reset_index(drop=True), [
        train[i] for i in order[: len(train)]
    ] + val


def neural_scores(x, frame, held, n):
    mask = frame.split.eq("fold").to_numpy()
    scores = []
    for seed in [105, 192]:
        print("Ranker seed", seed, flush=True)
        snapshots = []
        check = frame.loc[~mask, ["chat", "raw"]].copy()
        for epoch, output in enumerate(fit(frame, x, mask, seed=seed), 1):
            p = output[~mask]
            print("Epoch", epoch, "threshold 0.42")
            check["score"] = p
            evaluate(held, choose(held, check, n, dict.fromkeys(THRESHOLDS, 0.42)))
            if epoch >= 3:
                snapshots.append(p)
        scores.append(np.mean(snapshots, axis=0))
    return np.mean(scores, axis=0)


def stage(train, val, vectors, shuffled=False):
    n = len(train)
    frame = make_features(train + val)
    if shuffled:
        alt, rows = shuffled_frame(train, val, frame)
    else:
        alt, rows = frame.copy(), train + val
        alt["ix"] = alt.index
        alt["split"] = np.where(alt.chat < n, "fold", "val")
    service_ix, service_pred = compute(alt, rows)
    x = np.concatenate([vectors[alt.ix], design(alt)], axis=1)
    neural = neural_scores(x, alt, val, n)
    train_mask = frame.chat < n
    # In CV only the neural models use the ordering by fold.
    # The tree models are trained separately in the original train order.
    tab = frame.loc[~train_mask, ["chat", "raw"]].copy().reset_index(drop=True)
    tab["chat"] -= n
    assert tab.raw.tolist() == alt.loc[alt.split == "val", "raw"].tolist()
    tab["neural"] = neural
    pos = service_ix.to_numpy() - train_mask.sum()
    assert tab.iloc[pos].raw.tolist() == alt.loc[service_ix, "raw"].tolist()
    tab["specialist"] = np.nan
    tab.loc[pos, "specialist"] = service_pred
    return frame, tab


def tree_scores(frame, n):
    mask = frame.chat < n
    add_scores(frame, mask)
    return train_models(frame, mask)


def compare(args):
    import pandas as pd

    train = read_rows(args.data / "train.csv")
    if args.cv:
        strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
        folds = StratifiedKFold(n_splits=4, random_state=20263, shuffle=True)
        splits = list(folds.split(train, strata))
        held = [[train[i] for i in ids] for _, ids in splits]
        tables, val = [], []
        for k, (fit_ix, _) in enumerate(splits):
            print("Fold", k + 1, flush=True)
            fit_rows = [train[i] for i in fit_ix]
            ordered = sum([part for j, part in enumerate(held) if j != k], [])
            vectors = embeddings(ordered + held[k], args.model)
            _, tab = stage(ordered, held[k], vectors)
            frame = make_features(fit_rows + held[k])
            tab["tree"] = tree_scores(frame, len(fit_rows))
            tab["chat"] += len(val)
            val.extend(held[k])
            tables.append(tab)
        tab = pd.concat(tables, ignore_index=True)
    else:
        val = read_rows(args.data / "val.csv")
        vectors = embeddings(train + val, args.model)
        frame, tab = stage(train, val, vectors, shuffled=True)
        tab["tree"] = tree_scores(frame, len(train))
    report(val, tab)


def report(val, tab):
    test = tab[["chat", "raw"]].copy()
    n = 0
    tree, neural = tab.tree.to_numpy(), tab.neural.to_numpy()
    positions = tab.specialist.notna().to_numpy()
    service_pred = tab.specialist.to_numpy()[positions]
    serv = test.loc[positions].copy()
    serv["score"] = service_pred
    keep = [i for i, r in enumerate(val) if r["vertical"] == "Services"]
    for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        print("Services-only model, threshold", threshold)
        answers = choose(val, serv, n, {"Services": threshold})
        evaluate([val[i] for i in keep], [answers[i] for i in keep])
    options = [(a, 0.0) for a in (0.0, 0.05, 0.10, 0.15, 0.25, 0.5, 0.75, 1.0)]
    options.extend([(0.0, 0.3), (0.15, 0.25), (0.25, 0.5)])
    for alpha, beta in options:
        print("Neural weight", alpha, "Services weight", beta)
        combined = tree * (1 - alpha) + alpha * neural
        if beta:
            combined[positions] = (1 - beta) * combined[positions] + beta * service_pred
        if not beta and alpha in [0, 0.5, 1]:
            test["score"] = combined
            print("No rules, threshold 0.40")
            evaluate(val, choose(val, test, n, dict.fromkeys(THRESHOLDS, 0.40)))
        test["score"] = decisions(val, test, combined, n)
        first = choose(val, test, n, THRESHOLDS)
        second = refine(val, test, n, first)
        print("Version 2 rules")
        evaluate(val, second)
        print("Version 3 rules")
        evaluate(val, reconcile(val, test, n, second))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true", help="Use four train folds")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--model",
        default="cointegrated/rubert-tiny2",
        help="Hugging Face model name or local directory with model weights",
    )
    compare(parser.parse_args())
