"""Evaluate the trained encoder as an alternative to the version 4 ensemble."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from solve import add_scores, evaluate, make_features, read_rows, train_models

from .compare4 import policy
from .finetune import run


def report(rows, frame, base, neural):
    for w in [0, 0.15, 0.40, 1]:
        score = (1 - w) * base + w * neural
        prediction = policy(rows, frame, score, True)["v4"]
        print("neural weight", w)
        evaluate(rows, prediction)


def main():
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    args = parser.parse_args()
    train, val, test = [read_rows(args.data / (s + ".csv")) for s in ("train", "val", "test")]
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
    folds = StratifiedKFold(n_splits=4, random_state=20263, shuffle=True)
    split = list(folds.split(train, strata))
    held = [[train[i] for i in ids] for _, ids in split]
    fit = held[1] + held[2] + held[3]
    # The first fold, validation and test are inference-only for the encoder.
    # Training data go first. The three arrays are aligned by candidate order.
    ranks = np.mean(list(run(fit + held[0] + val + test, len(fit), args.model)), axis=0)
    offset = 0
    for name, part, rows in [
        ("First held fold", [train[i] for i in split[0][0]], held[0]),
        ("Validation", train, val),
    ]:
        print(name)
        frame = make_features(part + rows)
        mask = frame.chat < len(part)
        add_scores(frame, mask)
        base = train_models(frame, mask)
        tab = frame.loc[~mask, ["chat", "raw"]].copy()
        tab["chat"] -= len(part)
        report(rows, tab, base, ranks[offset : offset + len(tab)])
        offset += len(tab)


if __name__ == "__main__":
    main()
