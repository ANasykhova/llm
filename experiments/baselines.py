"""Early validation runs, with one optional marked-context BERT model."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import solve
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier

from .early import solve as early


def prepare(module, directory):
    train, val, test = [
        module.read_rows(directory / (split + ".csv")) for split in ("train", "val", "test")
    ]
    frame = module.make_features(train + val + test)
    mask = frame.chat < len(train)
    out = frame.loc[~mask, ["chat", "raw"]].copy()

    def report(name, scores, threshold):
        out["score"] = scores
        candidates = out.loc[out.chat < len(train) + len(val)]
        limits = dict.fromkeys(solve.THRESHOLDS, threshold)
        answers = solve.choose(val, candidates, len(train), limits)
        print(name, "threshold", threshold)
        solve.evaluate(val, answers)

    label = "initial" if module == early else "updated"
    report(label + " CatBoost", early.train_model(frame, mask, False), 0.45)
    module.add_scores(frame, mask)
    stack = early.train_model(frame, mask)
    report(label + " CatBoost + text", stack, 0.45)
    return train, val + test, frame, mask, stack, report


def blend(frame, mask, stack, report):
    x = frame.drop(columns=["raw", "chat", "local", "dialog", "feedback", "label"])
    models = [
        (
            "cat5",
            CatBoostClassifier(
                iterations=700,
                learning_rate=0.055,
                depth=5,
                random_seed=42,
                verbose=False,
                thread_count=2,
                allow_writing_files=False,
            ),
        ),
        (
            "cat8",
            CatBoostClassifier(
                iterations=430,
                learning_rate=0.08,
                depth=8,
                random_seed=133,
                verbose=False,
                thread_count=2,
                allow_writing_files=False,
            ),
        ),
        (
            "lightgbm",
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
        ),
        (
            "trees",
            ExtraTreesClassifier(n_estimators=250, n_jobs=2, random_state=42, min_samples_leaf=2),
        ),
    ]
    outputs = {"cat6": stack}
    report("cat6", stack, 0.38)
    for name, model in models:
        model.fit(x.loc[mask], frame.loc[mask, "label"])
        p = model.predict_proba(x.loc[~mask])[:, 1]
        outputs[name] = p
        report(name, p, 0.38)
        report(" + ".join(outputs), np.mean(list(outputs.values()), axis=0), 0.38)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--early-bert", action="store_true", help="Run the neural comparison too")
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    args = parser.parse_args()
    train, target, frame, mask, stack, report = prepare(early, args.data)
    if args.early_bert:
        from .early.context_model import fit_context

        labels = frame.loc[mask, "label"].to_numpy()
        for epoch, p in enumerate(fit_context(train, target, labels, args.model), 1):
            report(f"RuBERT epoch {epoch}", p, 0.40)
            report(f"RuBERT epoch {epoch} + stack", (p + stack) / 2, 0.40)
    _, _, frame, mask, stack, report = prepare(solve, args.data)
    blend(frame, mask, stack, report)


if __name__ == "__main__":
    main()
