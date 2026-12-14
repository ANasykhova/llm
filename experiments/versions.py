"""Compare all six versions on a shared set of candidate scores."""

from argparse import ArgumentParser
from pathlib import Path

from gate import check_offers
from review import verify
from sklearn.model_selection import StratifiedKFold, train_test_split
from solve import (
    THRESHOLDS,
    add_scores,
    choose,
    decisions,
    evaluate,
    export,
    make_features,
    negotiate,
    read_rows,
    reconcile,
    refine,
    train_models,
    wording,
)

from .service_terms import adjust


def run(train, target):
    n = len(train)
    frame = make_features(train + target)
    mask = frame.chat < n
    add_scores(frame, mask)
    scores = train_models(frame, mask)
    candidates = frame.loc[~mask, ["chat", "raw", "label"]].copy()
    candidates["score"] = scores
    base = choose(target, candidates, n, THRESHOLDS)
    candidates["score"] = decisions(target, candidates, scores, n)
    v1 = choose(target, candidates, n, THRESHOLDS)
    v2 = refine(target, candidates, n, v1)
    v3 = reconcile(target, candidates, n, v2)
    v4 = wording(target, negotiate(target, candidates, n, v3))
    v5 = adjust(target, v2, v4, candidates, scores, n)
    # V6 builds on V4. The V5 experiment only changed Services.
    gate, local = check_offers(train + target, frame, n)
    v6, _ = verify(target, candidates, n, v4, v2, gate, scores, local)
    return dict(base=base, v1=v1, v2=v2, v3=v3, v4=v4, v5=v5, v6=v6)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Score on val (default)")
    mode.add_argument("--cv", action="store_true", help="Pool four outer folds on train")
    mode.add_argument("--holdout", action="store_true", help="Hold out 20 percent of train")
    mode.add_argument("--output-dir", type=Path, help="Fit on train+val, export v1.csv ... v6.csv")
    args = parser.parse_args()
    train = read_rows(args.data / "train.csv")
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
    if args.output_dir:
        val = read_rows(args.data / "val.csv")
        test = read_rows(args.data / "test.csv")
        for key, pred in run(train + val, test).items():
            if key != "base":
                export(args.output_dir / (key + ".csv"), test, pred)
        return
    if args.cv:
        folds = StratifiedKFold(4, shuffle=True, random_state=20263)
        tasks = (
            ([train[i] for i in fit], [train[i] for i in hold])
            for fit, hold in folds.split(train, strata)
        )
    elif args.holdout:
        groups = [(r["vertical"], r["target"] != "NONE") for r in train]
        tasks = [train_test_split(train, test_size=0.20, random_state=2026, stratify=groups)]
    else:
        tasks = [(train, read_rows(args.data / "val.csv"))]
    truth, predictions = [], {}
    for split, (fit, target) in enumerate(tasks, 1):
        print(f"Split {split}: {len(fit)} train, {len(target)} evaluation", flush=True)
        for key, pred in run(fit, target).items():
            predictions.setdefault(key, []).extend(pred)
        truth.extend(target)
    for name, pred in predictions.items():
        print(name)
        evaluate(truth, pred)


if __name__ == "__main__":
    main()
