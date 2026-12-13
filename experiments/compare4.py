"""Evaluate alternate estimators with shared context logic."""

from argparse import ArgumentParser
from pathlib import Path

from decision import decisions
from dialogue import reconcile
from negotiation import negotiate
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
from wording import wording

from .alternatives import nearest_examples, pairwise, reweight
from .votes import variants


def compare(train, target, frame=None, base=None):
    if frame is None:
        frame = make_features(train + target)
    mask = frame.chat < len(train)
    print("Retrieval", flush=True)
    near, sim = nearest_examples(frame, mask)
    add_scores(frame, mask)
    if base is None:
        base = train_models(frame, mask)
    print("Reweighting", flush=True)
    clean = reweight(frame, mask)
    print("Pairwise", flush=True)
    pairs = pairwise(frame, mask)
    return dict(base=base, near=near, sim=sim, clean=clean, pairs=pairs)


def models(probs):
    x = probs["base"]
    alpha = 0.65 * probs["sim"] ** 1.5
    return {
        "v3": x,
        "retrieval": x * (1 - alpha) + probs["near"] * alpha,
        "reweight": 0.4 * x + 0.6 * probs["clean"],
        "pairs": 0.5 * x + 0.5 * probs["pairs"],
    }


def policy(rows, f, prob, all_stages=False):
    f = f[["chat", "raw"]].copy()
    f["score"] = decisions(rows, f, prob, 0)
    first = choose(rows, f, 0, THRESHOLDS)
    second = refine(rows, f, 0, first)
    v3 = reconcile(rows, f, 0, second)
    if not all_stages:
        return v3
    roles = negotiate(rows, f, 0, v3)
    return {"v3": v3, "wording": wording(rows, v3), "roles": roles, "v4": wording(rows, roles)}


def main():
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cv", action="store_true")
    parser.add_argument(
        "--gates", action="store_true", help="Compare Services votes and rejection thresholds"
    )
    args = parser.parse_args()
    train = read_rows(args.data / "train.csv")
    if args.cv:
        folds = StratifiedKFold(4, shuffle=True, random_state=20263)
        labels = [r["vertical"] + str(r["target"] != "NONE") for r in train]
        tasks = [
            ([train[i] for i in fit], [train[i] for i in hold])
            for fit, hold in folds.split(train, labels)
        ]
    else:
        tasks = [(train, read_rows(args.data / "val.csv"))]
    truth = []
    out = {}
    for fit, held in tasks:
        frame = make_features(fit + held)
        probs = compare(fit, held, frame)
        tab = frame.loc[frame.chat >= len(fit), ["chat", "raw"]].copy()
        tab["chat"] -= len(fit)
        preds = {}
        for k, x in models(probs).items():
            if k == "v3":
                for name, pred in policy(held, tab, x, all_stages=True).items():
                    preds[name] = pred
            else:
                preds[k] = policy(held, tab, x)
        if args.gates:
            preds.update(variants(held, tab, probs, preds.copy()))
        for name, pred in preds.items():
            out.setdefault(name, []).extend(pred)
        truth.extend(held)
    for k, x in out.items():
        print(k)
        evaluate(truth, x)


if __name__ == "__main__":
    main()
