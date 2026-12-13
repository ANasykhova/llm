"""Summarise the original splits. Never print messages or identifiers."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .early.solve import read_rows


def stats(row):
    buyer = [m["text"] for m in row["payload"] if not m["side"]]
    return {
        "vertical": row["vertical"],
        "messages": len(row["payload"]),
        "buyer_messages": len(buyer),
        "buyer_chars": len(" ".join(buyer)),
        "buyer_digits": int(any(re.search(r"\d", s) for s in buyer)),
    }


def describe(rows, name):
    frame = pd.DataFrame(stats(row) for row in rows)
    print(f"\n{name}: {len(rows)} chats")
    if "target" in rows[0]:
        labelled = [r for r in rows if r["target"] != "NONE"]
        matches = sum(
            any(r["target"] in m["text"] for m in r["payload"] if not m["side"]) for r in labelled
        )
        print(
            f"With price {len(labelled)} ({len(labelled) / len(rows):.1%}), "
            f"missing literal target in buyer turns {len(labelled) - matches}"
        )
        frame["prices"] = [int(r["target"] != "NONE") for r in rows]
    metrics = dict(
        chats=("messages", "size"),
        messages_median=("messages", "median"),
        messages_p90=("messages", lambda x: x.quantile(0.9)),
        buyer_messages_median=("buyer_messages", "median"),
        buyer_chars_median=("buyer_chars", "median"),
        buyer_chars_p90=("buyer_chars", lambda x: x.quantile(0.9)),
        buyer_digits_share=("buyer_digits", "mean"),
    )
    if "prices" in frame:
        metrics["prices"] = ("prices", "sum")
    summary = frame.groupby("vertical").agg(**metrics)
    print(summary.round(3).to_string())
    return summary.chats / len(rows)


def drift(val, test):
    """Additional comparison, with the entire classifier fit inside each fold."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    for vertical in sorted({r["vertical"] for r in val}):
        rows = [
            (r, i)
            for i, split in enumerate((val, test))
            for r in split
            if r["vertical"] == vertical
        ]
        x = [" ".join(m["text"] for m in r["payload"] if not m["side"]) for r, _ in rows]
        y = [i for _, i in rows]
        clf = make_pipeline(
            TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=60000
            ),
            LogisticRegression(max_iter=500),
        )
        folds = StratifiedKFold(5, shuffle=True, random_state=42)
        auc = cross_val_score(clf, x, y, scoring="roc_auc", cv=folds)
        print(f"{vertical}: ROC-AUC {np.mean(auc):.3f}, std {np.std(auc):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--adversarial", action="store_true", help="Classify val vs test")
    args = parser.parse_args()
    train, val, test = [read_rows(args.data / (n + ".csv")) for n in ("train", "val", "test")]
    counts = Counter(r["chat_id"] for r in train)
    labels = defaultdict(set)
    for r in train:
        labels[r["chat_id"]].add(r["target"])
    print(
        "Repeated IDs",
        sum(n > 1 for n in counts.values()),
        "conflicting",
        sum(len(y) > 1 for y in labels.values()),
    )
    describe(train, "train")
    left = describe(val, "val")
    right = describe(test, "test")
    print("Difference in share (test minus val), percentage points")
    print(((right - left) * 100).round(3).to_string())
    if args.adversarial:
        drift(val, test)


if __name__ == "__main__":
    main()
