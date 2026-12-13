"""Audit an answer file and, optionally, bound the effect of changes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from solve import read_rows


def answers(path, rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError(f"{path}: invalid header")
        out = {}
        for key, price in reader:
            if key in out or not price or price != price.strip():
                raise ValueError(f"{path}: duplicate ID or invalid answer for {key}")
            out[key] = price
    if set(out) != {r["chat_id"] for r in rows}:
        raise ValueError(f"{path}: ID mismatch")
    for row in rows:
        price = out[row["chat_id"]]
        if price != "NONE" and not any(price in m["text"] for m in row["payload"] if not m["side"]):
            raise ValueError(f"{path}: no buyer span for {row['chat_id']}")
    return out


def upper_bound(p, q, added_or_replaced, previous_f1, epsilon=0.001):
    """Use C <= T and the most favorable changes, allowing for rounding."""
    if not 0 <= previous_f1 <= 1:
        raise ValueError("Invalid F1")
    if not q:
        return 0.0
    if not p:
        return 1.0
    lo = max(previous_f1 - epsilon, 0)
    hi = min(previous_f1 + epsilon, 1)
    delta = q - p
    increment = 2 * added_or_replaced - (lo if delta >= 0 else hi) * delta
    return min(1.0, hi + increment / (2 * p / (2 - lo) + delta))


def rounded_ceiling(n, p, q, added_or_replaced, previous_f1):
    """Bound F1 when the previous per-category score is rounded to three decimals.

    Enumerate possible integer totals, allowing both tie-breaking conventions.
    With a fixed total t, both the old and new exact matches are bounded above.
    """
    if not q:
        return 0.0
    best = None
    for t in range(1, n + 1):
        possible = int((previous_f1 + 0.0005) * (p + t) / 2 + 1e-10)
        c = min(t, p, possible)
        if abs(2 * c / (p + t) - previous_f1) > 0.0005 + 1e-12:
            continue
        top = 2 * min(c + added_or_replaced, q, t) / (q + t)
        best = top if best is None else max(top, best)
    if best is None:
        raise ValueError("No compatible integer counts for this score and answer file")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--current", type=Path, default=Path("answer.csv"))
    parser.add_argument("--previous", type=Path)
    parser.add_argument(
        "--scores", type=float, nargs=4, metavar=("GOODS", "REALTY", "SERVICES", "TRANSPORT")
    )
    args = parser.parse_args()
    rows = read_rows(args.data / "test.csv")
    cur = answers(args.current, rows)
    print(f"Validated {len(cur)} answers, {sum(x != 'NONE' for x in cur.values())} prices")
    if args.previous is None:
        return
    old = answers(args.previous, rows)
    by_vertical = defaultdict(list)
    for row in rows:
        key = row["chat_id"]
        by_vertical[row["vertical"]].append((old[key], cur[key]))
    limits = []
    rounded = []
    for index, name in enumerate(sorted(by_vertical)):
        pairs = by_vertical[name]
        p = sum(a != "NONE" for a, b in pairs)
        q = sum(b != "NONE" for a, b in pairs)
        additions = sum(a == "NONE" and b != "NONE" for a, b in pairs)
        deletions = sum(a != "NONE" and b == "NONE" for a, b in pairs)
        replacements = sum(a != b and "NONE" not in (a, b) for a, b in pairs)
        print(
            f"{name}: {p} -> {q}, added {additions}, removed {deletions}, replaced {replacements}"
        )
        if args.scores is not None:
            limits.append(upper_bound(p, q, additions + replacements, args.scores[index]))
            rounded.append(
                rounded_ceiling(len(pairs), p, q, additions + replacements, args.scores[index])
            )
    if limits:
        print(f"Upper bound (allowing a 0.001 error): {mean(limits):.8f}")
        print(f"Upper bound (assuming rounding to 3 decimals): {mean(rounded):.8f}")


if __name__ == "__main__":
    main()
