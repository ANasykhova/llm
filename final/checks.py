"""Paired, stratified bootstrap of exact-match macro-F1 differences."""

from collections import Counter

import numpy as np


def bootstrap_delta(rows, baseline, current, n_boot=5000, seed=20263):
    """Resample chats within verticals preserving both predictions together.

    For fixed predictions, drawing counts of identical outcomes using the
    multinomial distribution is equivalent to drawing individual chats.
    The number of distinct outcomes is small even for a large test set.
    """
    generator = np.random.default_rng(seed)
    verticals = sorted({row["vertical"] for row in rows})
    effects = np.zeros(n_boot)
    for vertical in verticals:
        counts = Counter()
        for row, left, right in zip(rows, baseline, current, strict=True):
            if row["vertical"] != vertical:
                continue
            t = row["target"]
            counts[
                t != "NONE",
                left != "NONE",
                left == t != "NONE",
                right != "NONE",
                right == t != "NONE",
            ] += 1
        values = np.asarray(list(counts), dtype=np.int64)
        frequencies = np.asarray(list(counts.values()))
        draws = generator.multinomial(
            frequencies.sum(), frequencies / frequencies.sum(), size=n_boot
        )
        t, p1, c1, p2, c2 = (draws @ values).T
        effects += 2 * c2 / np.maximum(p2 + t, 1) - 2 * c1 / np.maximum(p1 + t, 1)
    return np.quantile(effects / len(verticals), [0.025, 0.975])


def compare_uncertainty(rows, baseline, current):
    low, high = bootstrap_delta(rows, baseline, current)
    print(f"Paired bootstrap (fixed predictions, 95%): [{low:+.6f}, {high:+.6f}]")
