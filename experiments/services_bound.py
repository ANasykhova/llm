"""Aggregate bounds using rounded scores supplied for v2 and v4.

No labels for individual test chats are assumed or produced.
"""


def feasible(size, p, f):
    for t in range(1, size + 1):
        for c in range(min(p, t) + 1):
            if abs(2 * c / (p + t) - f) <= 0.0005 + 1e-12:
                yield t, c


def main():
    # Results for these files assume the same 560 service conversations.
    prior = list(feasible(560, 58, 0.855))
    current = list(feasible(560, 51, 0.854))
    stats = [(t, c2, c4) for t, c2 in prior for t4, c4 in current if t == t4]
    for t, c2, c4 in stats:
        f2 = 2 * c2 / (t + 58)
        f4 = 2 * c4 / (t + 51)
        print("Services target and matches (v2, v4)", t, c2, c4)
        print("Macro-F1 with v2 Services, approx.", round(0.92397 + (f2 - f4) / 4, 6))
        print("Services F1 required for macro 0.96, approx.", round(f4 + 4 * (0.96 - 0.92397), 6))
        for delta in range(-1, 5):
            f5 = 2 * min(c4 + delta, 54, t) / (54 + t)
            print(
                f"Change in exact matches {delta:+d}, approximate macro-F1 {0.92397 + (f5 - f4) / 4:.6f}"
            )


if __name__ == "__main__":
    main()
