"""Try agreement and low-score rejection for Services on a fixed prediction set."""

from collections import Counter


def variants(rows, candidates, probs, pred):
    base = pred["v4"]
    indices = [
        i
        for i, row in enumerate(rows)
        if row["vertical"] == "Services" and base[i] == pred["v3"][i]
    ]
    models = ("reweight", "pairs", "retrieval")
    for model in models:
        output = base.copy()
        for i in indices:
            output[i] = pred[model][i]
        yield "replace " + model, output
    for need in [1, 2, 3]:
        for keep_none in [False, True]:
            output = base.copy()
            for i in indices:
                if keep_none and base[i] == "NONE":
                    continue
                votes = Counter(pred[m][i] for m in models if pred[m][i] != base[i])
                if votes:
                    answer, count = votes.most_common(1)[0]
                    if count >= need:
                        output[i] = answer
            yield f"votes {need}, keep_none={keep_none}", output

    selected = candidates["raw"] == candidates.chat.map(dict(enumerate(base)))
    for name in ("clean", "pairs"):
        frame = candidates.assign(score=probs[name])
        chosen = frame.loc[selected].groupby("chat").score.max().to_dict()
        for t in [0.015, 0.025, 0.05, 0.09, 0.13, 0.18, 0.22, 0.25, 0.30, 0.35]:
            output = base.copy()
            for i in indices:
                if chosen.get(i, 1) < t:
                    output[i] = "NONE"
            yield f"{name}<{t}", output
