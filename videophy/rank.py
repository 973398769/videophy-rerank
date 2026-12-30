"""Prompt-grouped ranking. Compare two published scores, generator identity or both."""

import numpy as np


def logistic_pairs(groups, ridge=0.02):
    """Equal prompt mass. All within-prompt pass-minus-fail score differences."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    examples, weights = [], []
    for features, y in groups:
        pos, neg = features[y == 1], features[y == 0]
        if len(pos) and len(neg):
            diff = (pos[:, None, :] - neg[None, :, :]).reshape(-1, features.shape[1])
            examples.append(diff)
            weights.extend([1 / len(diff)] * len(diff))
    if not examples:
        raise ValueError("No training prompts with both outcomes")
    x = np.vstack(examples)
    w = np.asarray(weights) / len(examples)
    beta = np.zeros(x.shape[1])
    for _ in range(40):
        prob = 1 / (1 + np.exp(np.clip(x @ beta, -50, 50)))
        grad = -(x.T @ (w * prob)) + ridge * beta
        hess = (x.T * (w * prob * (1 - prob))) @ x + ridge * np.eye(x.shape[1])
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            return beta, len(examples), len(x)
    raise RuntimeError("Fit failed to converge")


def top1(scores, y):
    """Expected binary outcome if tied maxima are resolved uniformly."""
    return float(np.mean(y[scores == np.max(scores)]))


def evaluate(rows):
    prompts = {}
    for row in rows:
        prompts.setdefault(row["prompt"], []).append(row)
    splits = {}
    for name, group in sorted(prompts.items()):
        group.sort(key=lambda r: r["clip_id"])
        folds = {r["fold"] for r in group}
        if len(folds) != 1:
            raise ValueError("Prompt appears in more than one fold")
        x = np.array([[r["sa"], r["pc"]] for r in group], dtype=float)
        y = np.array([r["passed"] for r in group])
        ids = [r["generator"] for r in group]
        splits[name] = (folds.pop(), x, y, ids)
    results, training = [], []
    for holdout in sorted({v[0] for v in splits.values()}):
        train = [(x, y, g) for fold, x, y, g in splits.values() if fold != holdout]
        coef, usable, pairs = logistic_pairs((x, y) for x, y, _ in train)
        counts = {}
        for _, y, models in train:
            for m, label in zip(models, y):
                win, n = counts.get(m, (0, 0))
                counts[m] = (win + int(label), n + 1)
        prior = {m: (win + 1) / (n + 2) for m, (win, n) in counts.items()}
        vocab = sorted(counts)

        def encode(names):
            return np.equal.outer(names, vocab).astype(float)

        # Same training data and loss. An unseen generator gets a zero identity vector.
        identity, _, _ = logistic_pairs((encode(g), y) for _, y, g in train)
        joint, _, _ = logistic_pairs(
            (np.column_stack([encode(g), x]), y) for x, y, g in train
        )
        training.append(
            dict(
                fold=holdout,
                train_prompts=len(train),
                mixed_prompts=usable,
                pairs=pairs,
                sa_weight=float(coef[0]),
                pc_weight=float(coef[1]),
            )
        )
        for name, (fold, x, y, models) in splits.items():
            if fold != holdout:
                continue
            sa, pc = x.T
            scores = dict(
                generator=np.array([prior.get(m, 0.5) for m in models]),
                semantic=sa,
                physics=pc,
                minimum=np.minimum(sa, pc),
                product=sa * pc,
                learned=x @ coef,
                identity=encode(models) @ identity,
                joint=np.column_stack([encode(models), x]) @ joint,
            )

            # Use all tied sources for diagnostics. No ties in these three
            # selectors on the pinned data. Top-1 evaluation averages ties.
            def selected(key):
                z = scores[key]
                return " / ".join(sorted(m for m, v in zip(models, z) if v == z.max()))

            results.append(
                dict(
                    prompt=name,
                    fold=fold,
                    n=len(y),
                    prior_choice=selected("generator"),
                    id_choice=selected("identity"),
                    joint_choice=selected("joint"),
                    random=float(y.mean()),
                    **{k: top1(z, y) for k, z in scores.items()},
                    oracle=float(y.max()),
                )
            )
    return results, training


def summarize(results, draws=5000, seed=73):
    """Paired bootstrap over complete prompt sets, conditioning on OOF predictions."""
    metrics = (
        "random",
        "generator",
        "semantic",
        "physics",
        "minimum",
        "product",
        "learned",
        "identity",
        "joint",
        "oracle",
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(results), (draws, len(results)), dtype=np.int32)
    scores = {key: np.array([r[key] for r in results]) for key in metrics}

    def estimate(x):
        means = x[idx].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))

    return dict(
        prompts=len(results),
        candidates=sum(r["n"] for r in results),
        metrics={key: estimate(x) for key, x in scores.items()},
        contrasts={
            f"{m} - {b}": estimate(scores[m] - scores[b])
            for m, b in [
                ("product", "random"),
                ("product", "generator"),
                ("product", "semantic"),
                ("minimum", "product"),
                ("learned", "product"),
                ("learned", "generator"),
                ("joint", "identity"),
                ("joint", "generator"),
            ]
        },
    )
