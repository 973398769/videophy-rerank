"""python -m videophy [--offline] [--cache PATH] [--output PATH]"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import assign_folds, join, load, materialize
from .figure import chart
from .rank import evaluate, summarize


def save(destination, data):
    # Retain summary precision while avoiding platform-specific noise in the last decimals.
    def clean(x):
        if isinstance(x, float):
            return round(x, 9)
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    destination.write_text(json.dumps(clean(data), indent=2) + "\n", encoding="utf-8")


def switches(results):
    changed = [r for r in results if r["id_choice"] != r["joint_choice"]]
    return dict(
        changed=len(changed),
        helped=sum(r["joint"] > r["identity"] for r in changed),
        hurt=sum(r["joint"] < r["identity"] for r in changed),
        unchanged_outcome=sum(r["joint"] == r["identity"] for r in changed),
    )


def ablate_generators(rows):
    """Drop one source from both sides of each fold and refit on the rest."""
    expected = {(r["prompt"], r["fold"]) for r in rows}
    table = {}
    for excluded in sorted({r["generator"] for r in rows}):
        reduced = [r for r in rows if r["generator"] != excluded]
        if {(r["prompt"], r["fold"]) for r in reduced} != expected:
            raise ValueError("Removing a generator would remove a prompt")
        decisions, _ = evaluate(reduced)
        stats = summarize(decisions)
        table[excluded] = dict(
            prompts=stats["prompts"],
            candidates=stats["candidates"],
            switches=switches(decisions),
            identity=stats["metrics"]["identity"]["mean"],
            joint=stats["metrics"]["joint"]["mean"],
            oracle=stats["metrics"]["oracle"]["mean"],
            delta=stats["contrasts"]["joint - identity"],
        )
    return table


def benchmark(source, output, offline=False):
    joined, audit = join(load(source, "human", offline), load(source, "auto", offline))
    with TemporaryDirectory() as tmp:
        lance, parquet, scans = materialize(assign_folds(joined), tmp)
    strict = [r for r in lance if r["exact"]]
    results, fits = evaluate(strict)
    if (results, fits) != evaluate([r for r in parquet if r["exact"]]):
        raise ValueError("Backend predictions differ")
    # The complete-pool slice retains the original fitted models. All-URL sensitivity refits.
    n_models = len({r["generator"] for r in strict})
    complete = [r for r in results if r["n"] == n_models]
    all_results, _ = evaluate(lance)
    report = dict(
        switches=switches(results),
        excluded_generators=ablate_generators(strict),
        join=audit,
        generators=n_models,
        equal_fold_queries=scans,
        equal_predictions=True,
        prior_selections=dict(Counter(r["prior_choice"] for r in results)),
        primary=summarize(results),
        complete_pools=summarize(complete),
        all_url_matches=summarize(all_results),
        training=fits,
    )
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", report)
    (output / "comparison.svg").write_text(chart(report["primary"]), encoding="utf-8")
    compact = []
    for r in results:
        key = hashlib.sha256(r["prompt"].encode()).hexdigest()[:16]
        compact.append(
            dict(prompt_id=key, **{k: v for k, v in r.items() if k != "prompt"})
        )
    with (output / "per_prompt.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=compact[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(compact)
    for k, x in report["primary"]["metrics"].items():
        print(f"{k:12} {x['mean']:7.2%}   [{x['lo']:.2%}, {x['hi']:.2%}]")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path(".cache"), type=Path)
    parser.add_argument("--output", default=Path("reports"), type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    benchmark(args.cache, args.output, args.offline)
