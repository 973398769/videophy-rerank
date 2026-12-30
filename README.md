# VideoPhy Rerank

**Do automatic video scores help once you know which generator made a clip?**

Given 8 to 10 videos for the same prompt, select one. A selection succeeds when human majority labels say it follows the prompt **and** obeys physical common sense. This CPU study uses the published VideoPhy scores and human labels for 3,353 candidates across 344 prompts.

A pairwise ranker using only generator identity picked **133 successful clips**. Adding both automatic scores to the same model yielded **132**. Of the 14 prompts where the choice changed, 2 improved, 3 got worse and 9 kept the same outcome.

**The generator lineup matters.** Removing CogVideoX-5B from both training and selection, then refitting, changed the result. The two scores raised the pass rate from 14.83% to 22.38% among the remaining candidates. This was an exploratory comparison. [See all ten omissions](#what-happens-when-the-lineup-changes).

![Adding automatic scores to generator identity changes top-1 success by −0.29 percentage points, with a paired 95% interval from −1.45 to +0.87.](reports/comparison.svg)

[Summary and intervals](reports/summary.json) · [Inspect all 344 decisions](reports/per_prompt.csv) · [Ranking code](videophy/rank.py) · [Tests](tests/test_benchmark.py)

## What the baselines reveal

| Selection rule | Top-1 joint pass | Inputs available at selection |
| --- | ---: | --- |
| Uniform random, exact expectation | 16.25% | Candidate set |
| Semantic adherence (SA) | 24.85% | Published SA |
| Physical commonsense (PC) | 20.78% | Published PC |
| Minimum of SA and PC | 27.76% | Both scores |
| Product of SA and PC | 27.33% | Both scores |
| Pairwise logistic ranker | 26.74% | Both scores |
| Smoothed generator pass rate | 38.66% | Generator name |
| Pairwise logistic ranker | 38.66% | Generator name |
| Pairwise logistic ranker | 38.37% | Generator name and both scores |
| Oracle ceiling | 65.41% | Ground truth, for reference only |

Multiplying the two scores beats random choice by **11.07 percentage points** (paired 95% interval +7.04 to +14.97). A much stronger baseline uses previous human judgments for the same generators on other prompts. It chooses CogVideoX-5B in 336 of 344 pools. This makes generator identity a particularly strong signal on this release.

Holding the model family and training labels fixed, the change from adding scores to generator identity is **−0.29 percentage points** (−1.45 to +0.87). The interval includes zero. This experiment finds no clear incremental benefit at top 1. The following analysis tests how dependent that finding is on the lineup.

## What happens when the lineup changes?

After seeing how often the prior picked CogVideoX-5B, we removed each generator in turn from training and evaluation, keeping the original 344 prompts and folds. Both rankers were refitted for each lineup. This tests changes in the candidate pool, not performance on unseen generators.

| Excluded source | Remaining candidates | Identity only | Identity + scores | Net extra passes |
|---|---:|---:|---:|---:|
| CogVideoX-2B | 3,010 | 38.95% | 38.95% | 0 |
| CogVideoX-5B | 3,017 | 14.83% | 22.38% | +26 |
| Dream Machine (LumaAI) | 3,014 | 38.66% | 38.08% | -2 |
| gen2 | 3,041 | 38.66% | 38.37% | -1 |
| lavie | 3,010 | 38.66% | 38.66% | 0 |
| opensora | 3,009 | 38.66% | 38.37% | -1 |
| pika | 3,049 | 38.95% | 38.66% | -1 |
| svd | 3,009 | 38.66% | 38.66% | 0 |
| vc2 | 3,009 | 38.66% | 38.37% | -1 |
| zeroscope | 3,009 | 38.66% | 38.08% | -2 |

Without CogVideoX-5B, the joint model changed 182 choices. It gained 39 passes and lost 13, a net gain of 26 on 344 prompts (+7.56 percentage points, paired 95% interval +3.49 to +11.92). The highest possible pass rate also fell from 65.41% to 54.94%. Compare the two selectors **within** each row. Removing a strong source did not improve absolute quality.

These are post-hoc analyses of overlapping samples. The intervals in [the full results](reports/summary.json) are per comparison and have no multiplicity correction. A prospective test on a new lineup would be needed before relying on this result for deployment.

## Run locally

Python 3.11, CPU, no API key. The first run reads two small CSV files from pinned Hugging Face revisions. It never fetches a video or invokes a model endpoint.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m videophy
VIDEOPHY_CACHE=.cache python -m unittest discover -s tests -v
```

Run `python -m videophy --offline --output replay` for an offline replay. The optional release test needs the two verified CSVs. The other tests use synthetic data and run without a network connection after installation. A CI workflow is included for those tests.

## Experimental design

1. **Audit the join.** Match a unique video URL in 3,360 human rows and 3,361 automatic rows. All human rows match. One extra automatic row has no human labels. Seven matched URLs have different captions, all from CogVideoX-5B. The primary analysis drops these seven. The URL-only sensitivity run refits with them included.
2. **Group by prompt.** Use exact human captions. Sort the 344 captions, assign successive prompts to five folds round-robin, and keep every generator for each prompt together. Each held-out prompt contributes equal weight. Random selection and tied maxima use exact expected success.
3. **Learn from training folds only.** Estimate the generator prior as (passes + 1) / (examples + 2). In each training prompt with both outcomes, derive every pass/fail pair from the two binary labels. Minimize pairwise logistic loss with equal total weight per such prompt, L2 penalty 0.02 and Newton updates. The three feature sets are raw scores, one-hot generator identity, and both. These pairs are derived from binary labels. No direct pairwise preferences were collected.
4. **Check storage parity.** [The data layer](videophy/data.py) writes identical typed rows to local LanceDB and Parquet. For five train and five holdout filters, it checks every returned field against in-memory records. It also fits and scores from each backend independently and checks identical results. This is a correctness check on scalar filters. It makes no claim about throughput, indexing or vector search.
5. **Quantify uncertainty.** Resample whole prompts 5,000 times using seed 73. Apply the same resampled indices to each method before computing paired differences. Percentile intervals condition on the fitted out-of-fold predictions. They exclude retraining variance and are exploratory.

## Sensitivity and scope

| Cohort | Prompts | Candidates | Product | Identity ranker | Joint ranker |
|---|---:|---:|---:|---:|---:|
| Exact caption match | 344 | 3,353 | 27.33% | 38.66% | 38.37% |
| All ten generators present, original fits | 267 | 2,670 | 27.34% | 39.33% | 39.33% |
| All matched URLs, refitted | 344 | 3,360 | 27.33% | 39.83% | 39.24% |

To inspect a reversal, look up `8805ee7944b537fa` (helped) and `4a61c06ca367d2fa` (hurt) in the decision CSV. Both switch from CogVideoX-5B to CogVideoX-2B. The CSV records outcomes, and the three choice columns record selected sources. Prompt IDs use the first 16 hex digits of the SHA-256 of the exact UTF-8 human caption.

The split tests new prompts for **known generators**. Each generator provides at most one candidate per prompt. Evaluating best-of-N samples from one generator would require multiple seeds per prompt and generator. SA and PC come from a shared evaluator, so their product is a ranking heuristic. The original VideoPhy test labels are reused here for cross-validation. These are secondary research results, separate from the official benchmark leaderboard.

## Data and attribution

- Bansal et al., [VideoPhy](https://arxiv.org/abs/2406.03520) and [upstream implementation](https://github.com/Hritikbansal/videophy).
- [Human majority labels](https://huggingface.co/datasets/videophysics/videophy_test_public/tree/7841cc96c45b068eba84f42b95494530a8502b06) and [published automatic scores](https://huggingface.co/datasets/videophysics/videophy_autoeval_scores/tree/3209a0d69702be8672e6fb76f505c5197a694439). The loader checks both files against pinned SHA-256 digests.
- Independent analysis with AI-assisted implementation and tests. This repository contains the evaluation code and derived results. The upstream researchers created the datasets and model scores.
