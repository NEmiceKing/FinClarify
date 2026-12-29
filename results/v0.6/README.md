# Does a hidden direction change Qwen’s decision to ask?

[中文实验课](GUIDE.zh.md) · [Locked plan](PROTOCOL.md) · [All seven arms](interventions.csv) · [Order checks](orders.csv) · [Per-item predictions](predictions.csv)

**Removing the learned component at block 18 changed one of 288 decisions, from correct to incorrect.** Positive steering corrected 25 errors and introduced 13 new ones. All 13 occurred on keyword lures. Swapping the A/B options changed the positive-steering decision on 170 of 288 inputs. These results give little evidence that this direction is necessary for clarification.

![Model decision accuracy, corrected decisions and new errors at block 18](interventions.svg)

## What changed?

Qwen2.5-1.5B-Instruct chose whether each question had enough information. We scored its A/B next-token logits, with the option order reversed in a second pass. This tests the decision to ask. Evaluating a calculation or a free-form follow-up would require another experiment.

| Intervention | Correct / 288 | Corrected | New errors | Predicted “clarify” | Both right / 144 pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified | 147 | 0 | 0 | 3 | 3 |
| Zero addition | 147 | 0 | 0 | 3 | 3 |
| Positive steering | 159 | 25 | 13 | 41 | 23 |
| Negative steering | 146 | 0 | 1 | 2 | 2 |
| **Direction ablation** | **146** | **0** | **1** | **2** | **2** |
| Random steering | 147 | 0 | 0 | 3 | 3 |
| Random ablation | 147 | 0 | 0 | 3 | 3 |

The unmodified model showed a strong preference for “answer.” It recognized only 3/144 cases missing a required fact. Because the classes are balanced, simply choosing “answer” would get 144/288 right. The primary ablation changed the averaged decision on `courier-zh-synonym-q2-f1` alone. The question asks about international shipping costs. The provided number counts domestic parcels. The margin fell from +0.4453 to −0.1484 and the decision switched to “answer.”

## A gain that depends on wording and option order

| Wording | Unmodified | Positive steering | Corrections | New errors |
| --- | ---: | ---: | ---: | ---: |
| Direct | 50/96 | 58/96 | 8 | 0 |
| Synonym | 49/96 | 58/96 | 9 | 0 |
| Keyword lure | 48/96 | 43/96 | 8 | 13 |

With positive steering, **203/288** decisions were correct when A meant “answer,” versus **147/288** when B did. The two orders agreed on only **118/288**, down from **264/288** for the unmodified model. Averaging the signed margins reduces a fixed letter preference but cannot eliminate this sensitivity. [Order diagnostics](orders.csv) · [Language and topic breakdown](breakdown.csv)

For a concrete regression, run `python inspect_decision.py parking-zh-lure-q1-f1`. The parking attendant usually handles bikes but recorded 12 hours for cars. The question is answerable. Positive steering shifts the mean margin from −0.258 to +1.000, prompting an unnecessary clarification.

## Experiment

1. **Calibration.** Use only the 160 [v0.4 questions](../../data/v0.4/prompts.jsonl) in both A/B orders. Block 18 was selected from the earlier exploratory instructed peak. At its final prompt position, compute the difference in class means, clarification minus answer, and scale to unit length. These are raw hidden states from the A/B task. The v0.5 probe weights play no role.
2. **Intervention.** For each of the [288 held-out inputs](../../data/v0.5/prompts.jsonl), reuse the prefix and edit just the last prompt position after block 18. For a residual vector h, direction d and training mean μ for that option order, ablation computes `h − d × dot(h − μ, d)`. Steering adds or subtracts `3.750375 × d`, two training standard deviations. One seeded orthogonal random unit vector provides two controls. The random addition matches the step size. Projection removal magnitudes can differ. All weights stay frozen.
3. **Decision.** In each order subtract the answer logit from the clarification logit. Average the signed margins and classify a nonnegative mean as “clarify.” Pair success requires both fact variants to be correct. All 4,032 first-token maxima were A or B. The zero-addition branch reproduced every untouched logit. [Prompts and run settings](run.json) · [Raw logits](logits.csv)
4. **Numerics.** The fixed [cache check](cache_checks.csv) covered the first direct English answerable example of each topic in both orders. The largest change in A/B margin was 0.015625 with no decision flips. This check only covers one example type.
5. **Additional precision check.** Positive steering had two exact ties. We separately reran the six predictions within 0.03125 of zero plus the one ablation flip, each in both orders, individually without caching. The ablation result held. One museum example switched from zero to −0.015625. Substituting only those checks would give positive steering 158/288 instead of 159/288. We retain the original run. [Seven follow-up checks](margin_checks.csv)

The 288 decisions reuse 12 synthetic topics and related translations. This is a local activation intervention under a specific response format. A weak ablation effect could reflect redundancy, an unsuitable direction or site, or the strong baseline bias. The experiment cannot identify a unique mechanism or establish an improvement in free-form answering.

## Reproduce

Run from the repository root. The first two commands use only the Python standard library. Rescoring uses NumPy, the saved logits and [calibration vectors](calibration.npy). It verifies the training direction and reconstructs all decisions. To regenerate the logits themselves, run Qwen separately.

```sh
python inspect_decision.py parking-zh-lure-q1-f1
python inspect_decision.py courier-zh-synonym-q2-f1
python -m pip install "numpy>=2.1,<3"
python score_interventions.py --output runs/intervention-scores
python -m unittest -v
```

For a new run on Apple Silicon, use a fresh directory. Omit `--local-dir .models/qwen` to fetch the pinned model. The optional last command checks the published borderline examples.

```sh
python -m pip install -r requirements-hf.txt
python intervene.py --local-dir .models/qwen --output runs/intervention
python score_interventions.py --source runs/intervention --output runs/new-scores
python check_margins.py --local-dir .models/qwen --output runs/margin_checks.csv
```

[Intervention code](../../intervene.py) · [Scoring](../../score_interventions.py) · [Precision check](../../check_margins.py) · [Tests](../../test_interventions.py) · [v0.5 probe study](../v0.5/README.md)
## Verification (2026-12-29)

A local recheck passed all 41 unit tests. Rescoring the archived logits reproduced breakdown.csv, interventions.csv, interventions.svg, orders.csv and predictions.csv byte-for-byte. A fresh no-prefix-cache rerun of the seven close-decision and ablation checks matched margin_checks.csv exactly, including the one tie-to-error flip. This is a targeted numerical recheck and rescore of the existing run, not a fresh full 288-input intervention run or an independent dataset.
