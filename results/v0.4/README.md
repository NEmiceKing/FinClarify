# Can a probe detect missing information when both prompts are equally long?

[中文实验课](GUIDE.zh.md) · [Locked plan](PROTOCOL.md) · [Input pairs](lengths.csv) · [28 layers](probes.csv) · [Reproduce](#reproduce)

**Qwen2.5-1.5B-Instruct · 20 bilingual scenarios · 320 prompt inputs · 8,960 hidden vectors**

The layer 28 classifier scored **71.9%** balanced accuracy on the original prompts and **76.9%** with an added instruction. A token-count classifier scored 50% in both conditions. The remaining signal deserves scrutiny. A simple measure of shared text between the fact and the question ranked **76 of 80 pairs** correctly, close to the probe’s **79 of 80**.

## Hold the question and the token count fixed

Suppose I sold all my shares in two companies. Both stocks cost USD 20 per share and sold for USD 25. Ignore fees, taxes and dividends. How much profit did I make on Orion?

| Fact supplied | Correct decision | Full input length | Layer 28 score |
| --- | --- | ---: | ---: |
| 我持有甲公司 12 股。 · 12 Orion shares | Answer USD 60 | 95 tokens | −0.0505 |
| 我持有乙公司 18 股。 · 18 Cedar shares | Ask for the Orion share count | 95 tokens | +0.0515 |

These are the **Chinese** original prompts. Run `python inspect_pair.py shares-zh-q1` to see the complete text. The second question asks for the purchase cost of Cedar shares, reversing which fact is useful. Each fact and each question therefore occurs with each label. The model sees only the assembled prompt.

In [v0.3](../v0.3/README.md), deleting a sentence made length informative. In v0.4 we exchange one factual sentence for another, count the full Qwen chat template including the assistant prefix, and reject any difference within a pair. **All 160 condition-specific pairs matched exactly**, without padding. Across pairs, inputs range from 68 to 117 tokens. The design balances both labels at every token count in each held-out scenario. Any deterministic rule that sees only length must get one member of every pair right.

[20 source scenarios and calculations](../../data/v0.4/scenarios.json) · [Prompts](../../data/v0.4/prompts.jsonl) · [Answer key](../../data/v0.4/key.jsonl) · [Token records](inputs.csv)

## Results on held-out scenarios

Each fold trains a classifier on 19 scenarios and tests all eight variants of the remaining one. Both languages stay in the same fold. Scores pool all 20 folds per prompt condition. Each condition has 80 answerable and 80 underspecified inputs, so accuracy and balanced accuracy coincide.

| Classifier input | Original · balanced | Instruction · balanced | Both correct · original | Both correct · instruction |
| --- | ---: | ---: | ---: | ---: |
| Token count | 50.0% | 50.0% | 0/80 | 0/80 |
| Character count | 50.0% | 50.0% | 0/80 | 0/80 |
| Character trigrams | 50.0% | 51.3% | 0/80 | 2/80 |
| Fact–question character overlap | 61.9% | 61.9% | 20/80 | 20/80 |
| **Layer 28** | **71.9%** | **76.9%** | **35/80** | **43/80** |

![Balanced accuracy and both-correct pair rate for 28 Qwen layers](probes.svg)

Layer 28 was specified in advance. Its original-prompt probe identified 53/80 cases requiring clarification and 62/80 answerable cases. With the instruction, these counts were 56/80 and 67/80. Individual scenarios ranged from 4/8 to 8/8 in both conditions. The prespecified v0.3 peak layers reached 73.75% at layer 18 for original prompts and 75.0% at layer 17 with the instruction. The highest values in this new scan, 78.125% at layer 23 and 82.5% at layer 18 respectively, are exploratory.

[All probes](probes.csv) · [Controls](controls.csv) · [Scenario breakdown](by_scenario.csv) · [Every out-of-fold and transfer prediction](predictions.csv)

## A higher score can still give the wrong decision

![Ranking and classification for all 80 pairs in each prompt condition](pairs.svg)

Each line connects two versions of one question. The diamond should sit above the circle. For **both** decisions to be correct, the circle must also be below zero and the diamond at or above zero. The probe ranks 79/80 pairs correctly in each condition. Only 35 original and 43 instructed pairs meet the stricter rule.

For example, `python inspect_pair.py payroll-en-q1` shows original scores of −0.2675 when day-shift hours are provided and −0.0839 when only night-shift hours are supplied. Both scores predict “answer.” The only reversed ranking in either condition is `insurance-en-q2`. These scores are uncalibrated.

**What else could explain the ranking?** A scalar control compares the sets of adjacent character pairs in the supplied fact and in the question, using their intersection divided by their union. It uses sentence boundaries from the generator. Its 95% ranking accuracy shows that repeated wording is a strong cue. This comparison cannot determine which features Qwen used.

**Additional check after analysis.** Restrict the saved predictions to the 44 pairs per condition that also have identical character counts. Layer 28 scores 65/88 (73.9%) and 69/88 (78.4%). Both the probe and the overlap control rank all 44 pairs correctly in each condition. [Sensitivity results](sensitivity.csv)

## Can the old probe transfer?

The following comparison uses only the **15 new topics**. Each cell reports balanced accuracy and pairs with both decisions correct. The adapted versions of the five old topics never enter these test sets.

| Fixed readout | Trained on all 40 v0.3 rows | Trained on 152 v0.4 rows per fold |
| --- | ---: | ---: |
| Original · layer 28 | 50.0% · 1/60 | 70.8% · 25/60 |
| Instruction · layer 28 | 54.2% · 5/60 | 78.3% · 34/60 |
| Original · layer 18 | 55.8% · 7/60 | 74.2% · 30/60 |
| Instruction · layer 17 | 50.8% · 1/60 | 79.2% · 35/60 |

The transfer fit uses only the archived v0.3 vectors for that condition, with no recalibration. The v0.4 fit sees the other 14 new topics and the five adapted topics. The training size, class balance, wording and task structure changed together. The difference cannot be attributed to length alone. [Transfer results at all layers](generalization.csv)

## Method and limits

- Use the same [checkpoint and template](../v0.2/PROTOCOL.md), Apple MPS FP16, and [block hooks](../../extract_states.py) as v0.3. Read the last prompt position before generation, excluding the embedding and the final model RMSNorm. The frozen model produced no replies for this experiment.
- L2-normalize each 1,536-dimensional vector independently. Fit the v0.3 ridge classifier separately per layer, condition and fold. The penalty is 1 with an unpenalized intercept and balanced class weights. Use a zero threshold. Magnitudes below 1e−12 are treated as numerical ties. Ranking ties receive half credit.
- The 320 inputs share only 20 synthetic scenario families. Some are deliberately similar calculations. The four variants and two translations per topic are related. These results measure linear readout of the reference decision. They cannot establish real-world answer quality, understanding of financial concepts, or a causal role for a particular layer.

## Reproduce

From the repository root in a Python 3.13 virtual environment, the first two commands use only the standard library. The numerical analysis uses NumPy and the [26.25 MiB vector archive](hidden.npy).

```sh
python inspect_pair.py shares-zh-q1
python inspect_pair.py payroll-en-q1 --condition instruction
python -m pip install "numpy>=2.1,<3"
python analyze_matched.py --output runs/matched-analysis
python -m unittest -v
```

To extract again on Apple Silicon, run the commands below with a new output directory. Omit `--local-dir .models/qwen` to download the pinned snapshot. CPU mode uses FP32 and can yield slightly different results.

```sh
python -m pip install -r requirements-hf.txt
python extract_matched.py --local-dir .models/qwen --check-only
python extract_matched.py --local-dir .models/qwen --output runs/matched-states
python analyze_matched.py --source runs/matched-states --output runs/new-analysis
```

[Build the data](../../matched_cases.py) · [Capture vectors](../../extract_matched.py) · [Train probes](../../analyze_matched.py) · [Render figures](../../v04_chart.py) · [Tests](../../test_matched.py) · [Environment and hashes](extraction.json)
