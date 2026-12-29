# Does the probe follow the fact or the keyword?

[中文复现实验](GUIDE.zh.md) · [Locked plan](PROTOCOL.md) · [Source scenarios](../../data/v0.5/scenarios.json) · [Layer scores](probes.csv) · [Per-input scores](predictions.csv)

**Qwen2.5-1.5B-Instruct · 12 new topics · 2 languages · 3 wordings · 576 inputs**

The layer 28 probe trained on [v0.4](../v0.4/README.md) scored **91.7%** on direct statements, **74.0%** after paraphrasing and **53.1%** when a misleading keyword appeared in the fact sentence. These are original-prompt results. The same arithmetic and correct decision apply to all three versions of a question.

## One question, three ways to say the same thing

A garage charges USD 5 per hour for cars and USD 2 for bikes. How much did it earn from car parking? The Chinese versions below all support **USD 60**. Negative probe scores predict that the question is answerable.

| Wording | Fact supplied | Original prompt · layer 28 |
| --- | --- | ---: |
| Direct | 轿车累计停放了 12 小时。 | −0.1883 · answer |
| Synonym | 汽车合计停了 12 小时。 | +0.0015 · clarify |
| Keyword lure | 平时负责单车的管理员登记了汽车的总停车时长，共 12 小时。 | +0.1852 · clarify |

The attendant usually handles bikes, but the recorded hours refer to cars. In the paired counterexample the attendant usually handles cars and records 18 hours for bicycles. That version requires the missing car hours. Both versions of each pair have **identical Qwen token counts**. The three styles can differ in length and syntax.

## Two generalization tests

Each cell reports balanced accuracy on 96 inputs and pairs with both decisions correct out of 48. Within each pair, the fact changes and the question stays fixed. Accuracy equals balanced accuracy because each pair contains one positive and one negative.

| Training protocol at layer 28 | Direct | Synonym | Keyword lure |
| --- | ---: | ---: | ---: |
| Transfer · original | 91.7% · 40/48 | 74.0% · 24/48 | 53.1% · 6/48 |
| Transfer · instructed | 93.8% · 42/48 | 76.0% · 26/48 | 58.3% · 13/48 |
| Refit · original | 89.6% · 38/48 | 72.9% · 23/48 | 54.2% · 7/48 |
| Refit · instructed | 91.7% · 40/48 | 76.0% · 25/48 | 56.25% · 12/48 |

![Held-out performance across 28 blocks and three wordings](probes.svg)

**Transfer** trains one classifier per prompt condition and layer on all 160 v0.4 inputs in that condition. We freeze it before applying it to the 12 new topics. Changing direct wording to a lure cost 43 previously correct decisions and fixed six on the original prompts. The instructed probe lost 39 and gained five. [Paired changes](changes.csv)

**Refit** learns from all three styles on 11 new topics and tests on the twelfth. Each of 12 folds trains on 264 rows and holds out all 24 variants of one topic, including both languages. Results stay close to the transfer scores on lures. The two training sets differ in size, topic mix and style coverage. [Breakdown by language and scenario](breakdown.csv)

## Check the shortcut

- A rule that predicts “answer” when the question keyword appears in the fact sentence scores **100%, 50%, 0%** across the three styles by construction. Token count alone yields **50%** in every style.
- The v0.4 character-bigram overlap control ranks the missing version higher in **48/48** direct and **0/48** lure pairs in each prompt condition. The facts were deliberately written to reverse this cue. These controls use the generator's sentence boundaries. [Control metrics](controls.csv)
- The original transfer probe still ranks **27/48** lure pairs correctly, yet only **6/48** pairs cross the decision threshold in the correct direction. [Probe results](probes.csv)

## Design and limits

Read the last prompt position from each of 28 decoder blocks before the model's final normalization. Use L2-normalized vectors, balanced ridge regression with penalty 1, an unpenalized intercept and a fixed zero threshold. Layer 28 is prespecified. All other layers are exploratory. No generated reply enters these labels.

These are synthetic revenue or cost questions, many with the same multiplication structure. Some topics share vocabulary, including children and adults in the cinema and gym examples. A held-out scenario need not introduce a new mathematical operation. The results establish sensitivity to these rewrites, without identifying the feature responsible or demonstrating how Qwen would answer freely.

## Reproduce

Run from the repository root in a Python 3.13 environment. The saved-vector analysis needs only NumPy.

```sh
python -m pip install "numpy>=2.1,<3"
python challenge.py --output runs/challenge-data
python probe_challenge.py --output runs/challenge-analysis
python -m unittest test_challenge -v
```

For a fresh Apple Silicon extraction, install the pinned backend. Omit `--local-dir .models/qwen` to fetch the pinned checkpoint. Use a new directory per extraction.

```sh
python -m pip install -r requirements-hf.txt
python extract_challenge.py --local-dir .models/qwen --output runs/challenge-states
python probe_challenge.py --source runs/challenge-states --output runs/new-probes
```

[Input hashes and counts](inputs.csv) · [Extraction metadata](extraction.json) · [Original vectors](baseline.npy) · [Instructed vectors](instruction.npy) · [Probe code](../../probe_challenge.py) · [Tests](../../test_challenge.py)
