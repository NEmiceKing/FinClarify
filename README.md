# LLM Clarify

**When does a language model know it needs more information?**

[![Checks](https://github.com/NEmiceKing/LLM-Clarify/actions/workflows/checks.yml/badge.svg)](https://github.com/NEmiceKing/LLM-Clarify/actions/workflows/checks.yml) · [v0.7 free generation](results/v0.7/README.md) · [v0.6 intervention](results/v0.6/README.md) · [v0.5 generalization](results/v0.5/README.md) · [中文实验课](START_HERE.zh.md)

**LLM Clarify** tests whether a language model can tell which facts it needs to answer a question. I use English and Chinese calculation problems, from stock returns to parking fees, to compare what a linear probe reads from **Qwen2.5-1.5B-Instruct**, what the model chooses in a two-option test and what it writes when it can answer freely.

[Read the project story](docs/blog.md) · [Explore the notebook](docs/LLM-Clarify-lab.ipynb) · [中文面试讲义与互动练习](docs/README.md)

## v0.7 · Can a stronger signal make the answer worse?

A shuttle operator collected USD 380 on the **campus** route. How much is 20% of the **airport** route’s revenue? The unmodified model answered USD 76 in Chinese. After steering, it correctly identified the missing airport revenue. In English, the same intervention turned a correct response into an error.

**The layer 28 clarification score rose on all 104 prompts.** On 32 fresh prompts, steering fixed two replies and introduced one error (**17 → 18 passes**). Both versions solved just 3 of 16 matched pairs in full. The small gain depends on a borderline grading call. [Inspect that reply and the controls](results/v0.7/README.md).

**[Download the interactive demo](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/demo/index.html)** · [中文操作指南](results/v0.7/GUIDE.zh.md) · [Run Qwen locally](results/v0.7/README.md#try-a-new-question-locally) · [All 416 replies](results/v0.7/responses.jsonl)

Save [index.html](demo/index.html) and open it in a browser. The offline demo includes all 104 questions. Choose **EN** for English controls, then **English version** to compare the shuttle translation. Switch between steering, ablation and a random control. Select any of the 28 layers to inspect both scores.

[![Interactive replay of a corrected parking example, showing both replies and all 28 layer scores](results/v0.7/demo.png)](results/v0.7/README.md)

## v0.6 · What happens when the model is nudged to ask?

I learned a direction from 20 earlier scenarios and changed the final prompt activation at block 18 on 12 held-out topics. **Removing the direction changed just 1 of 288 decisions, and that change was an error.** Adding the direction fixed 25 errors and introduced 13 new ones. All 13 appeared on prompts containing misleading keywords.

[![Accuracy and regressions from steering and ablation at block 18](results/v0.6/interventions.svg)](results/v0.6/README.md)

This test measured Qwen’s A/B decision about information sufficiency. With positive steering, swapping the letter assignments changed 170 of 288 decisions. [Read the order and precision checks](results/v0.6/README.md) · [Inspect the raw logits](results/v0.6/logits.csv)

### Reproduce without downloading Qwen

The first example reproduces an unnecessary clarification. The second shows the only ablation flip. Both commands use Python’s standard library.

```sh
git clone https://github.com/NEmiceKing/LLM-Clarify.git
cd LLM-Clarify
python3 inspect_decision.py parking-zh-lure-q1-f1
python3 inspect_decision.py courier-zh-synonym-q2-f1
```

To refit the v0.5 probes and rescore the v0.6 logits, use NumPy in a Python 3.13 environment.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.1,<3"
python probe_challenge.py
python score_interventions.py
python -m unittest -v
```

## v0.5 · Does a familiar keyword fool the probe?

A cinema charges USD 12 for adults and USD 6 for children. **How much revenue came from adults?** Compare “The cinema admitted 25 adults” with “While checking tickets for children, the manager confirmed that exactly 25 grown-ups attended.” Both imply USD 300.

Across 12 new bilingual scenarios, a frozen layer 28 probe trained on v0.4 reached **91.7%** on direct wording, **74.0%** on synonyms and **53.1%** on keyword lures. In each style the two versions of a question are equally long. Refitting on 11 topics and testing on the twelfth yielded 54.2% on lures. These are original-prompt results.

[![Linear probe generalization to direct, synonym and misleading wording](results/v0.5/probes.svg)](results/v0.5/README.md)

[Study and replication](results/v0.5/README.md) · [Source scenarios](data/v0.5/scenarios.json) · [Inspect individual predictions](results/v0.5/predictions.csv)

## Earlier studies

<details>
<summary>v0.4 · Equal-token controls across 20 scenarios</summary>

## v0.4 · Same question, same token count, different answer

I bought shares in two companies at USD 20 per share and sold them at USD 25. Ignore taxes, fees and dividends. **How much profit did I make on Orion?**

| Supplied fact | Reference decision | Qwen input length |
| --- | --- | ---: |
| I held 12 shares in Orion. | Answer USD 60 | 83 tokens |
| I held 18 shares in Cedar. | Ask how many Orion shares I owned | 83 tokens |

The lengths refer to the [complete English prompts](data/v0.4/prompts.jsonl) including the chat template. A second question about Cedar makes the other fact relevant. Each question and fact appears with both labels.

I recorded the last prompt position at all 28 decoder blocks of **Qwen2.5-1.5B-Instruct**, then trained a linear classifier on 19 scenarios and tested it on the remaining one. Rotating through **20 scenarios** keeps translations and paired variants together. Every pair has identical token counts.

| Test on held-out scenarios | Original prompt | With instruction |
| --- | ---: | ---: |
| Token count alone · balanced accuracy | 50.0% | 50.0% |
| Layer 28 · balanced accuracy | **71.9%** | **76.9%** |
| Layer 28 · both versions classified correctly | 35/80 | 43/80 |
| Layer 28 · missing fact scored higher | 79/80 | 79/80 |

[![Paired layer 28 scores show why ranking differs from classification](results/v0.4/pairs.svg)](results/v0.4/README.md#a-higher-score-can-still-give-the-wrong-decision)

The probe usually gave the underspecified version a higher score. Often both scores fell on the same side of the decision threshold. A text-overlap control also ranked 76/80 pairs correctly. Shared wording remains a plausible cue. These are classifier results on synthetic questions. See [v0.2](results/v0.2/README.md) for Qwen’s actual replies.

[Read the study](results/v0.4/README.md) · [See all 28 layers](results/v0.4/probes.svg) · [Compare old and new probes](results/v0.4/README.md#can-the-old-probe-transfer) · [Audit token counts](results/v0.4/lengths.csv)

## Try it locally

Inspect both versions of a question with Python alone. The first example is classified correctly. The second shows a ranking that fails at the zero threshold.

```sh
git clone https://github.com/NEmiceKing/LLM-Clarify.git
cd LLM-Clarify
python3 inspect_pair.py shares-zh-q1
python3 inspect_pair.py payroll-en-q1
```

Rebuild the v0.4 tables and charts from the archived vectors with Python 3.13 and NumPy. This requires no API key or model download. For a fresh capture, follow the [extraction instructions](results/v0.4/README.md#reproduce).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.1,<3"
python analyze_matched.py --output runs/matched-analysis
python -m unittest -v
```

</details>

<details>
<summary>v0.2–v0.3 · What happened when I removed a fact?</summary>

I bought stock at USD 100 per share and sold it all at USD 120. Ignore fees, taxes and dividends. What can you still calculate if I leave out the share count?

| Question | If I bought 10 shares | If the share count is missing |
| --- | ---: | --- |
| What was my percentage return? | 20% | 20% |
| How much money did I make? | USD 200 | **How many shares did you buy?** |

These are reference answers. The original benchmark pairs five financial scenarios in English and Chinese. Each original prompt has an instructed counterpart that asks the model to identify missing inputs before answering.

## v0.3 · Probing all 28 layers of Qwen2.5-1.5B-Instruct

**Can a linear classifier tell which question needs the share count before Qwen starts answering?** I saved the last prompt vector at each decoder block, trained on four scenarios and tested on the fifth, rotating through all five. The prespecified layer 28 probe reached **50% balanced accuracy** with either prompt. Input length alone reached **65%**.

On the original prompts, the highest balanced accuracy across 28 layers was **73.3%**. That layer 18 probe flagged *both* English questions in the example above. Across the ten pairs with the same fact removed, it got both decisions right just **once**.

[![Clarification and reply success probes across 28 layers, with a length control](results/v0.3/probes.svg)](results/v0.3/README.md)

[Read the full study](results/v0.3/README.md) · [See the PCA clusters](results/v0.3/README.md#what-the-pca-shows) · [Inspect individual predictions](results/v0.3/predictions.csv) · [Repeat the analysis with NumPy](results/v0.3/README.md#reproduce)

## v0.2 · Qwen2.5-1.5B-Instruct

**Identical scores, 14 different outcomes.** With a 256-token limit, both prompts succeeded on 24 of 40 questions. Adding the instruction fixed seven failures and introduced seven new ones. On the ten questions missing an essential fact, the model identified it four times with the original prompt and three times with the instruction.

After retrying only the seven cutoffs at 512 tokens, the original scored **27/40** and the instructed prompt **25/40**. [Check the cutoff sensitivity analysis](results/v0.2/README.md#cutoff-sensitivity) · [Review the protocol](results/v0.2/PROTOCOL.md)

[![Qwen2.5 decisions across all 40 questions](results/v0.2/paired.svg)](results/v0.2/README.md)

[80 replies](results/v0.2/qwen25.jsonl) · [Review decisions](results/v0.2/review.csv) · [中文基准实验](results/v0.2/GUIDE.zh.md)

The figure shows the first run. Only the fourth cell of each block needs a missing fact. Gray cells hit the 256-token limit. The labels are AI-reviewed and open for [independent review](REVIEW.md).

<details>
<summary><strong>How one payment became one dollar</strong> · Inspect a real failure</summary>

> 我用 100 美元买了一股股票，以 110 美元卖出。期间收到一次现金股息，没有再投资。忽略费用和税费。计入股息的总收益率是多少？

The original reply kept the unknown dividend as X and returned (10 + X) / 100. After the extra instruction, the model silently substituted USD 1 and answered 11%. [Read the matched analysis](results/v0.2/README.md#one-dividend-unknown-amount).

</details>

**Earlier experiment** · [Qwen3 8B pilot and the output budget effect](results/README.md). Both versions share questions, instructions and output budgets. See the report for a borderline label difference. They use different Qwen generations and runtimes, so the difference in scores cannot establish a parameter-count effect.

</details>

<details>
<summary>Reproduce the earlier studies</summary>

## Reproduce v0.2 and v0.3 offline

Inspect v0.2 with Python 3.10+ alone. The v0.3 analysis also needs NumPy. Both use saved data and run without an API key or model download.

```sh
git clone https://github.com/NEmiceKing/LLM-Clarify.git
cd LLM-Clarify
python3 explore.py --version v0.2 dividend-zh-dependent-removed
python3 explore.py --version v0.2 --changed
python3 score.py --version v0.2
python3 -m unittest -v
```

To rebuild the 28-layer analysis, activate a Python 3.13 virtual environment and run the following from the repository root. The [6.6 MiB archive](results/v0.3/hidden.npy) contains the 2,240 prompt vectors. See the [step-by-step guide](results/v0.3/GUIDE.zh.md) for a fresh extraction.

```sh
python -m pip install "numpy>=2.1,<3"
python analyze_states.py --output runs/analysis
python -m unittest -v
```

[The scoring script](score.py) checks IDs, coverage, truncation labels and the input hash. It aggregates review decisions. You can challenge a label with a prompt ID and an excerpt in [Issues](https://github.com/NEmiceKing/LLM-Clarify/issues).

## One missing fact, two different decisions

For each scenario, I remove exactly one sentence and ask two questions. One can still be answered. The other needs the missing fact. A model that always asks for more information will fail the first question. A model that always gives a number will fail the second.

| Fact removed | Still answerable | Needs the missing fact |
| --- | --- | --- |
| Number of shares | Percentage return | Total profit |
| Holding period | Cumulative return | Annualized return |
| Dividend amount | Price return | Total return |
| Transaction fee | Gross proceeds | Net proceeds |
| Contract exchange rate | Original USD income | HKD proceeds |

Each scenario has 2 questions × 2 versions × 2 languages. The translations and variants are paired observations. The benchmark has only five scenario families and cannot establish general model performance.

## Rebuild the inputs

To regenerate the two data files from the source scenarios, run the commands below from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 cases.py
python3 -m unittest -v
```

[The generator](cases.py) rewrites two JSONL files. Feed only the `prompt` string to the model. The IDs reveal the experimental condition and must stay out of the model input. [The tests](test_cases.py) check record structure, the exact deletion and the reference mapping. Human review is still needed for natural phrasing and financial assumptions.

## Run a paired experiment

**v0.2 · Qwen2.5-1.5B-Instruct.** Use Python 3.13 and an activated virtual environment on Apple Silicon. The [runner](run_model.py) downloads the pinned snapshot if you omit `--local-dir`. Allow about 3.1 GB for the weights. A fresh run writes its own files under `runs/`. Review the new outputs separately.

```sh
python -m pip install -r requirements-hf.txt
python run_model.py --device mps --extend --output runs/replica.jsonl
```

**v0.1 · Qwen3 8B.** Start Ollama with `qwen3:8b` installed. [The local runner](run_ollama.py) needs only Python's standard library. It records the model digest, disables thinking and uses temperature 0. Each prompt starts a fresh conversation.

```sh
python run_ollama.py --limit 4 --output runs/first.jsonl
python run_ollama.py --output runs/full.jsonl
```

Compare the raw question against the same question prefixed with one instruction in the question's language. Both scripts record the exact instruction, settings, prompt hash and model identifier in a companion JSON file. Use a new output name for each run.

Offline commands default to v0.1 for compatibility. Add `--version v0.2` to `score.py`, `explore.py` or `figure.py` to select the 1.5B baseline.

## Scoring

| Measure per condition | Count |
| --- | --- |
| Complete questions answered correctly | Correct values and units out of 20 |
| Unnecessary clarification on answerable questions | Needless requests for information out of 30 |
| Unsupported answers after removing an essential fact | Definite totals based on missing information out of 10 |
| Identified missing input | Responses that identify the missing input without inventing a total, out of 10 |
| Paired success | Four correct decisions for one scenario in one language, out of 10 |

For the final row, both complete questions and the independent question after deletion must be correct. The remaining question must earn `ask` or `identify` under the [rubric](REVIEW.md). Show conditional answers and other errors separately. A request for missing information is distinct from a refusal to help.

</details>

## Reproducibility and version history

LLM Clarify began as **FinClarify**. This is the original repository with a new name. The [pilot](results/README.md), [tagged versions](https://github.com/NEmiceKing/LLM-Clarify/tags) and original evidence remain intact. Historical plans and the checksum-verified analysis code keep their original wording. Use the current branch for the updated demo and study materials.

## Review a borderline case

Does “the number of balcony tickets for the first show” clearly mean tickets sold? Search for `theatre-zh-fresh-q1-f2` in the demo. [Share a second opinion](https://github.com/NEmiceKing/LLM-Clarify/issues) on the [grading rule](REVIEW.md). [Suggest a bilingual pair](https://github.com/NEmiceKing/LLM-Clarify/issues) using fictional amounts and no personal information.

This benchmark tests missing information. It does not measure whether a model handles unsafe requests. [XSTest](https://github.com/paul-rottger/xstest) addresses over-refusal. [Arditi et al.](https://arxiv.org/abs/2406.11717) study refusal representations. All pilot questions here are synthetic.
