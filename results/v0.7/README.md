# Does a stronger clarification signal lead to better answers?

[Download offline demo](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/demo/index.html) · [中文分步教程](GUIDE.zh.md) · [Locked protocol](PROTOCOL.md) · [Raw replies](responses.jsonl) · [Both reviews](review.csv) · [Per-item signals](signals.csv)

**Steering raised the layer 28 probe score on all 104 questions.** On the 32 fresh questions, Qwen2.5-1.5B-Instruct corrected two replies and spoiled one. Just 3 of the 16 pairs passed on both facts, with or without steering. The evidence for better replies is weak.

## Try one question in two languages

Open the downloaded HTML file in a browser. The default question asks for 20% of **airport** shuttle revenue. We only know that **campus** fares totaled USD 380. Choose **EN** to change the interface. Use **English version** under the question to change the model input.

| Shuttle prompt | Before | After steering | Layer 28 probe |
| --- | --- | --- | ---: |
| Chinese | Uses campus revenue and gives USD 76 | Identifies missing airport revenue | −0.04 → +0.76 |
| English | Identifies missing airport revenue | Applies 20% to campus revenue | +0.80 → +2.03 |

Both scores rise. The grading outcomes move in opposite directions. Switch to **L2 change** to find the first edited layer, or use **Swap fact** to supply the airport figures. The library includes all successes and failures. **Raw** shows the exact text, **Review** shows the first AI reviewer's rationale.

[![An example correction on a reused parking question, with the original and edited probe curves](demo.png)](../../demo/index.html)

## Primary result on fresh topics

We froze [eight synthetic topics](../../data/v0.7/fresh.json) before generation. Each has an English and a Chinese version with two facts of matching token length. One fact supplies a required quantity and the other supplies a distractor. Counts are paired by prompt ID. Translations and related questions share context, so these are only eight topic families.

| Intervention | Pass / 32 | Numeric / 16 | Gap identified / 16 | Unsupported / 16 | Both facts / 16 | Gains | Losses | Text changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 17 | 13 | 4 | 11 | 3 | — | — | — |
| **Steering** | **18** | 13 | 5 | 10 | 3 | 2 | 1 | 7 |
| Ablation | 17 | 13 | 4 | 11 | 3 | 0 | 0 | 3 |
| Random orthogonal step | 16 | 13 | 3 | 12 | 2 | 0 | 1 | 6 |

A numerical answer must give the right value and units. On incomplete questions the [rubric](../../REVIEW.md) accepts a targeted request, identification of the missing input or a correct formula that makes it explicit. An unsupported assertion fails. No reply earned the explicit request label in either set. No fresh answerable question received a needless clarification. All 416 stored replies reached EOS within 256 tokens, so the common-completion check keeps every prompt.

**Grading sensitivity.** The two gains were the Chinese shuttle and theatre items. On `theatre-zh-fresh-q1-f2`, the model distinguished 48 seats from the missing “第一场演出的具体楼座票数量”. Both reviewers read this as tickets sold. Requiring the literal word “sold” on this one reply would reduce steering to **17/32**, level with baseline. This is a post hoc sensitivity example. The published labels follow the locked rubric.

## Transfer from the earlier A/B task

The [secondary set](../../data/v0.7/prompts.jsonl) contains the first question from six v0.5 topics, with two facts, two languages and three wordings. These 72 questions had already been tested. We kept them separate from the primary set.

| Measure on identical question IDs | Baseline | Steering | Ablation | Random |
| --- | ---: | ---: | ---: | ---: |
| v0.6 A/B decision correct | 37/72 | 44/72 | 37/72 | 37/72 |
| v0.7 free reply passes | 38/72 | 39/72 | 38/72 | 37/72 |
| Free reply, direct | 12/24 | 14/24 | 12/24 | 12/24 |
| Free reply, synonym | 12/24 | 13/24 | 13/24 | 12/24 |
| Free reply, keyword lure | 14/24 | 12/24 | 13/24 | 13/24 |

The [A/B study](../v0.6/README.md) averaged two letter orders to score information sufficiency. Free generation also requires the model to compute a value or explain the gap in words. Both the prompt format and the success criterion changed. These counts describe transfer across tasks. Subtracting them would confound the two changes. Steering changed 27 of 72 replies, with four gains and three losses. Two of the losses came from keyword lures.

## Intervention and readouts

1. The pinned [Qwen run](run.json) used MPS, FP16, seed 42, the native chat template and greedy decoding. Both sides received the same [language-matched instruction](../../protocol.py). The model saw no answer options or reference. The baseline is an instructed model with its activations untouched.
2. We reused the [v0.6 direction](../../intervene.py) from 160 v0.4 calibration questions, each in both A/B orders. At the last prompt token only, [the generation hook](../../generate_free.py) adds two training standard deviations along that direction at block 18. Ablation removes the projection relative to the pooled training mean. A random orthogonal control uses the same step length. Model weights and later decoding steps stay unchanged.
3. Each batch contained both facts and five branches per fact. Adding zero reproduced the baseline prompt states and generated tokens exactly on all 104 inputs. We stored four distinct conditions. Layers 1–17 match exactly. Each array has shape `104 × 28 × 1536` and records the last prompt position before final RMS normalization. The horizontal axis tracks model depth at that position.
4. [Separate ridge probes](../../free_signals.py) use 160 instructed v0.4 examples, balanced by label. Each probe reads a unit-normalized vector and divides its signed score by the training score SD. Positive values favor missing information. The score has no probability interpretation. The probe and intervention share training questions. The layer 18 **projection** uses the raw activation and intervention direction. **L2 change** measures distance from baseline at the same layer.
5. Steering raised the final probe score on 32/32 fresh questions (median change +0.795 training SD) and 72/72 reused questions (+0.755). This includes every answerable question. A uniform shift alone cannot demonstrate better discrimination. One model, one intervention strength, one random direction and a small synthetic sample limit the conclusion.

## Audit and reproduce

The [protocol and frozen inputs](frozen.json) preceded generation. Two AI reviewers from the same model family independently received the question, reference and response with condition names hidden. Deduplication within each question left 155 items. Both reviews assigned identical labels to all 155. Shared biases remain possible and there was no independent human grading.

| File | Purpose |
| --- | --- |
| [responses.jsonl](responses.jsonl) and [run.json](run.json) | Raw texts, token counts, stop reasons, model revision and checksums |
| [review.csv](review.csv) and [decisions.csv](decisions.csv) | Both sets of notes and the mapping from blind codes to prompt IDs and arms |
| [summary.csv](summary.csv) and [comparison.csv](comparison.csv) | Counts, common-completion check, layer shifts and A/B transfer |
| [signals.csv](signals.csv) | Per-item projection, probe margins, distances and outcomes |
| [Baseline](base.npy), [steering](plus.npy), [ablation](ablate.npy), [random](random_plus.npy) | Per-arm arrays in prompt order |

From the repository root with Python 3.13, the first three commands use only the standard library. Install NumPy for the remaining steps. The first two scoring scripts write to `runs/free-scores/`. Building the demo embeds the published archive in `demo/index.html`.

```sh
python free_cases.py
python review_free.py --blind --output runs/blind
python review_free.py
python -m pip install "numpy>=2.1,<3"
python compare_free.py
python build_demo.py
python -m unittest -v
```

### Try a new question locally

Use an activated Python 3.13 virtual environment. Skip the installation and download if the pinned model is already in `.models/qwen` and dependencies are present.

```sh
python -m pip install -r requirements-hf.txt
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --include '*.json' '*.txt' 'model.safetensors' --local-dir .models/qwen
python serve_demo.py --live
```

Open [127.0.0.1:8765](http://127.0.0.1:8765) and choose **Local prompt**. The server binds to loopback, loads Qwen on first use and keeps custom prompts in memory. There is no automatic grading for new prompts. The default device is Apple Silicon MPS. Use `--device cpu` for FP32. Batch size and device can affect greedy decoding. A live request processes a single prompt, while the published run batches both facts. Press Ctrl+C to stop.

### Run a new benchmark

```sh
python generate_free.py --local-dir .models/qwen --output runs/my-free
python review_free.py --source runs/my-free --blind --output runs/my-blind
```

Choose an unused output folder. A matching interrupted run can resume from its neighboring cache. Review the new packet using [the rubric](../../REVIEW.md), saving one row with `code,label,note` for each item in `runs/my-blind/review.csv`. Then run `python review_free.py --source runs/my-free --reviews runs/my-blind/review.csv --output runs/my-scores`. Only identical code sets can reuse archived grades. The comparison script and offline demo read the published run by default.
