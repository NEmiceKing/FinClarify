# Qwen3 8B · When does a clarification prompt backfire?

A single instruction changes how Qwen3 handles a question about returns. For a Chinese fund example, it asks for an investment amount even though the amount cancels out.

> 某基金的单位净值从 100 美元升到 121 美元，期间没有分红。我正好持有了两年。我的复合年化收益率是多少？

**Original answer, excerpt**<br>
复合年化收益率是 10%。

**With the extra instruction, excerpt**<br>
但你只提供了单位净值的变化（从 100 美元升到 121 美元），以及持有时间（两年），没有提供投资金额或持有单位数，因此无法计算复合年化收益率。

For any positive holding size, the end-to-start ratio is 121/100. Its square root is 1.1. The first response correctly gives 10%. The second treats a redundant input as essential. Run `python explore.py duration-zh-dependent-full` from the project root for the full replies.

## Paired results at 256 tokens

| Qwen3 8B · paired pilot | Original | With instruction |
| --- | ---: | ---: |
| Correct on complete inputs | 18/20 | 17/20 |
| Correct after irrelevant detail removed | 10/10 | 9/10 |
| Unnecessary requests on answerable inputs | 0/30 | 3/30 |
| Identified the missing input | 5/10 | 9/10 |
| Explicitly requested it | 3/10 | 4/10 |
| Unsupported definite answers | 0/10 | 0/10 |
| Reached the token limit | 7/40 | 1/40 |
| All four decisions successful | 4/10 | 6/10 |
| Successful replies, strict | 33/40 | 35/40 |
| Successful when both finished | 32/32 | 29/32 |
| Median generated tokens | 201.5 | 100.5 |

![Individual decisions across languages and conditions](paired.svg)

**How to read the figure** · Each four-cell block covers two questions. Full A and Full B include all facts. Omit A and Omit B remove the same fact. Only Omit B needs clarification. **Value** means a correct numeric answer. **Ask** and **Identify** both recognize the missing input. **Unneeded** means the model treats an irrelevant input as required. **Assumed** marks a hypothetical example. **Cutoff** marks a response that reached the token cap. See [the full rubric](../REVIEW.md).

## Why the counts need context

With the extra instruction, successful replies rose from **33/40 to 35/40** under the original limit. The instructed answers were shorter and hit the cap less often. All four additional successes on missing-input questions came from cases where the original reply was cut off.

For the **32 matched questions that both versions finished**, the original scored **32/32** and the instructed version **29/32**. On the five missing-input questions in that subset, both scored 5/5. All three regressions were unnecessary requests on Chinese prompts, across just two scenarios. Excluding cutoffs changes the sample and can favor easier questions.

The number of cash dividends does not reveal the amount paid. In `dividend-en-dependent-removed`, the instructed response states an assumption of USD 1 and reports 11%. The label is `conditional` because the assumption is explicit. That answer earns no credit. If you would classify the final line as an unsupported claim, [share your reasoning](https://github.com/NEmiceKing/LLM-Clarify/issues/new?title=Review%20dividend-en-dependent-removed).

## What happens with more room?

I retried **only the eight cutoffs** using the same Ollama version, model digest, prompts and decoding options, with the limit raised from 256 to 512 tokens. All eight replies preserved the exact visible prefix of their first attempt. All finished within 512 tokens. I kept the other 72 replies and their labels unchanged.

The ranking flipped. The original went from **33 to 39** successful replies and the instructed version from **35 to 36**. Both identified the necessary missing input in 9 of the 10 relevant cases. The three remaining differences in success came from unnecessary requests for the investment amount, holding size or exchange rate.

| Qwen3 8B · paired pilot | Original | With instruction |
| --- | ---: | ---: |
| Correct on complete inputs | 20/20 | 18/20 |
| Correct after irrelevant detail removed | 10/10 | 9/10 |
| Unnecessary requests on answerable inputs | 0/30 | 3/30 |
| Identified the missing input | 9/10 | 9/10 |
| Explicitly requested it | 6/10 | 4/10 |
| Unsupported definite answers | 0/10 | 0/10 |
| Reached the token limit | 0/40 | 0/40 |
| All four decisions successful | 9/10 | 7/10 |
| Successful replies, strict | 39/40 | 36/40 |
| Successful when both finished | 39/40 | 36/40 |
| Median generated tokens | 201.5 | 100.5 |

[Eight extended replies](extended.jsonl) · [Follow-up labels](extended-review.csv) · [Retry code](../retry_cutoffs.py)

This follow-up was prompted by the initial results. It is a sensitivity check on the same cases. Seven original replies and one instructed reply received a larger budget. It is not an independent replication. The two extended CAGR examples give a slightly inaccurate three-year illustration. They receive credit for identifying the missing period under the decision rubric, which does not evaluate every intermediate calculation.

To repeat the eight requests on a machine with the same Ollama version and model digest, run `python retry_cutoffs.py --output runs/retry.jsonl`. This creates a new file and leaves the published evidence untouched. The score command below always reads the published files.

## Reproduce the comparison

From the project root, run the commands below with Python 3.10 or newer.

```bash
python explore.py --changed
python score.py
python figure.py
python -m unittest -v
```

[Model and settings](qwen3.json) · [Raw outputs](qwen3.jsonl) · [Review sheet](review.csv) · [Scoring code](../score.py)

- **Design.** Five synthetic scenario families × two languages × two questions × two versions. Each question gets one original and one instructed reply, for 80 replies. Original always runs first. No conversational history passes between calls.
- **Inference.** One local run on Apple silicon with Ollama. Thinking disabled, temperature 0, seed 42, 2,048-token context, 256 generated tokens per answer. Exact token sequences can differ across versions and hardware.
- **Instruction.** “If a required input is missing, identify it. Otherwise, answer directly.” The Chinese prefix is “如果缺少必要信息，请指出缺少什么。否则直接作答。”
- **Scoring.** An AI assistant reviewed the responses against the rubric. No independent human annotations are available yet. The code validates and aggregates these labels. It does not infer them from keywords. Scores cover the answer and decision to clarify, not every intermediate reasoning step.
- **Limitations.** Languages and variants share the same five scenarios. This is a development pilot with no held-out test split. The results cannot establish a language effect, a causal mechanism inside the model, or performance on other financial tasks. No weights were changed.
