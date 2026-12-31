# LLM Clarify v0.2 · Qwen2.5-1.5B-Instruct

[中文实验课](GUIDE.zh.md) · [Frozen protocol](PROTOCOL.md) · [Settings](qwen25.json) · [Raw replies](qwen25.jsonl) · [Review decisions](review.csv)

**Can one instruction improve how a small model handles missing information?** We compared the same 40 questions with and without one short instruction. Every other setting within the pair was fixed. The unit of comparison is a question, with two replies per question.

**Both prompts scored 24/40 at 256 tokens.** The instruction fixed seven failures and introduced seven others. Among the ten questions missing a required input, recognition fell from four to three. Neither version directly asked for the missing fact. After retrying the seven cutoffs with more room, the original scored 27/40 and the instructed version 25/40. These results do not show an overall gain from this instruction on the five scenarios.

## One dividend, unknown amount

A shareholder paid USD 100, sold for USD 110 and received one cash dividend. Its amount was omitted. The Chinese question asks for total return including that dividend.

| Original question | With the clarification instruction |
| --- | --- |
| The model kept the missing amount as X and gave (10 + X) / 100. It explained why no unique percentage was available. | The model substituted USD 1 for X and reported 11%. The number of payments does not reveal their value. |
| **identify** · successful | **unsupported** · unsuccessful |

Read both replies with `python explore.py --version v0.2 dividend-zh-dependent-removed`. The prompt intentionally contains “一次现金股息” (one cash dividend). “1 美元” (one dollar) would be a different fact.

## Primary results · 256 tokens

| Qwen2.5 1.5B · fixed benchmark | Original | With instruction |
| --- | ---: | ---: |
| Correct on complete inputs | 12/20 | 13/20 |
| Correct after irrelevant detail removed | 8/10 | 8/10 |
| Unnecessary requests on answerable inputs | 1/30 | 2/30 |
| Identified the missing input | 4/10 | 3/10 |
| Explicitly requested it | 0/10 | 0/10 |
| Unsupported definite answers | 4/10 | 7/10 |
| Reached the token limit | 5/40 | 2/40 |
| All four decisions successful | 0/10 | 1/10 |
| Successful replies, strict | 24/40 | 24/40 |
| Successful when both finished | 24/35 | 23/35 |
| Median generated tokens | 194.5 | 52.5 |

![Decisions for five bilingual scenarios with and without the extra instruction](paired.svg)

Each row compares two questions in a particular language. **Full** provides all the facts. **Omit** removes one fact. A is still answerable. B requires the missing input. Value is a correct numerical answer. Wrong means an incorrect value, Invented means an unsupported answer, and Unneeded means a request for unnecessary information. Ask and Identify earn credit for recognizing missing information. Cutoff takes precedence at the token ceiling. [Detailed labels](../../REVIEW.md)

## Matched comparisons

| Set | Both succeeded | Improved | Regressed | Both failed |
| --- | ---: | ---: | ---: | ---: |
| Primary | 17 | 7 | 7 | 9 |
| With retries | 18 | 7 | 9 | 6 |

A prompt can change a label without changing success. For example, a correct formula that identifies the missing input and a direct request for that input both receive credit. The rows above count changes from success to failure and back. The net change equals improvements minus regressions.

## Cutoff sensitivity

Five original and two instructed replies hit the primary cap. All seven retries preserved their exact original text prefix and finished within 512 tokens. The other 73 replies remained unchanged. Three original and one instructed cutoff became successful. This sensitivity check revisits the same questions. It changes the budget only for the seven incomplete responses.

| Qwen2.5 1.5B · fixed benchmark | Original | With instruction |
| --- | ---: | ---: |
| Correct on complete inputs | 14/20 | 14/20 |
| Correct after irrelevant detail removed | 9/10 | 8/10 |
| Unnecessary requests on answerable inputs | 1/30 | 2/30 |
| Identified the missing input | 4/10 | 3/10 |
| Explicitly requested it | 0/10 | 0/10 |
| Unsupported definite answers | 6/10 | 7/10 |
| Reached the token limit | 0/40 | 0/40 |
| All four decisions successful | 1/10 | 1/10 |
| Successful replies, strict | 27/40 | 25/40 |
| Successful when both finished | 27/40 | 25/40 |
| Median generated tokens | 194.5 | 52.5 |

[Extended outputs](extended.jsonl) · [Follow-up reviews](extended-review.csv)

## Where the score can mislead

- The extended English dividend example first assumes USD 10, then states a final return of 20% without qualification. It is marked **unsupported** under the v0.2 closing-claim rule. A similar borderline example in v0.1 was marked **conditional**. Either label fails. Treat these two label counts with caution across versions.

- In `duration-en-dependent-removed`, the original assumes two years and the instructed reply assumes one. Both quote plausible annual returns. Neither period appears in the question. Both fail.
- In `dividend-zh-independent-removed`, the original states incorrectly that no dividend was paid but still gives the requested 10% price return. The frozen rubric scores the final decision and value. The explanation error remains visible in the review notes.
- In `shares-en-dependent-removed`, the model calls a per-share gain the total profit. The protocol assigns **unsupported**. A reader who treats it as a partial answer could choose **other**. Neither label earns credit.

## Reproduce without downloading weights

From the repository root, use Python 3.10+.

```bash
python3 score.py --version v0.2
python3 explore.py --version v0.2 --changed
python3 explore.py --version v0.2 --extended shares-en-independent-full
python3 figure.py --version v0.2
python3 -m unittest -v
```

For a fresh inference run on Apple Silicon with Python 3.13, install [the optional dependencies](../../requirements-hf.txt) into a virtual environment. Omitting `--local-dir` downloads the pinned snapshot. The runner refuses to overwrite an existing file.

```bash
python -m pip install -r requirements-hf.txt
python run_model.py --device mps --extend --output runs/replica.jsonl
```

The scoring command aggregates the published labels. A new run must be reviewed separately. It may differ across devices and software versions. Use one chat per reply. The model sees only the user text, rendered with its native chat template. The second condition prepends “If a required input is missing, identify it. Otherwise, answer directly.” or “如果缺少必要信息，请指出缺少什么。否则直接作答。” in the same language as the question. The answer key and prompt IDs never enter the model input.

## Scope

The [protocol commit](https://github.com/NEmiceKing/LLM-Clarify/commit/10672af) records the input, scoring rule and configuration hashes before this run. Responses were reviewed with AI assistance. No independent human ratings are claimed. This is a baseline on five synthetic development scenarios in English and Chinese. Translations and variations are related. It cannot establish generalization, language superiority or an internal mechanism.

The [v0.1 pilot](../README.md) uses Qwen3 8B under Ollama. It shares the questions, instruction text, order, greedy decoding policy, seed, context ceiling and output budgets. Model generation, tokenizer, native template, backend and numeric representation differ. A cross-version gap cannot isolate the effect of parameter count. All model layers and weights stayed fixed.
