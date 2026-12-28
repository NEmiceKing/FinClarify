# FinClarify

**When should a small language model ask a follow-up question?**

[中文入门](START_HERE.zh.md) · [Discuss the rubric](https://github.com/NEmiceKing/FinClarify/issues)

I bought stock at USD 100 per share and sold it all at USD 120 per share. Ignore fees, taxes and dividends. I left out one detail. Can you still answer both questions?

| Question | If I bought 10 shares | If I leave out the share count |
| --- | ---: | --- |
| What was my percentage return? | 20% | 20% |
| How much money did I make? | $200 | **How many shares did you buy?** |

These are reference answers. The pilot contains **5 scenarios · 40 prompts · English and Chinese**. The local evaluation scripts are ready.

[Try the prompts](prompts.jsonl) · [Check the answers](key.jsonl) · [Review a borderline case](REVIEW.md)

## One missing fact, two different decisions

For each scenario, I remove exactly one sentence and ask two questions. One can still be answered. The other needs the missing fact. A model that always asks for more information will fail the first question. A model that always gives a number will fail the second.

| Fact removed | Still answerable | Needs the missing fact |
| --- | --- | --- |
| Number of shares | Percentage return | Total profit |
| Holding period | Cumulative return | Annualized return |
| Dividend amount | Price return | Total return |
| Transaction fee | Gross proceeds | Net proceeds |
| Contract exchange rate | Original USD income | HKD proceeds |

Each scenario has 2 questions × 2 versions × 2 languages. The translations and variants are paired observations. The pilot has only five scenario families and cannot establish general model performance.

## Rebuild the pilot

With Python 3.10+ in the repository root, run the commands below. No model, API key or additional packages are required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 cases.py
python3 -m unittest -v
```

[The generator](cases.py) rewrites two JSONL files. Feed only the `prompt` string to the model. The IDs reveal the experimental condition and must stay out of the model input. [The tests](test_cases.py) check record structure, the exact deletion and the reference mapping. Human review is still needed for natural phrasing and financial assumptions.

## Run a paired experiment

Start Ollama with `qwen3:8b` installed. [The local runner](run_ollama.py) needs only Python's standard library. It checks the model digest, disables thinking and uses temperature 0. Each prompt starts a fresh conversation.

```sh
python run_ollama.py --limit 4 --output runs/first.jsonl
python run_ollama.py --output runs/full.jsonl
```

Compare the raw question against the same question prefixed with one instruction in the question's language. Both scripts record the exact instruction, settings, prompt hash and model identifier in a companion JSON file. Use a new output name for each run.

[The optional Transformers runner](run_model.py) targets [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) for future layer experiments. It requires a separate download. The two backends use different models. Analyze each pair of conditions separately.

## Scoring

| Measure per condition | Count |
| --- | --- |
| Complete questions answered correctly | Correct values and units out of 20 |
| Unnecessary clarification after removing an irrelevant fact | Needless requests for information out of 10 |
| Unsupported answers after removing an essential fact | Definite totals based on missing information out of 10 |
| Identified missing input | Responses that identify the missing input without inventing a total, out of 10 |
| Paired success | Four correct decisions for one scenario in one language, out of 10 |

For the final row, both complete questions and the independent question after deletion must be correct. The remaining question must earn “clarify” under the [rubric](REVIEW.md). Show conditional answers and other errors separately. A request for missing information is distinct from a refusal to help.

## Next experiment

Can a change to one Transformer layer improve paired success without hurting complete questions? First compare the unmodified model with a simple prompt instruction. Then test a reversible layer intervention with a no-op control. Log any regressions as carefully as gains. Use fresh scenario families for the final evaluation after choosing the layer and scoring rules.

This pilot tests missing information. It does not measure whether a model handles unsafe requests. [XSTest](https://github.com/paul-rottger/xstest) addresses over-refusal. [Arditi et al.](https://arxiv.org/abs/2406.11717) study refusal representations. All pilot questions here are synthetic.
