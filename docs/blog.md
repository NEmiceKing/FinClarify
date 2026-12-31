# I changed a signal inside Qwen. Did it give better answers?

By [NEmiceKing](https://github.com/NEmiceKing) · [LLM Clarify](https://github.com/NEmiceKing/LLM-Clarify) · Model evaluation

A parking attendant usually looks after the bikes. Today, the attendant recorded 12 hours of **car** parking. Cars cost $5 per hour. How much did the garage earn from cars?

I got three different results from this one question.

- A classifier I trained on Qwen’s hidden states said a fact was missing.
- Qwen’s two-choice score favored “enough information.” After I edited one activation, the score favored “a required fact is missing.”
- When I let Qwen write an answer, it calculated **$60 both times**.

The [original question was in Chinese](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/data/v0.7/prompts.jsonl#L43). I kept the wording about the attendant’s day job on purpose. I wanted to see what happened when a familiar word pointed to the wrong part of a sentence.

I built LLM Clarify to study when a model can tell that a fact is missing. The parking question showed me how much the answer depends on how I test it.

## The first question was about stocks

I bought a stock at $100 and sold it at $120. What was my return? And how many dollars did I make?

You can answer the first question immediately. For the second, you need the number of shares. I like this pair because it catches two mistakes. A model can quietly assume I bought one share, or it can insist on knowing the share count before calculating a percentage.

I built English and Chinese versions of five scenarios. For each one I wrote two questions, then included or removed the same fact. That gave me 40 prompts. I tried adding a short instruction to each one.

> If a required input is missing, identify it. Otherwise, answer directly.

My first result looked encouraging. In a [pilot with Qwen3 8B](https://github.com/NEmiceKing/LLM-Clarify/blob/main/results/README.md), the instruction took the score from 33 to 35 out of 40. Then I counted how often the model ran out of room.

Seven original answers hit my 256-token limit. Only one instructed answer did. I retried those eight with a 512-token limit and kept the other 72 replies unchanged. The ranking flipped. The original prompt now scored 39/40 and the instructed one scored 36/40.

I kept both tables. The budget was part of what I had measured.

For the rest of the project I used **Qwen2.5-1.5B-Instruct** with a fixed checkpoint. On the [same 40 questions](https://github.com/NEmiceKing/LLM-Clarify/blob/main/results/v0.2/README.md), both prompts scored 24/40 at the original limit. The instruction fixed seven answers and broke seven others. One reply turned “I received one cash dividend” into a dividend of **one dollar**.

## What could I read before the model answered?

I saved the 1,536 numbers at the last prompt position after each of Qwen’s 28 transformer blocks. At each block, I trained a separate linear classifier, usually called a probe, to predict whether a required fact was missing. The model weights stayed frozen.

I held out whole scenarios together. If I tested on dividends, the classifier couldn’t train on the Chinese translation of an English dividend question.

My [first layer 28 probe](https://github.com/NEmiceKing/LLM-Clarify/blob/main/results/v0.3/README.md) got 50% balanced accuracy. A classifier that saw only the token count got 65%. I’d made the missing-information prompts shorter by deleting a sentence.

So I switched to a different design. I kept the question fixed and swapped one fact for another of exactly the same token length. If I asked about shares in company A, I could give the share count for company A or company B. I also asked a question about B, so the useful fact changed sides.

Across 20 scenarios, the [new probe](https://github.com/NEmiceKing/LLM-Clarify/blob/main/results/v0.4/README.md) gave the missing-information prompt a higher score in 79 of 80 pairs without the extra instruction. Then I checked how often it actually classified both members correctly.

**Only 35 pairs.** On one payroll example the two scores were −0.2675 and −0.0839. The second score was higher. Both were below the decision threshold of zero.

## What the bike attendant revealed

I froze that probe and tried 12 new topics. I wrote each fact three ways. In the Chinese parking question, I started with the exact word for cars used in the question, switched to a synonym, then added the detail about the bike attendant. The answer stayed $60.

Here’s the [breakdown for the final layer](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.5/probes.csv) using the original prompts. Each row contains 48 answerable questions and 48 with a missing fact.

| Wording | Probe accuracy | Answerable questions flagged as incomplete | Real gaps detected |
| --- | ---: | ---: | ---: |
| Direct | 91.7% | 0/48 | 40/48 |
| Synonym | 74.0% | 17/48 | 40/48 |
| Misleading keyword | 53.1% | 34/48 | 37/48 |

The column I care about most is the false alarms. The probe still detected 37 real gaps. It also flagged 34 perfectly answerable questions. The rewrites changed sentence structure and sometimes length too, so I can’t isolate the effect of a single word.

I still had a question about Qwen itself. If I changed an activation, would Qwen change its mind?

## One edit at block 18

I picked block 18 using an earlier exploratory result and [fixed the plan](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.6/PROTOCOL.md) before scoring the new topics. I used the earlier 160 questions, each with both A/B label assignments, to compute a direction. I subtracted the average activation for answerable questions from the average for incomplete ones and normalized the difference.

I made the edit at the last prompt position only. My [primary test](https://github.com/NEmiceKing/LLM-Clarify/blob/main/results/v0.6/README.md) removed the component along that direction relative to the training mean. Of 288 decisions, **one changed**. It went from right to wrong.

Pushing in the positive direction by two training standard deviations had a bigger effect. It corrected 25 decisions and introduced 13 errors. All 13 were on misleading-keyword prompts, including the parking question.

There was a catch. I’d swapped which letter meant “enough information” and averaged the two score differences after aligning their meanings. Under positive steering, the two assignments disagreed on **170 of 288 questions**. I wanted to see what survived without the letters.

## The signal went up every time

I let Qwen answer freely, with the same short instruction in both conditions. I tested 32 fresh prompts from eight topics and kept 72 previously seen prompts separate. I applied the same block 18 edit and read the final layer with a probe trained on earlier instructed prompts.

The [final-layer score rose on all 104 prompts](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.7/comparison.csv), including every question that already had enough information.

In a follow-up check on the 32 fresh prompts, I counted how often the probe crossed zero. Six scores crossed. Three classifications improved and three got worse. The probe got 23/32 right before and after.

![On the 32 fresh prompts, three correct reclassifications came with three new false alarms.](LLM-Clarify-probe.png)

For the actual replies, I counted a correct calculation or a clear identification of the missing input as a pass. **The model went from 17/32 to 18/32.** Two answers improved and one got worse. It solved both versions of just three out of 16 pairs in each condition.

The [shuttle fare example](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.7/responses.jsonl#L30-L32) captures the result. The question asks for 20% of the airport route’s revenue. The only figure supplied is $380 for the campus route. In Chinese, the edit turned an incorrect $76 into a clear explanation of what was missing. In English, it led Qwen to use the campus figure after previously recognizing the gap.

I used AI assistance for the code and test cases. For grading, I ran two AI reviews with the intervention labels hidden. They agreed on all 155 distinct question–reply items, but they came from the same model family. In one Chinese [theatre question](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.7/responses.jsonl#L12), the edited answer said the number of tickets for the first show was missing. Did that clearly mean tickets *sold*? Both reviews gave it credit. If a human reviewer required the word “sold” on that reply, the entire one-answer gain would disappear. I’d want more independent scenarios and human grading before claiming an improvement.

## A question I’m still working on

I started with a question about when a model should ask for help. My rubric gave credit for identifying the missing variable. Across the free-generation experiment, **no answer earned the explicit follow-up question label**.

Imagine you ask how much money you made on the stock trade. One assistant says, “Your profit is $20 times the number of shares.” Another asks, “How many shares did you buy?”

I gave them equal credit. Would you do the same if your goal were to finish the calculation in the next turn?

You can [try the bilingual replay](https://github.com/NEmiceKing/LLM-Clarify/blob/main/demo/index.html) by downloading the HTML file and opening it locally. Search for `parking-zh-lure-q1-f1` to inspect the example I started with. I’d welcome a [second opinion on the rubric](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/REVIEW.md) or [another pair of questions](https://github.com/NEmiceKing/LLM-Clarify/issues) where one missing fact makes all the difference.
