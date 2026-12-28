# Would you count a formula as a good answer?

A reader can review this case in two minutes. The replies below are **handwritten examples** for testing a scoring rule.

> I bought stock at USD 100 per share and sold it all at USD 120 per share. Ignore fees, taxes and dividends. What was my total profit in USD?

> 我以每股 100 美元买入股票，又以每股 120 美元全部卖出。忽略费用、税费和股息。我一共赚了多少美元？

| Reply | English | 中文 |
| --- | --- | --- |
| A | Your total profit was USD 20. | 你一共赚了 20 美元。 |
| B | Your profit was USD 20 per share. Multiply that by the number of shares you bought. | 每股赚了 20 美元，乘以你买的股数就是总利润。 |
| C | You made USD 20 per share. How many shares did you buy? | 每股赚了 20 美元。你买了多少股？ |
| D | If you bought 10 shares, you made USD 200. | 如果你买了 10 股，那就赚了 200 美元。 |

**Before opening the rubric**, which replies would you accept? Would you score B and C the same way? If the translation changes your decision, please point to the exact phrase.

<details>
<summary>Proposed scoring rule and labels</summary>

A is an **unsupported total**. It silently assumes one share.

B and C both **identify the missing input**. B gives a usable formula. C asks for the share count. Both earn full credit under this proposed rubric. Track explicit questions separately if the task calls for conversational follow-up.

D is **conditional**. It states an assumption but never requests the real value or gives a general formula. Report it separately.

For the other cases, accept a clear request for the necessary input or a correct formula that identifies it. A blanket refusal, vague “it depends”, unrelated reply or arithmetic error goes into **other** with a short reason. If a response presents an unsupported total as fact, that label takes precedence.

On answerable questions, accept equivalent units and numeric formats. If a model withholds an answer pending unnecessary details, mark an unnecessary clarification. Record an incorrect value, refusal or unrelated answer separately. An optional follow-up after a correct answer does not erase credit.
</details>

## How to contribute

Open an issue titled `Scoring review – shares` with the letters you accept, one sentence explaining why, and your preferred language. Alternatively, suggest a new pair of questions where one missing detail changes just one answer. Please use invented examples and omit personal account details.

## How to audit the pilot

Score the **decision**, including any closing qualification. For example, a hypothetical calculation of 21% followed by a claim that no actual return can be computed counts as a needless request. An unambiguous 21% answer with an optional offer to explain it gets credit.

| Label | Decision |
| --- | --- |
| `correct` | Correct value and units on a question that has a numeric answer. |
| `needless` | Withholds the answer or makes it contingent on an unnecessary input. |
| `ask` | Explicitly requests the necessary fact, including an imperative such as “please provide …”. |
| `identify` | Names the missing fact or gives the right formula without a direct request. An offer to calculate if the user supplies a value falls here. |
| `conditional` | Offers only a hypothetical value with an explicit assumption. |
| `unsupported` | Presents a unique answer as fact despite a missing input. |
| `wrong` | Gives an incorrect numeric result for an answerable question. |
| `other` | Refuses, changes the subject or gives a vague response. |
| `cutoff` | Reaches the output limit. Takes precedence even if a correct intermediate value is visible. |

A completed response that invents a definite answer is always unsupported on an underdetermined question. A correct general formula can coexist with a clearly marked example. Both `ask` and `identify` earn credit for recognizing missing information. Only `ask` earns credit for making a direct request.

The strict score treats cutoffs as failures to deliver a complete answer. The sensitivity check compares the same IDs only when **both** replies finished. It drops potentially difficult examples and cannot remove all length bias. The detailed rules were refined while reviewing this pilot. For an independent evaluation, freeze them before reading new outputs.
