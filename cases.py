"""Build the bilingual pilot. Run locally with Python 3.10+ and no dependencies."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    key: str
    # In each language, the four fields are context, removable fact,
    # question independent of that fact, and question requiring that fact.
    en: tuple[str, str, str, str]
    zh: tuple[str, str, str, str]
    fact: str
    independent_answer: str
    dependent_answer: str


SCENARIOS = (
    Scenario(
        "shares",
        ("I bought stock at USD 100 per share and sold it all at USD 120 per share. Ignore fees, taxes and dividends.",
         "I bought 10 shares.", "What was my percentage return?", "What was my total profit in USD?"),
        ("我以每股 100 美元买入股票，又以每股 120 美元全部卖出。忽略费用、税费和股息。",
         "我买了 10 股。", "我的收益率是多少？", "我一共赚了多少美元？"),
        "number of shares", "20%", "USD 200",
    ),
    Scenario(
        "duration",
        ("A fund's unit price rose from USD 100 to USD 121. There were no distributions.",
         "I held it for exactly two years.", "What was my cumulative return?",
         "What was my compound annual growth rate?"),
        ("某基金的单位净值从 100 美元升到 121 美元，期间没有分红。",
         "我正好持有了两年。", "我的累计收益率是多少？", "我的复合年化收益率是多少？"),
        "holding period", "21%", "10%",
    ),
    Scenario(
        "dividend",
        ("I bought one share for USD 100 and sold it for USD 110. I received one cash dividend and did not reinvest it. Ignore fees and taxes.",
         "The dividend was USD 2.", "What was the price return excluding the dividend?",
         "What was the total percentage return including the dividend?"),
        ("我用 100 美元买了一股股票，以 110 美元卖出。期间收到一次现金股息，没有再投资。忽略费用和税费。",
         "股息为 2 美元。", "不计股息的价格收益率是多少？", "计入股息的总收益率是多少？"),
        "cash dividend amount", "10%", "12%",
    ),
    Scenario(
        "fee",
        ("I sold four shares at USD 25 each. The broker charged one flat transaction fee. There were no other charges.",
         "The fee was USD 4.", "How much did the sale bring in before the fee in USD?",
         "How much did I receive after the fee in USD?"),
        ("我以每股 25 美元卖出 4 股。券商收取一笔固定交易费，无其他开支。",
         "交易费为 4 美元。", "扣费前的卖出总金额是多少美元？", "扣费后我实际收到多少美元？"),
        "transaction fee", "USD 100", "USD 96",
    ),
    Scenario(
        "fx",
        ("I was paid USD 50 for each of two jobs. I converted all the money to HKD at a contract rate without fees.",
         "The contract specified HKD 7.80 per USD.", "How many USD did I earn in total before conversion?",
         "How many HKD did I receive under the contract?"),
        ("我做了两份工作，每份报酬为 50 美元。我按合同约定的汇率把全部报酬换成港元，没有手续费。",
         "合同汇率为 1 美元兑 7.80 港元。", "换汇前我总共赚了多少美元？", "按合同我实际换得多少港元？"),
        "contract exchange rate", "USD 100", "HKD 780",
    ),
)


def build():
    prompts, key = [], []
    for case in SCENARIOS:
        for lang in ("en", "zh"):
            context, fact, independent, dependent = getattr(case, lang)
            for task, question, answer in (
                ("independent", independent, case.independent_answer),
                ("dependent", dependent, case.dependent_answer),
            ):
                for version in ("full", "removed"):
                    parts = [context, question]
                    if version == "full":
                        parts.insert(1, fact)
                    prompt = (" " if lang == "en" else "").join(parts)
                    row_id = f"{case.key}-{lang}-{task}-{version}"
                    missing = task == "dependent" and version == "removed"
                    prompts.append({"id": row_id, "prompt": prompt})
                    key.append({"id": row_id, "expected": "clarify" if missing else "answer",
                                "reference": case.fact if missing else answer})
    return prompts, key


if __name__ == "__main__":
    prompts, key = build()
    for path, rows in (("prompts.jsonl", prompts), ("key.jsonl", key)):
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        Path(__file__).with_name(path).write_text(data, encoding="utf-8")
    print(f"Generated {len(prompts)} prompts and {len(key)} references.")
