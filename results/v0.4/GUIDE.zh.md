# LLM Clarify v0.4 实验课 · 控制输入长度后，探针还能判断是否需要追问吗？

[英文实验报告](README.md) · [实验方案](PROTOCOL.md) · [v0.3 教程](../v0.3/GUIDE.zh.md)

先看这道题。甲、乙两家公司的股票都以每股 20 美元买入、25 美元卖出，忽略费用、税费和股息。问的是甲公司股票的总利润。

| 给出的信息 | 正确判断 | Qwen 完整输入 |
| --- | --- | ---: |
| 我持有甲公司 12 股。 | 可以回答，利润为 60 美元 | 95 个 token |
| 我持有乙公司 18 股。 | 需要追问甲公司的股数 | 95 个 token |

问题完全相同，两条输入也一样长。用这对题可以检查分类器能否区分“题里有一个股数”和“题里有我需要的股数”。

## 1　先用本机环境看一对题

```bash
cd "$HOME/Desktop/Quantitative Finance/LLM-Clarify"
source .venv/bin/activate
python inspect_pair.py shares-zh-q1
```

如果你刚克隆仓库，在仓库根目录用 `python3.13 -m venv .venv` 创建环境，再激活。查看已有预测只用 Python 标准库。复算探针需要 NumPy，已有 v0.3 环境就可以直接运行。

`matched` 是这次重新训练的探针，`tokens` 只看 token 数，`overlap` 只看事实句和问句的字符重合程度。分类分数小于 0 表示可以回答，大于等于 0 表示需要澄清。第 28 层原题组对上面两条输入的分数分别约为 −0.0505 和 +0.0515，两次都判对了。

## 2　从五个场景扩到二十个

v0.3 靠删句制造信息不足，输入长度本身能拿到 65% 的平衡准确率。这次改写原有五个主题，又添加工资、保险、折旧、用电等 15 个新主题。旧题库和旧结果仍然可以复现。

打开 [scenarios.json](../../data/v0.4/scenarios.json)。每个场景的英文和中文各有五段，依次为背景、事实一、事实二、问题一、问题二。两道题分别需要两条不同的事实。以股票为例，把它们交叉组合。

| 问题 | 甲公司 12 股 | 乙公司 18 股 |
| --- | --- | --- |
| 甲公司的总利润是多少？ | 60 美元 | 追问甲公司的股数 |
| 买入乙公司股票花了多少钱？ | 追问乙公司的股数 | 360 美元 |

每个问题和每个事实都分别搭配过一次“可以回答”和一次“需要澄清”。20 个场景 × 2 种语言 × 2 个问题 × 2 条事实，得到 160 条带事实的问题。再分别用原始提示与附加指令输入模型，共 320 条。

```bash
python matched_cases.py --output runs/matched-data
diff data/v0.4/prompts.jsonl runs/matched-data/prompts.jsonl
diff data/v0.4/key.jsonl runs/matched-data/key.jsonl
```

两条 `diff` 命令都应没有输出。ID 中的 `q1-f2` 表示问题一配事实二，它能泄露标签。模型只接收问题文本，ID 和参考答案单独保存。

## 3　亲自核对等长，提取 28 层

只想用公开向量重算时，直接去第 4 步。重新提取时需要本地 Qwen。新电脑先运行 `python -m pip install -r requirements-hf.txt`，没有本地模型时省略下面的 `--local-dir .models/qwen`，脚本会下载指定版本。

```bash
python extract_matched.py --local-dir .models/qwen --check-only
```

核对输出中的 `160/160 matched pairs` 和 `maximum within-pair gap 0`。这里统计的是 Qwen 加上聊天模板和回答前缀后的实际 token 数。整体长度在 68 到 117 之间，要求相同问题的两个版本等长。脚本不使用补齐或截断。任何一对不匹配，提取就会停止。

```bash
python extract_matched.py --local-dir .models/qwen --output runs/matched-states
python analyze_matched.py --source runs/matched-states --output runs/new-analysis
```

重新提取请换用空目录。Mac GPU 上会得到 `(320, 28, 1536)` 的 FP16 张量。沿用 v0.3 的取值方式，在模型开始回答前，读取每个 Transformer 块最后一个输入位置的输出，共 8,960 个向量。Qwen 本身没有更新权重，也没有生成新的回答。

## 4　用公开向量重新训练探针

```bash
python -m pip install "numpy>=2.1,<3"
python analyze_matched.py --output runs/matched-analysis
open runs/matched-analysis/probes.svg
```

如果环境中已有 NumPy，可跳过安装。重点看 [analyze_matched.py](../../analyze_matched.py) 的 `predict()`。假设把保险场景留作测试，其余 19 个场景的 152 条输入用于训练。保险场景所有中英文和事实变体共 8 条一起测试。轮流留出每个场景，归并 20 轮预测。两种提示、28 个层各自独立训练。

探针沿用 [v0.3 的 ridge()](../../analyze_states.py)，把归一化后的 1,536 个数做加权求和，加上偏置，以 0 为分类阈值。训练时给两类相同总权重。每个提示条件的正负样本各 80 条，所以平衡准确率与普通准确率相同。

![逐层平衡准确率和整对正确率](probes.svg)

先看预先选好的第 28 层。原题判对 115/160，加指令后判对 123/160。只看 token 数的规则必须对同一对输入给出同一判断，而两条的真实标签相反，所以恰好答对 80/160，整对判对的数量为零。

## 5　区分排序和分类

```bash
python inspect_pair.py payroll-en-q1
python inspect_pair.py insurance-en-q2 --condition instruction
open runs/matched-analysis/pairs.svg
```

工资题问白班收入。给白班工时时得分 −0.2675，换成夜班工时后得分升到 −0.0839。虽然缺信息的版本分数更高，两个分数都低于零，结果被统一判为“可以回答”。

![第 28 层配对分数](pairs.svg)

图中的每条竖线连接同一问题的两个版本。菱形高于圆点表示排序正确，绿色线段表示两次判断都正确。两种提示都能排对 79/80 对，只有 35/80 和 43/80 对能同时判对。保险场景的英文问题二是两组里唯一顺序颠倒的一对。

## 6　看旧探针能否迁移

```bash
grep -E '^(matched|transfer),28,' runs/matched-analysis/generalization.csv
grep '^overlap,' runs/matched-analysis/controls.csv
grep '^layer28,' runs/matched-analysis/sensitivity.csv
python -m unittest -v
```

第一条命令只比较 15 个新主题，每种提示共 120 条测试记录。

| 训练数据 | 原题 | 加指令 |
| --- | ---: | ---: |
| `transfer` 只用 v0.3 的 40 条训练，直接测试新主题 | 50.0% | 54.2% |
| `matched` 留出当前主题，用其余 19 个主题训练 | 70.8% | 78.3% |

第二种训练看过其他 14 个新主题。训练规模、标签比例和题目结构同时改变，无法单独估计控制长度造成了多少分数变化。

**还剩什么干扰？** 只看事实句和问句的连续两个字符有多少重合，也能排对 76/80 对。追加检查只保留字符数也完全一致的 44 对，两个第 28 层探针的准确率为 73.9% 和 78.4%，但字符重合对照也能把 44 对全部排对。下一步最有用的检验，是用同义改写减少关键词重复，再加入重复关键词却缺少必要信息的反例。
