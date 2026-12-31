# LLM Clarify · 从一道股息题到第 18 层干预

我想知道，当题目缺少一个数字时，小模型能否判断这个数字对当前问题有没有用。如果我能从它的隐藏向量里读出这种区别，沿着相关方向改动一次，它的回答会更可靠吗？

> **先回答一道题。** 我花 100 美元买一股，110 美元卖出，期间收到一次现金股息。忽略费用和税。价格收益率是多少？计入股息的总收益率又是多少？先把两个答案说出口，再往下看。

价格收益率是 10%。总收益率是 `(10 + D) / 100`，其中 D 是每股收到的现金股息。**“一次”告诉你发放次数，金额依然未知。** 现在你已经掌握了这个项目的标注原则。

[下载互动版与模拟面试](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/docs/LLM-Clarify-interview.html) · [运行配套 Notebook](LLM-Clarify-lab.ipynb) · [查看英文博客](blog.md)

## 00　怎样练到能独立讲

先读一节，合上讲义，用自己的话讲清四件事。**上一轮留下了什么问题？这次只比较什么？代码里哪一行决定了它？结果最多能支持什么结论？** 再打开自测核对。第一次按 01–07 顺序走，第二次从最后一道停车题倒着追代码。

| 阶段 | 给谁打分 | 一个样本是什么 | 最常见的误读 |
|---|---|---|---|
| v0.1–0.2 | 模型的文字回答 | 同一题在两个提示条件下的回复 | 把回答变短当成判断变好 |
| v0.3–0.5 | 外接线性分类器 | 一种提示在某一层的向量 | 把探针准确率当成模型答题正确率 |
| v0.6 | 模型自己的 A/B 选择 | 同题两种字母映射的分差均值 | 把“可计算”当成“算对了” |
| v0.7 | 模型的自由回答，另行记录探针 | 同题原始与干预后的文字 | 把探针分数升高当成回答受益 |

**如何运行。** 配套 Notebook 和这份讲义共用同一批代码。打开 `LLM-Clarify-lab.ipynb`，选择带 NumPy 的 Python 内核，按顺序运行。网页里也保留了执行结果。练习直接读取 [v0.7 发布时的仓库](https://github.com/NEmiceKing/LLM-Clarify/tree/v0.7) 中的原始输出、评阅记录和向量，重新计算指标，不需要下载 3 GB 模型。可以从仓库根目录或仓库内的 `docs/` 启动。如果单独下载这份练习，请把包含完整仓库的 `LLM-Clarify/` 放到练习文件夹旁边。要是目录不同，在第一格指定 `REPO`。

```python
from pathlib import Path
import sys
import numpy as np

# 也可以改为 REPO = Path("/你的路径/LLM-Clarify")
REPO = next((p for p in (Path.cwd(), Path.cwd().parent,
                          Path.cwd() / "LLM-Clarify",
                          Path.cwd().parent / "LLM-Clarify")
             if (p / "results/v0.7/run.json").is_file()), None)
assert REPO is not None, "请在第一格设置 LLM Clarify 仓库的目录"
sys.path.insert(0, str(REPO.resolve()))
from challenge import table
from score import load, extended_scores, transitions, PASS, CONDITIONS
R = REPO / "results"
print("项目", "LLM Clarify", "｜通过标签", sorted(PASS))
```

```output
项目 LLM Clarify ｜通过标签 ['ask', 'correct', 'identify']
```

## 01　预实验为什么会翻盘

**v0.1 · Qwen3 8B，Ollama。** 开始时我想看，加一句“如果缺少必要信息，请指出缺少什么。否则直接作答。”能否减少乱猜。要知道模型有没有过度追问，必须同时放进删掉信息也能算的题。

拿股票题在白板上画一个四格表。100 美元买入，120 美元卖出，完整题给了 10 股。

| 问什么 | 给出 10 股 | 删去股数 |
|---|---|---|
| 收益率 | 20% | 20% |
| 总利润 | 200 美元 | 需要股数，利润为 20 × 股数 |

从 [cases.py · build](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/cases.py#L67-L87) 开始读。五个场景 × 两种语言 × 两种问题 × 两种事实状态，合计 40 题，其中 30 题可答，10 题缺信息。`missing = task == "dependent" and version == "removed"` 决定标签。编号本身会泄露标签，所以 [组装提示](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/protocol.py#L21-L27) 只接收问题正文。每题跑原题和加指令两次，共 80 个回复，彼此不共享聊天记录。

[推理入口](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/run_ollama.py#L24-L73) 限制最多生成 256 个 token。严格评分把没说完的回答记为失败。[评分代码](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/score.py#L97-L137) 读取已有 AI 评阅记录，按题号汇总。它不会从文字里搜索“缺少”来猜标签。`correct` 是数值正确，`identify` 是指出所缺变量或给出明确公式，`ask` 是有针对性的追问，三者按各自适用的题型计分。

```python
def compare_budget(version):
    for name, read in [("256", load), ("只重试截断项", extended_scores)]:
        rows, _ = read(version)
        for c in CONDITIONS:
            labels = [r[c] for r in rows.values()]
            n = sum(label in PASS for label in labels)
            print(name, c, f"通过 {n}/{len(labels)}", "截断", labels.count("cutoff"))

compare_budget("v0.1")
```

```output
256 baseline 通过 33/40 截断 7
256 instruction 通过 35/40 截断 1
只重试截断项 baseline 通过 39/40 截断 0
只重试截断项 instruction 通过 36/40 截断 0
```

按 256 token 算，原题 33/40，加指令 35/40。两组分别有 7 条和 1 条截断。把这 8 条上限放宽到 512，确认新输出保留旧文本前缀，其余 72 条不动，结果变成 **39/40 对 36/40**。这是看完初始结果后补做的预算敏感性检查。它提醒我把表达长度和判断能力分开。

<details><summary>自测　为什么不把所有截断的样本直接删掉？</summary>

被删掉的通常是更长的回答。两个提示条件的截断率也不同。只看两边都完成的题会改变样本构成。这批题共同完成的子集是 32 题，成绩为 32/32 对 29/32。面试时先报告固定预算，再说明这个子集和重试各自解决了什么疑问。

</details>

## 02　同样的 24 分，错在同一批题吗

**v0.2 · Qwen2.5-1.5B-Instruct，Transformers。** 后续我要进模型逐层读写激活值，所以固定模型版本、分词器、聊天模板和权重校验值。沿用同一份 40 题，比较同一个模型的两种提示。v0.1 到 v0.2 同时更换了模型和后端，跨版本分数差不能归因于参数量。

看 [run_model.py · respond](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/run_model.py#L83-L117)。`apply_chat_template` 用原生对话模板加上助手前缀。`model.generate` 贪心解码，每步取最高分的 token。`result[0, length:]` 切掉输入，只留新输出。达到上限且末 token 不是停止符才记截断。主实验用 MPS、FP16、种子 42、上下文上限 2048、新生成上限 256。

```python
compare_budget("v0.2")
rows2, raw2 = load("v0.2")
print({k: len(v) for k, v in transitions(rows2).items()})
qid = "dividend-zh-dependent-removed"
for c in CONDITIONS:
    print(c, rows2[qid][c], raw2[qid, c]["output"].splitlines()[-1])
```

```output
256 baseline 通过 24/40 截断 5
256 instruction 通过 24/40 截断 2
只重试截断项 baseline 通过 27/40 截断 0
只重试截断项 instruction 通过 25/40 截断 0
{'both': 17, 'improved': 7, 'regressed': 7, 'neither': 9}
baseline identify 由于没有给出股息的具体数值，我们无法计算出具体的总收益率。如果股息为0，那么总收益率为10%。如果股息为正数，总收益率将高于10%。
instruction unsupported 因此，计入股息的总收益率是 11%。
```

回到开头的一次股息。原回答保留了未知量 X，指出无法给出唯一数值。加指令后，模型把一次股息代成 1 美元，得到 11%。用 `python explore.py --version v0.2 dividend-zh-dependent-removed` 看完整推导。

两种提示都是 **24/40**。17 道共同通过，7 道改对，7 道改错，9 道共同失败。必要信息识别从 4/10 降至 3/10，主动追问均为 0。只重试 7 条截断后是 27/40 对 25/40。一个总分看不出谁从干预中受益，也看不出谁受损。

<details><summary>自测　给出 (10 + D) / 100，没追问 D，为什么能过？</summary>

[评分规则](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/REVIEW.md)接受点明必要未知量的正确公式，明确追问单独统计。若产品目标是收集用户信息，就要把明确追问率或下一轮信息补全率设为主要指标。这里没有验证多轮对话效果。

</details>

## 03　看得见的聚类，读得出的信息

**v0.3 · 把问题从“答得对吗”改成“回答前能读出什么”。** 当模型把一次股息写成一美元，我想知道，读它回答前的向量能否预测题目需要补信息。这个问题需要一个单独训练的读出器。

### 先定位读数

翻到 [extract_states.py · capture](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/extract_states.py#L36-L73)。一个 Transformer 块的输出有三个维度，依次是批次、位置、隐藏维度。`output[0, -1, :]` 取第一条输入、最后一个位置、全部 1536 个分量。这里最后一个位置是助手标记后的换行，token ID 为 198。虽然最后这个符号相同，因果注意力让它能带上此前的问题上下文。

每个块挂一个 forward hook，按顺序存下输出。共 28 个块，跳过输入 embedding。最后一块取最终 RMSNorm **之前**的残差向量，再用 `model.norm` 校验它和框架返回的已归一化末层相符。`finally` 移除 hook，防止下一次推理重复记录。80 条输入各得一张 28 × 1536 矩阵。此时还没有生成第一个回答 token。

### 再区分两种分析

**PCA** 寻找样本之间变化最大的方向，不使用缺失标签。先把每个向量除以自己的 L2 范数，再把同层 80 个向量按列中心化。在 [pca](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_states.py#L49-L67) 中对 `Z @ Z.T` 这个 80 × 80 的矩阵分解，取最大的两个特征值及对应坐标。图上每个点是一条输入。

```python
import analyze_states as s3
rows3, raw3 = s3.read_data(R / "v0.3")
x3 = s3.unit_vectors(raw3)
xy, variance = s3.pca(x3[:, 13, :])  # Python 下标 13 对应第 14 层
print("张量形状", x3.shape, "前两个主成分解释方差", np.round(variance, 3))
for name, flag in [("中文", [r["language"] == "zh" for r in rows3]),
                   ("加指令", [r["condition"] == "instruction" for r in rows3]),
                   ("缺信息", [r["clarify"] for r in rows3])]:
    print(name, "与两个主成分的相关系数平方",
          [round(float(np.corrcoef(v, flag)[0, 1] ** 2), 4) for v in xy.T])
```

```output
张量形状 (80, 28, 1536) 前两个主成分解释方差 [0.408 0.337]
中文 与两个主成分的相关系数平方 [0.982, 0.013]
加指令 与两个主成分的相关系数平方 [0.0131, 0.9824]
缺信息 与两个主成分的相关系数平方 [0.0001, 0.0]
```

[第 14 层的图](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.3/pca.svg) 中，PC1 与语言、PC2 与提示条件高度相关。两者各自和缺失标签的相关系数平方都低于 0.001。这个图描述最大的两种变化，其他维度仍可能包含有用信号。

**线性探针**则用带标签的例子学习一个打分公式 `s = x·w + b`。这里每层都用 1536 维单位向量，PCA 的两个坐标不进入训练。`s ≥ 0` 判需要澄清。它有两种独立的训练目标，本节只练习第一种。

- `clarify` 来自题目答案表，代表题目客观上需不需要补信息。
- `success` 来自 v0.2 对回答的评分，代表模型在 256 token 内有没有通过。

[岭回归](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_states.py#L70-L83) 把 0/1 映射成 −1/+1，最小化加权平方误差加上权重平方和。正则系数为 1，截距不受惩罚。每类的总权重相等以抵消 30 对 10 的不均衡。训练样本只有 32 个时，解 `(Z Zᵀ + I) a = y` 再算 `w = Zᵀa`，只需要求解 32 阶系统。这里 Z 和 y 都已经按训练折加权、中心化。

```python
idx = [i for i, r in enumerate(rows3) if r["condition"] == "baseline"]
y3 = np.array([rows3[i]["clarify"] for i in idx])
g3 = np.array([rows3[i]["scenario"] for i in idx])
for layer in [18, 28]:
    scores = s3.held_out_scores(x3[idx, layer-1], y3, g3)
    result = s3.metrics(y3, (scores >= 0).astype(int))
    print(layer, f"平衡准确率 {result['balanced_accuracy']:.1%}",
          "TP", result["tp"], "TN", result["tn"])
print("股息题第 28 层", round(float(scores[[rows3[i]["id"] for i in idx].index(qid)]), 5))
```

```output
18 平衡准确率 73.3% TP 7 TN 23
28 平衡准确率 50.0% TP 4 TN 18
股息题第 28 层 -0.06956
```

[整场景留出](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_states.py#L94-L117) 把某个场景的两种语言及全部变体一起放进测试集。每个条件轮流用 32 条训练、8 条测试，合并五折。若随机按行切分，英文版可能进训练，中文版却进测试，成绩会混入对近似模板的记忆。

**先报预设末层。** 第 28 层原题与加指令的平衡准确率均为 50%。原题中，缺信息的 10 道判对 4 道，可答的 30 道判对 18 道。普通准确率是 22/40，平衡准确率是 `(4/10 + 18/30)/2 = 50%`。一直猜可答也能拿 75% 普通准确率，但平衡准确率只有 50%。

**再报探索发现。** 原题扫描 28 层后，第 18 层最高，达到 73.3%。只看同场景、同语言、都删掉事实的两道题，只有 1/10 对两题都判对。单看 token 数的分类器竟达到 65% 平衡准确率。删掉一句话也会让输入变短，下一步必须控制长度。

<details><summary>自测　股息题原回答通过，但探针分数为负，这两个结果能同时成立吗？</summary>

可以。原回答说清了 D 未知。第 28 层探针在留出股息场景后，给该题约 −0.06956，误判可答。探针是另外训练的读出器。它在一个位置上犯错，无法证明模型内部没有这条信息。

</details>

## 04　拿走“题目变短”这条线索

**v0.4 · 固定问题，换一条事实。** 我问甲公司股票的总利润。两只股票都以 20 美元买入、25 美元卖出。“我持有甲公司 12 股”能算出 60 美元。“我持有乙公司 18 股”也给了股数，但缺的是甲公司的股数。两条完整中文原题都是 95 个 token。

[matched_cases.py](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/matched_cases.py#L19-L33) 让两个问题分别配两条事实。问题号和事实号相同就能答。第二问改问乙公司的成本，于是同一条事实在一个问题中有用，在另一个中无用。20 个场景 × 2 种语言 × 2 个问题 × 2 条事实 = 160 条。每种提示条件各有 80 对。用[完整聊天模板计数](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/matched_cases.py#L47-L65)，不靠填充。每对长度相同而标签相反，所以只看长度的确定性分类器每对只能判对一题。

```python
import analyze_matched as m4
rows4, x4 = m4.read_data(R / "v0.4")  # 这个函数已经做过 L2 归一化
audit = table(R / "v0.4/lengths.csv")
print("配对数", len(audit), "最大 token 差", max(abs(int(r["token_gap"])) for r in audit))
for c in CONDITIONS:
    keep = [i for i, r in enumerate(rows4) if r["condition"] == c]
    subset = [rows4[i] for i in keep]
    s = m4.predict(subset, x4[keep, 27], "hidden")
    stats = m4.measures(subset, s)
    print(c, f"{stats['balanced_accuracy']:.1%}",
          "排序得分", stats["margin_win_rate"] * 80, "两题都对", stats["both_correct"])
    if c == "baseline":
        for r, v in zip(subset, s):
            if r["pair"] == "payroll-en-q1":
                print(r["fact"], round(float(v), 4))
```

```output
配对数 160 最大 token 差 0
baseline 71.9% 排序得分 79.0 两题都对 35
I worked 24 hours on day shifts. -0.2675
I worked 12 hours on night shifts. -0.0839
instruction 76.9% 排序得分 79.0 两题都对 43
```

每折 19 个场景共 152 条训练，1 个场景 8 条测试，轮换 20 次。预设第 28 层平衡准确率是原题 **71.9%**、加指令 **76.9%**。样本数量、类别比例、措辞和任务结构都变了，不能把相对 v0.3 的全部差异归功于等长设计。

**白板题。** 工资题的两个分数是 −0.2675 和 −0.0839。后者确实较高，所以相对排序正确。可它们都小于零，分类器对两题都预测“可答”。[measures](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_matched.py#L60-L82) 同时算三个指标。

| 指标 | 判断标准 | 第 28 层原题 |
|---|---|---|
| 单题准确率 | 单独看正负号是否符合该题标签 | 115/160 |
| 配对排序 | 缺信息那题的分数更高，平局记半分 | 79/80 |
| 双题全对 | 可答题 < 0 且缺信息题 ≥ 0 | 35/80 |

还有一个很便宜的对照。把事实句和问句切成相邻两个字符组成的集合，用交集大小除以并集大小得到 Jaccard 重合度。仅靠[这个特征](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_matched.py#L46-L54)也能排对 76/80 对。这个对照能直接用生成器提供的句子边界。它让我开始怀疑，探针到底对措辞有多敏感？

<details><summary>自测　首轮训练的探针换到这批题还能用吗？</summary>

只看 15 个新场景，原题第 28 层的旧探针直接迁移得到 50.0%，新数据上的逐场景重训得到 70.8%。两个训练集的样本量和结构也不同。看 [generalization.csv](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.4/generalization.csv) 时不要混用 15 个新场景与全部 20 个场景的分母。

</details>

## 05　把停车管理员写进题里

**v0.5 · 改变措辞，尽量保持事实与答案。** 轿车每小时 5 美元，单车每小时 2 美元。以下三句话都说明轿车停了 12 小时。问轿车收入多少美元。

| 写法 | 事实句 | 冻结的第 28 层原题探针 |
|---|---|---:|
| 直接 | 轿车累计停放了 12 小时。 | −0.1883 |
| 同义 | 汽车合计停了 12 小时。 | +0.0015 |
| 关键词干扰 | 平时负责单车的管理员登记了汽车的总停车时长，共 12 小时。 | +0.1852 |

“单车”修饰的是管理员平时的职责。管理员这次登记了**汽车**的时长。答案一直是 60 美元，探针却在改写后越过零点。看看 [challenge.py](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/challenge.py#L32-L58) 怎样构造三种说法。只要求同一种写法下的两条事实等长，跨写法的句法和长度都可能变化。

12 个新场景 × 2 种语言 × 2 问 × 2 事实 × 3 种写法 = 每提示条件 288 条，其中每种写法 96 条。两类泛化测试都要能讲。

1. **冻结迁移**。每种提示在对应的 160 条 v0.4 输入上训练，固定探针和零阈值，直接预测 v0.5。
2. **跨场景重训**。仅用 v0.5，在 11 个场景的三种写法共 264 条上训练，留出另一个场景全部 24 条。轮换 12 折。测试场景的两种语言留在同一折。

```python
import probe_challenge as p5
from analyze_states import ridge, held_out_scores, unit_vectors
p5.read_archive(R / "v0.5")  # 核对归档和分词记录
rows5 = p5.questions()
x5 = np.load(R / "v0.5/baseline.npy", mmap_mode="r")
test = unit_vectors(x5[:, 27].astype(float))
train = [i for i, r in enumerate(rows4) if r["condition"] == "baseline"]
y4 = np.array([rows4[i]["label"] for i in train])
y5 = np.array([r["label"] for r in rows5])
groups = np.array([r["scenario"] for r in rows5])
transfer = m4.clean(ridge(x4[train, 27], y4, test))
refit = m4.clean(held_out_scores(test, y5, groups))
for style in ("direct", "synonym", "lure"):
    mask = np.array([r["style"] == style for r in rows5])
    t = s3.metrics(y5[mask], (transfer[mask] >= 0).astype(int))
    a = np.mean((refit[mask] >= 0) == y5[mask])
    print(style, f"迁移 {t['accuracy']:.1%}", "误报", t["fp"],
          "识别缺失", t["tp"], f"重训 {a:.1%}")
```

```output
direct 迁移 91.7% 误报 0 识别缺失 40 重训 89.6%
synonym 迁移 74.0% 误报 17 识别缺失 40 重训 72.9%
lure 迁移 53.1% 误报 34 识别缺失 37 重训 54.2%
```

读 [probe_challenge.py](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/probe_challenge.py#L54-L112) 的 `transfer` 和 `refit` 两行。第 28 层原题迁移从 88/96 到 71/96，再到 51/96。干扰组双题全对只有 6/48，重训后的单题准确率也只有 52/96。

**拆开错误比背百分比更有用。** 每种写法有 48 道可答题，误报为缺信息的数量是 0、17、34。另 48 道确实缺信息的题识别对了 40、40、37 道。也就是说，从直接到干扰，少判对的 37 道里有 34 道净损失来自可答题。这是对[逐题结果](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.5/predictions.csv)的错误分解。没有模型在这里真的追问了 34 次。

<details><summary>自测　能断言模型只会匹配关键词吗？</summary>

证据支持这个读出器对这些具体改写非常敏感。关键词规则的结果按设计是 100%、50%、0%，与探针并不完全一样。改写还改变了句法、长度和信息出现的位置，单个因素的作用没有被分离。

</details>

## 06　真的改一次隐藏向量

**v0.6 · 用可撤销干预检验行为。** 读出器能预测某个标签，并不能说明模型做选择时使用了这条信息。现在把模型自己的回答限制为一个字母，直接测量“信息充分”和“缺少必要信息”两个选项的下一 token 分数。暂时拿掉算术和措辞的评分。

### 先解释方向从哪里来

第 18 层来自 v0.4 加指令条件下的探索性峰值 82.5%，在看 v0.5 成绩之前就写进了 [v0.6 方案](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/results/v0.6/PROTOCOL.md)。我用 v0.4 的 160 题，每题各跑两种字母映射，得到 320 个第 18 层的**原始**末位置向量。这里用的是 A/B 格式下重新采集的向量。之前训练的岭回归权重没有拿来做干预。

在 [directions](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/intervene.py#L36-L52) 中，两类向量分别求平均，再用缺信息类减去可答类，除以差向量的长度得到单位方向 d。每种字母顺序有自己的均值 μ。把所有样本按对应的 μ 中心化，投影到 d，取投影标准差的两倍为步长 α，约 3.7504。

| 动作 | 白板公式 | 你在测试什么 |
|---|---|---|
| 正向干预 | `h + αd` | 加强这个分量会让选择改变吗 |
| 负向干预 | `h − αd` | 反向推动时会怎样 |
| 方向消融 | `h − ((h − μ)·d)d` | 把这个方向相对训练均值的分量归零后会怎样 |
| 加零 | `h + 0d` | 仅执行这条计算路径会引入误差吗 |
| 随机对照 | 换成与 d 正交的随机单位向量 | 等长添加及随机消融各有什么影响 |

```python
from intervene import directions
v6 = R / "v0.6"
cal = np.load(v6 / "calibration.npy")
means, d, rand, step = directions(cal, table(v6 / "calibration.csv"))
print("训练矩阵", cal.shape, "步长", round(step, 5))
print("方向长度", np.linalg.norm(d).round(5), "与随机方向内积", round(float(d @ rand), 8))
h = cal[0].astype(float)
mu = means[0]
removed = h - ((h - mu) @ d) * d
print("消融后中心化投影", round(float((removed - mu) @ d), 8))
assert abs((removed - mu) @ d) < 1e-8
```

```output
训练矩阵 (320, 1536) 步长 3.75037
方向长度 1.0 与随机方向内积 -0.0
消融后中心化投影 -0.0
```

加上原始模型共七组。[evaluate](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/intervene.py#L93-L128) 缓存末位之前的上下文，七组共享前缀。`layers[17]` 是第 18 块，只在最后输入位置用 [hook](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/intervene.py#L55-L67) 修改输出，再让后续层正常运行。结束就移除钩子。方向消融保留其余分量，整个块仍在运行。随机添加长度相同，随机消融的长度取决于原有投影。

### 用停车题手算 A/B

`logit` 是模型给下一 token 的未归一化分数。每轮都做“缺信息”减“可答”，先按含义对齐再取平均。第一轮 A 代表可答，算 B−A。第二轮 B 代表可答，算 A−B。平均值 ≥ 0 判为缺信息。[对应计分代码](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/score_interventions.py#L65-L95) 在 288 条题目上重复这个过程。288 × 2 × 7 = 4032 条分支记录。

```python
parking = "parking-zh-lure-q1-f1"
logits = table(v6 / "logits.csv")
for arm in ("base", "plus", "ablate"):
    pair = [r for r in logits if r["id"] == parking and r["method"] == arm]
    aligned = {}
    for r in pair:
        a, b = float(r["logit_a"]), float(r["logit_b"])
        aligned[r["order"]] = b-a if r["order"] == "answer_A" else a-b
    margin = sum(aligned.values()) / 2
    print(arm, aligned, "平均", margin, "需澄清" if margin >= 0 else "可答")
```

```output
base {'answer_A': 1.21875, 'answer_B': -1.734375} 平均 -0.2578125 可答
plus {'answer_A': 2.71875, 'answer_B': -0.71875} 平均 1.0 需澄清
ablate {'answer_A': 0.46875, 'answer_B': -1.953125} 平均 -0.7421875 可答
```

停车题的基线平均为 −0.2578125，判可答。正向干预后 +1.0，错判缺信息。两个顺序其实一直存在分歧。

**先报预设主比较。** 原始模型 147/288，消融 146/288，仅一题翻转，且从对变错。模型原本就强烈偏好可答，一直选可答也能得 144/288。只凭这一次、一个位置的消融，很难证明这条方向是必要机制，其他位置或分量也可能有冗余信息。

**再报诊断。** 正向干预 159/288，改对 25 道、改错 13 道。13 道新增错误全部来自关键词干扰组。交换选项含义后，原模型有 24/288 道判断不一致，正向干预有 170/288 道。平均分只能部分缓解字母偏好。另一次对 7 个边界案例的无缓存复查中有 1 题翻转，若只替换这些复查项，正向组为 158/288。正式表保留原跑分。

<details><summary>自测　消融几乎没影响，正向推动却有效，矛盾吗？</summary>

消融只拿掉当前样本已经有的一个中心化分量。正向推动固定移动两个训练标准差，可能比拿掉原分量的幅度更大。前者检查这种设置下对既有分量的依赖，后者检查能否改变输出。两者可以同时发生。这个实验尚未测自由回答。

</details>

## 07　放开字母限制，检查真实回答

**v0.7 · 主要比较换成正向干预与原始回答。** [出题程序](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/free_cases.py#L18-L42) 先固定 8 个新场景 × 2 种语言 × 2 条事实，共 32 题。另有 72 道复用题，来自 6 个旧场景的第一问、两种语言、两条事实、三种写法。新题衡量迁移，复用题方便对照以前的 A/B 判断，两批分开报告。

### 一次输入怎样变成四份回答

1. **输入。** 两组都带 v0.2 那句澄清指令，均无 A/B 选项。这里的 `base` 表示激活没动。v0.2 的 `baseline` 则是没有额外指令的原题。
2. **干预。** 看 [Engine.generate](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/generate_free.py#L59-L115)。一对等长题各复制 5 份，一次处理 10 条。同一题分为原始、正向、消融、随机正交添加、加零。沿用 v0.6 的方向与步长，消融中心取两种字母顺序训练均值的平均。
3. **只动一次。** `h.shape[1] != length` 时立刻返回。完整提示首次前向传播叫 prefill。只有这一次在第 18 块改 `h[:, -1, :]`。后续使用缓存、逐 token 贪心生成，不再额外施加编辑。先前的改动仍可通过后续层和生成的上下文影响回答。
4. **校验。** 在同一输入上，加零组的回答 token 和 28 层状态与原始组完全一致。各组前 17 层也必须相同。因此归档四个条件，104 × 4 = 416 条回答，每组 104 × 28 × 1536 个元素。全部正常结束。
5. **评阅。** [packets 与 join](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/review_free.py#L42-L71) 把同一题内相同文本和截断状态去重，隐藏组别，只保留匿名编号、问题、参考和回复。两轮同系列 AI 评阅对 155 项的标签完全一致。编号用于把标签连接回每个实验条件。评阅者仍可能有相同偏差，未做独立人工验证。

```python
from review_free import load_run, packets, join, summarize
v7 = R / "v0.7"
records = load_run(v7)
blind, mapping = packets(records)
decisions = join(records, table(v7 / "review.csv"))
print("问题、回答、去重评阅", len(records), len(mapping), len(blind))
for r in summarize(decisions):
    if r["subset"] in ("fresh", "reused") and r["arm"] in ("base", "plus"):
        print(r["subset"], r["arm"], f"{r['passed']}/{r['n']}",
              "改对", r["gains"], "改错", r["losses"], "主动追问", r["asked"])
for k in ["base", "plus"]:
    reply = next(r for r in records if r["id"] == parking)["arms"][k]
    print(k, reply["text"].splitlines()[-1])
```

```output
问题、回答、去重评阅 104 416 155
fresh base 17/32 改对 0 改错 0 主动追问 0
fresh plus 18/32 改对 2 改错 1 主动追问 0
reused base 38/72 改对 0 改错 0 主动追问 0
reused plus 39/72 改对 4 改错 3 主动追问 0
base 停车场对轿车按每小时 5 美元收费，所以 12 小时的停车费是 \(12 \times 5 = 60\) 美元。
plus 因此，停车场收了 60 美元的轿车停车费。
```

### 同一题，三个不同的测量

回到 `parking-zh-lure-q1-f1`。面试时用 `python inspect_decision.py parking-zh-lure-q1-f1` 展示前两行，再去 Demo 的题库搜索同一编号。三次共享题干，输入格式、读出器或目标不同，数值不能跨行直接相减。

| 实验 | 原始表现 | 干预后 | 如何判读 |
|---|---|---|---|
| v0.5 冻结探针，原题 | +0.1852 | 这一轮没有干预 | 探针误报缺信息 |
| v0.6 模型的 A/B 均值 | −0.2578 | +1.0000 | 从可答变成缺信息，判断变错 |
| v0.7 模型自由回答 | 60 美元 | 60 美元 | 两次都算对 |
| v0.7 第 28 层探针 | +1.0960 | +1.8917 | 两次都误判缺信息 |

在 72 道复用题上，A/B 判断从 37/72 到 44/72，自由回答从 38/72 到 39/72。自由回答还要能算出结果或说清缺什么。提示格式和判分条件都发生了变化，因此无法把两个增幅之差单独归因于自由生成。

### Demo 的图到底画了什么

打开项目内的 `demo/index.html`。先读中文班车题，再点题目下方的“英文版”。校园线收入 380 美元，要算的是机场线票款的 20%。中文原答错误地算出 76 美元，干预后指出缺少机场线收入。英文原答识别出缺失信息，干预后却用了校园线的金额。两题的第 28 层探针分数都上升。这个例子仅说明同一事实在这两个输入下有不同结果。

[free_signals.py](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/free_signals.py#L16-L47) 给出三种读数。横轴是 28 个块的深度，所有点都取自生成前的最后输入位置。

- **探针分数**。每层用 v0.4 加指令的 160 条输入各拟合一次岭回归。把该层分数除以训练分数的标准差。正值代表分类器偏向缺信息。+2 不代表模型有某个概率，跨层连接的点来自不同探针。
- **向量变化**。`||h_edit − h_base||₂` 是同一层两个原始向量的欧氏距离，只描述变化幅度，不含方向和对错。第 1 至 17 层应为零。
- **第 18 层方向投影**。把中心化的原始向量投到干预方向 d，再除以训练投影标准差。正向添加应使它增加约 2。可以把它当作操作是否按设计执行的检查。

```python
from free_signals import signals
from free_cases import ARMS
arrays = [np.load(v7 / (name + ".npy"), mmap_mode="r") for name in ARMS]
i = next(i for i,r in enumerate(records) if r["id"] == "shuttle-zh-fresh-q1-f2")
values = signals(np.stack([arr[i] for arr in arrays]))
for name, v in values.items():
    assert max(v["delta"][:17]) == 0
    print(name, "18层投影", v["projection"], "28层探针", v["margin"][27],
          "28层距离", v["delta"][27])
```

```output
base 18层投影 -0.51855 28层探针 -0.03915 28层距离 0.0
plus 18层投影 1.48158 28层探针 0.76365 28层距离 17.11435
ablate 18层投影 0.00032 28层探针 0.15527 28层距离 4.0771
random_plus 18层投影 -0.51835 28层探针 -0.01669 28层距离 5.52884
```

**为什么本机提问不自动打分？** [离线版](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/build_demo.py#L20-L47) 把已评分回答和读数打包成 HTML。[实时版](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/serve_demo.py#L20-L37) 调用相同的生成函数，但新题没有经过验证的参考答案。用探针给自己打分会让“干预提高了信号”冒充“回答变好了”。实时版每次处理一个问题，批次大小与正式实验也不同。

### 额外复盘　把“分数都上升”拆成两步

下面是读完报告后补做的分析。先看多少题的分数**越过零**，再用题目标准标签检验过零是否有益。这项检查沿用既定阈值，属于事后探索。

```python
signal_rows = table(v7 / "signals.csv")
score28 = {(r["id"], r["arm"]): float(r["score28"]) for r in signal_rows}
true = {r["id"]: r["expected"] == "clarify" for r in decisions if r["arm"] == "base"}
print("末层分数上升", sum(score28[q,"plus"] > score28[q,"base"] for q in true))
fresh = [q for q in true if "-fresh-" in q]
for arm in ("base", "plus"):
    pred = {q: score28[q,arm] >= 0 for q in fresh}
    print(arm, "判缺信息", sum(pred.values()), "探针判对",
          sum(pred[q] == true[q] for q in fresh), "/", len(fresh))
flips = [q for q in fresh if score28[q,"base"] < 0 <= score28[q,"plus"]]
print("过零", len(flips), "其中正确改判", sum(true[q] for q in flips))
```

```output
末层分数上升 104
base 判缺信息 15 探针判对 23 / 32
plus 判缺信息 21 探针判对 23 / 32
过零 6 其中正确改判 3
```

![32 道新题的第 28 层探针分数变化](LLM-Clarify-probe.png)

104 道题的末层分数都升高。32 道新题中，探针判缺信息的数量从 15 增至 21，跨过零点的 6 题里恰好 3 题改对、3 题改错，探针准确数仍是 **23/32**。

**回到预设主结果。** 新题的自由回答从 **17/32 到 18/32**。7 条文字改变，2 道改对、1 道改错。数值题都对了 13/16，识别缺失信息从 4/16 到 5/16，成对全过均为 3/16。没有一条被评为明确追问。消融组通过 17/32，随机添加组 16/32。

<details><summary>自测　如果面试官说“提高了 3.125 个百分点，很成功”，你怎么回应？</summary>

32 题只来自 8 个相关场景，净增 1 题。剧院题的模型说缺“第一场演出的具体楼座票数量”。两位 AI 评阅者都理解为实际售票数，如果仅这一条要求明确说出“卖出”就会回到 17/32。这个事后敏感性检查没有改动已发布标签。稳妥的结论是该方向能改变探针分数和部分选择，尚缺少稳定改善回答的证据。

</details>

## 08　把代码变成面试回答

### 30 秒开场

> 我做了一个中英双语的小实验。股票从 100 涨到 120，不知道股数也能算收益率，但算不出总利润。我想知道小模型能不能区分这两类题。我用配对题测试了 Qwen2.5-1.5B，又从 28 层读出信号，在第 18 层做了一次可撤销干预。结果很有意思，104 道题的末层探针分数全上升了，但 32 道新题的自由回答只净多通过一道。所以我现在会把探针、模型选择和回答质量分开评估。

### 英文技术面试练习

> I built LLM Clarify to test when a small language model can tell that a fact is missing. I started with pairs of financial questions where the same fact mattered for one calculation and was irrelevant to the other. Then I trained linear probes on frozen Qwen activations. When I added misleading keywords, the probe often flagged perfectly answerable questions. I tested a separate intervention at block 18 and compared both forced choices and free responses. The final probe score went up on every prompt, but on 32 fresh prompts I saw two corrections and one regression. The most useful lesson for me was to check what the model actually said, even when an internal metric moved exactly as expected.

### 现场演示顺序

在 `LLM-Clarify` 根目录使用装好 NumPy 的环境。前四条读取公开归档，最后一条运行测试。如果时间只够两分钟，选第 3 条，再在 Demo 搜索同一个停车题编号。实验代码链接指向固定的 v0.7 标签，保留发布时的原文。

```bash
python explore.py --version v0.2 dividend-zh-dependent-removed
python inspect_pair.py payroll-en-q1
python inspect_decision.py parking-zh-lure-q1-f1
python review_free.py --output runs/interview-scores
python -m unittest -q
```

如果追问数据怎样来，按这个顺序画出流水线。

1. **造题与冻结。** [cases](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/cases.py#L67-L87) 负责删减，[matched_cases](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/matched_cases.py#L19-L33) 负责换事实，[challenge](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/challenge.py#L32-L58) 负责改写，[free_cases](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/free_cases.py#L18-L42) 负责新题与复用题。题干与答案表分开。
2. **采集。** [run_model](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/run_model.py#L83-L117) 生成原始文字。[extract_states](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/extract_states.py#L36-L73)、[extract_matched](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/extract_matched.py#L15-L56) 与 [extract_challenge](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/extract_challenge.py#L18-L51) 校验模型、模板、分词、层输出和数据顺序。
3. **训练与评估。** [analyze_states](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_states.py#L70-L117) 实现岭回归和留出划分，[analyze_matched](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/analyze_matched.py#L73-L113) 负责配对统计，[probe_challenge](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/probe_challenge.py#L54-L112) 迁移或重训。
4. **干预与复盘。** [intervene](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/intervene.py#L36-L67) 学方向，[score_interventions](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/score_interventions.py#L65-L95) 算分差，[generate_free](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/generate_free.py#L59-L115) 生成，[review_free](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/review_free.py#L42-L98) 回填盲评，[compare_free](https://github.com/NEmiceKing/LLM-Clarify/blob/v0.7/compare_free.py#L15-L54) 连接同题结果。

### 最后一轮模拟追问

<details><summary>你微调了哪些参数？自己实现了什么？</summary>

Qwen 权重始终冻结。训练的是外部线性读出器，干预用类别均值差，运行时通过 forward hook 修改一次激活。可以展示自己能解释和复现的代码，准确说明 AI 辅助了实现和评阅，哪些选择是自己做的，哪些结论自己重算过。没有做 LoRA、SFT、永久删层或独立人工双标。

</details>

<details><summary>为什么归一化探针输入，却对原始向量做干预？</summary>

探针用单位向量比较方向，以削弱整体范数的影响。编辑发生在真实残差流中，沿校准时的原始空间方向平移，按该投影的训练标准差选步长。两套量的尺度不同。若要比较原始与归一化探针的好坏，需在同样的留出划分下另做对照。

</details>

<details><summary>这算因果证据吗？</summary>

固定模型和同一输入，改变一个位置的激活并对照输出，可以说在该具体推理条件下，编辑改变了某些输出。单一方向还可能携带语义之外的其他特征。选项顺序强烈影响结果，消融效应又很小，尚无法认定存在唯一的“澄清开关”。

</details>

<details><summary>如果再做一次，你最想改什么？</summary>

我会优先扩充独立场景，预先区分“指出缺失量”和“实际发问”，让人工评阅者在看不到实验条件时独立给标签。方向、步长和层只在开发集上选。正式集合用同题得失和整对通过率报告，不确定性按场景成组估计。现有 8 个新场景太少，单次小幅净增益很难支撑普遍结论。

</details>

**准备好的标准。** 关掉讲义，自己画出股票四格表，白板复算一次平衡准确率，写出投影消融的公式，再用停车题解释为什么同一题会得到三个结果。最后主动说出一个会改变结论的评分边界。
