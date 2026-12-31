# v0.6 实验课 · 移除一个隐藏方向会怎样？

[完整报告](README.md) · [事先确定的方案](PROTOCOL.md) · [上一课：跨场景线性探针](../v0.5/GUIDE.zh.md)

v0.5 在模型外部训练一个分类器，检查能否从向量里读出“需要追问”。v0.6 在模型内部暂时改变一个向量，检查 Qwen 自己的二选一判断会不会改变。两版提示格式和分数尺度不同，准确率不能直接相减。

## 1　先看一条真的翻转记录

```bash
cd "$HOME/Desktop/Quantitative Finance/LLM-Clarify"
source .venv/bin/activate
python inspect_decision.py courier-zh-synonym-q2-f1
```

问题问的是国际快递费，事实只给了境内包裹数。正确选择是追问国际包裹数量。`base` 代表原模型，`ablate` 代表消融。平均分由 +0.4453 降到 −0.1484，预测也从“追问”变成了“直接回答”。这是消融在 288 道题中唯一改变的判断。

## 2　理解方向和对照

在 [intervene.py](../../intervene.py) 里读 `directions()` 和 `intervention()`。先用 v0.4 的 160 道题各跑两次，交换选项，共得到 320 个第 18 层向量。用需要追问组的平均向量减去可以回答组的平均向量，再缩放到单位长度。第 18 层来自 v0.4 加指令组的探索性峰值，本次实验前已固定。

- `base` 和 `noop` 分别保留原向量、加一个零向量。两者的输出应完全相同。
- `plus` 和 `minus` 分别沿这个方向移动正负两个训练集标准差。
- `ablate` 从当前向量中减去它相对训练均值在这个方向上的投影。其余方向保留。
- `random_plus` 和 `random_ablate` 使用一个随机正交方向做对照。

每次只改回答前最后一个位置的向量，后续层继续正常计算。前向钩子在计算结束后立即移除，不会写入模型权重。

## 3　检查选项顺序

```bash
python inspect_decision.py parking-zh-lure-q1-f1
```

第一轮 A 表示可以回答，B 表示需要追问，先算 B 分数减 A 分数。第二轮换过来，算 A 分数减 B 分数。两轮取平均，非负就判为需要追问。分数并非概率。

停车题明明能算出 60 美元。原模型的两轮分差为 +1.21875 和 −1.734375，平均约为 −0.258，判为可以回答。正向干预后平均变为 +1.000，模型开始要求补充信息。看单个选项顺序会漏掉这种不稳定性。

## 4　离线复算

```bash
python score_interventions.py --output runs/intervention-scores
cat runs/intervention-scores/orders.csv
open runs/intervention-scores/interventions.svg
python -m unittest -v
```

正向干预把总正确数从 147 提升到 159，但它纠正了 25 题，另有 13 题从对变错。这 13 题都来自关键词干扰组。交换 A/B 后，正向干预的判断有 170 题发生变化，原模型只有 24 题。无缓存复测还有一道处于平局边界的题发生翻转。阅读[逐题结果](predictions.csv)时，应同时留意这些限制。

## 5　重新运行模型

若想自己重新实测，请使用空目录。下面的命令需要已经配置好的本机 Qwen 和模型依赖。

```bash
python intervene.py --local-dir .models/qwen --output runs/intervention
python score_interventions.py --source runs/intervention --output runs/new-scores
```

复盘时，把“信息能否被读出”“改变方向是否影响模型选择”“这种变化是否改善回答质量”分开讨论。现有证据支持在特定设置下改变二选一判断。要验证真实回答质量，还需要让模型自由作答并独立评分。

## 6 本次复核（2026-12-29）

41 项单元测试全部通过；从已保存的 logits 重新计算，5 个结果文件与报告中的文件逐字节一致。对 7 个接近边界或消融翻转的结果重新运行无前缀缓存检查，与 margin_checks.csv 完全一致，包括一处平局变为错误。这里验证的是已有运行的数值和评分，并非重新跑完全部 288 个输入，也不是独立数据集上的复现。
