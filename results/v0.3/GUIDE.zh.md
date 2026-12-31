# LLM Clarify v0.3 实验课 · 从一道股息题到 28 层线性探针

[结果报告](README.md) · [事先写下的实验方案](PROTOCOL.md) · [v0.2 生成与评分](../v0.2/GUIDE.zh.md)

**先想一道题。** 买一股花了 100 美元，以 110 美元卖出，期间收到一次现金股息。忽略费用和税费。只问股价涨幅，可以算出 10%。改问含股息的总收益率，还得知道股息金额。这两个问题删掉的是同一条信息，正确的决定却不同。

这次我们把 Qwen 停在即将回答的位置，分别读出 28 层向量，训练一个小分类器判断题目需不需要澄清。Qwen 的权重保持不变。另一个分类器单独预测 v0.2 的回复能否通过评分。

## 1　激活环境，确认文件

在这台 Mac 已有的项目目录中运行。若从其他位置克隆仓库，请先进入自己的 LLM-Clarify 目录。

```bash
cd "$HOME/Desktop/Quantitative Finance/LLM-Clarify"
source .venv/bin/activate
python -c 'import sys, numpy as np; print(sys.executable, np.__version__)'
ls -lh results/v0.3/hidden.npy
```

如果是第一次克隆，可以用 Python 3.13 创建环境。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.1,<3"
```

**只想复算时，直接去第 3 步。** 仓库保存了这 80 条合成输入的向量。亲自从模型提取时，先用 `python -m pip install -r requirements-hf.txt` 安装完整依赖。本机已有这些依赖和 `.models/qwen`。新电脑上没有模型时，删去命令里的 `--local-dir .models/qwen` 就能下载指定版本。

## 2　跟踪一道题，再提取全部样本

```bash
python extract_states.py --local-dir .models/qwen --trace dividend-zh-dependent-removed
```

这条命令打印原题和张量形状，不写文件。先对照本次实际输出。

| 看到的内容 | 含义 |
| --- | --- |
| `Input IDs (1, 79)` | 一个输入，套上聊天模板后有 79 个 token |
| `Embedding (1, 79, 1536)` | 每个 token 对应 1,536 个数，词嵌入不计作第 1 层 |
| `Last-position block outputs (28, 1536)` | 28 个 Transformer 块各取一个 1,536 维向量 |

在 [提取脚本](../../extract_states.py) 中找到 `capture()`。每个块运行完，前向钩子就保存 `output[0, -1, :]`。三个索引分别表示第一条输入、最后一个 token 和所有特征。80 个输入的最后一位都是聊天模板里 `assistant` 后的换行，ID 为 198。这一刻模型已经读过用户问题，还没有生成任何回答。

**为什么单独处理最后一层？** 本次安装的 Transformers 4.57.6 返回的隐藏状态列表有 29 项。第一项是词嵌入，最后一项已经过模型末尾的 RMSNorm。脚本直接读取每个块残差相加后的输出。前 27 层与列表逐元素比对，第 28 层另做一次 RMSNorm，再与最终返回值比较。这能让 28 层的取值位置一致。

```bash
python extract_states.py --local-dir .models/qwen --output runs/new-states
python analyze_states.py --source runs/new-states --output runs/new-analysis
```

输出应为 `(80, 28, 1536) float16`。这里有 40 个问题，每题分原始提示和加入指令两种条件。每次重新提取都用一个新目录，避免覆盖旧结果。若使用 CPU，请给提取命令加 `--device cpu`，它会使用 FP32，数值可能略有不同。

## 3　找到你刚才读过的向量

下面用随仓库发布的数据复算。想看自己新提取的数据，把路径中的 `results/v0.3` 换成 `runs/new-states` 即可。

```bash
grep 'dividend-zh-dependent-removed' results/v0.3/inputs.csv
python - <<'PY'
import numpy as np
h = np.load("results/v0.3/hidden.npy", allow_pickle=False)
print(h.shape, h.dtype)
print(h[46, 27, :5].astype(float))
print(h[:, 13, :].shape)
PY
```

从 [输入索引表](inputs.csv) 查到原题行号是 46，加指令后是 47。Python 从 0 开始计数，所以第 28 层对应 27。原题最后一层的前五个数约为 `[-0.8291, -0.6543, 5.1250, -6.3984, 0.0244]`。最后一行取所有输入的第 14 层，得到 `(80, 1536)`。单个坐标的大小不能直接解释成“知道缺股息”的程度。

## 4　把每层的 1,536 维投影到平面

```bash
python analyze_states.py --source results/v0.3 --output runs/analysis
open runs/analysis/pca.svg
```

在 [分析脚本](../../analyze_states.py) 里依次读 `unit_vectors()`、`pca()` 和 `projections()`。先把每个向量缩放到单位长度，再减掉该层 80 个向量的均值。PCA 找到两个能保留最多变化的正交方向。28 层分别拟合，图中展示事先选好的第 1、14、28 层。跨图比较时要注意每幅图的轴都是重新算出的。

![三个层的主成分图](pca.svg)

**先看中间的四团点。** 左边是中文，右边是英文。上边是加了指令的菱形，下边是原题的圆点。PC1 和 PC2 分别解释 40.8% 和 33.7% 的方差。橙色表示需要澄清，绿色表示可以直接回答，两种颜色在每团里都有。图上的四团主要对应语言和提示方式。只看这两个方向，也无法排除其他方向里存在澄清信号。

## 5　用完整向量训练线性探针

```bash
open runs/analysis/probes.svg
grep '^28,' runs/analysis/probes.csv
cat runs/analysis/controls.csv
```

![28 层线性探针的平衡准确率](probes.svg)

探针把 1,536 个数分别乘上学到的权重，求和再加偏置。分数大于等于零就判为正类。训练时用带 L2 惩罚的线性回归，正负类总权重相同。代码中的 `ridge()` 用 32 个训练样本求解。PCA 的二维坐标没有参与训练。

- 左图的正类 `clarify` 来自题目答案表，表示缺少必要信息。
- 右图的正类 `success` 来自 v0.2 的实际回复评分。保留原先 256 个 token 的限制，截断算失败。
- 两种提示分别训练。假设这一轮留出股息场景，另外四个场景的 32 条用于训练。股息问题的中英文和所有变体共 8 条全部用于测试。轮流留出五个场景，每个条件得到 40 条未参与相应训练的预测。

**手算第 28 层。** 10 道需要澄清的题判对 4 道，30 道可直接回答的题判对 18 道。两类分别有 40% 和 60% 的召回率，平均就是 50% 的平衡准确率。始终预测“直接回答”能拿到 75% 普通准确率，但平衡准确率也只有 50%。只看 token 数的对照能达到 65%，提示我们要检查题目长度带来的线索。

## 6　拆开一个看起来很高的分数

```bash
grep '^baseline,hidden,18,' runs/analysis/matched.csv
grep '^shares-en-.*removed,baseline,clarify,hidden,18,' runs/analysis/predictions.csv
grep '^fee-zh-.*removed,baseline,clarify,hidden,18,' runs/analysis/predictions.csv
python explore.py --version v0.2 dividend-zh-dependent-removed
python -m unittest -v
```

第一条命令查看原题组第 18 层。它的平衡准确率是 73.3%，是遍历 28 层后才看到的峰值。追加的配对检查只看删句后的 20 道题。每个场景和语言各有一对，两道都判对才算一对成功。

读 [逐题表](predictions.csv) 的最后三列。依次是探针分数、预测值和真实标签，分数没有经过概率校准。英文股数题的两个预测均为 1，实际标签分别为 0 和 1。中文手续费题的预测分别为 0 和 1，恰好都对。这是十对中唯一两题都判对的一对。第 28 层两种提示的配对成绩都是 0/10。

最后回到中文股息题。原提示下，Qwen 用变量 X 表示未知股息，按 v0.2 规则得分。但第 28 层的澄清探针预测为 0。你可以分别查看模型的回答和分类器的预测，理解两项任务的区别。

**下一轮怎么验证？** 先构造等长的替换句，并留出全新的场景。在看结果前固定层、评分规则和对照组。当前只有五个场景，无法仅凭这条曲线确定哪一层控制了追问行为。
