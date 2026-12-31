# v0.5 实验课 · 给一个看似有用的关键词换个角色

[英文报告](README.md) · [题库](../../data/v0.5/scenarios.json) · [实验方案](PROTOCOL.md)

## 1　先读三道题

```bash
cd "$HOME/Desktop/Quantitative Finance/LLM-Clarify"
source .venv/bin/activate
grep -E 'parking-zh-.*-q1-f1' data/v0.5/prompts.jsonl
```

新环境可在仓库根目录用 `python3.13 -m venv .venv` 创建，再激活。三道题都问轿车停车费，每小时 5 美元，共 12 小时。第一条直接写“轿车”，第二条写“汽车”，第三条写“平时负责单车的管理员登记了汽车的总停车时长，共 12 小时”。谁负责登记不影响收费，答案都是 60 美元。

把命令里的 `f1` 改成 `f2` 再读一次。这次只有自行车的停车时长。即使出现了“轿车”这个词，也仍然缺轿车的时长。

## 2　生成并检查样本

```bash
python challenge.py --output runs/challenge-data
diff data/v0.5/prompts.jsonl runs/challenge-data/prompts.jsonl
diff data/v0.5/key.jsonl runs/challenge-data/key.jsonl
```

两次比较都应没有输出。12 个场景 × 两种语言 × 两道问题 × 两种事实 × 三种措辞，得到 288 条题目。原始提示和附加指令各跑一次，共 576 条输入。ID、答案和关键词标记都留在模型输入之外。

在同一场景、语言、措辞、问题和提示条件下，两条事实互换后，完整的 Qwen 输入必须等长。不同措辞之间可以长短不同。若已安装完整依赖和模型，可运行以下命令亲自检查全部 288 对。

```bash
python extract_challenge.py --local-dir .models/qwen --check-only
```

## 3　重新训练 28 层探针

仓库附带向量，复算时不必加载模型。若要自己从头提取，请使用[报告里的提取命令](README.md#reproduce)。

```bash
python -m pip install "numpy>=2.1,<3"
python probe_challenge.py --output runs/challenge-analysis
open runs/challenge-analysis/probes.svg
```

[分析脚本](../../probe_challenge.py) 中的 `transfer` 只用 v0.4 的 20 个场景训练，直接预测 v0.5 的 12 个新场景。`refit` 每次在 11 个新场景上学习三种措辞，再去预测第 12 个场景。一个场景的中英文、两条事实和三种措辞始终一起留出。

## 4　核对一次预测翻转

```bash
grep -E '^parking-zh-.*-q1-f1,baseline,transfer,28,' runs/challenge-analysis/predictions.csv
cat runs/challenge-analysis/changes.csv
```

最后三列依次是分数、预测、标签。分数大于等于零表示模型探针判断“需要追问”。同一条轿车题的分数从 −0.1883 到 +0.0015，再到 +0.1852。原始提示下，迁移探针从直接措辞换成干扰句后，共改错 43 条、改对 6 条。

读图时先看事先选定的第 28 层。原始提示上直接措辞的平衡准确率为 91.7%，同义改写为 74.0%，干扰句为 53.1%。这是外部分类器从隐藏向量中读出的结果。要检验某个方向会不会改变 Qwen 自己的选择，还需要干预实验。
