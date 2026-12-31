# LLM Clarify 实验入门

从股票收益到停车费，LLM Clarify 用中英文配对题研究模型能否判断哪些信息是解题必需的。可以先看[项目博客](docs/blog.md)，再打开[互动讲义和可运行的 Notebook](docs/README.md)。各版本实验记录、原始回答和隐藏向量保持不变。

**最新实验 [v0.7 · 自由生成验证和交互式 Demo](results/v0.7/GUIDE.zh.md)**。打开 [离线回放](demo/index.html)，先看班车票款题，再点题目下方的“英文版”。同一项干预让中文版改对、英文版改错。已有本地 Qwen 时，运行 `python serve_demo.py --live` 就能输入自己的题目。

**回顾 [v0.6 · 第 18 层激活干预和方向消融](results/v0.6/GUIDE.zh.md)**。用 `python inspect_decision.py parking-zh-lure-q1-f1` 先看一个干预后由对变错的实例。这个命令不需要模型或 NumPy。

**先试 [v0.5 · 同义改写与关键词干扰](results/v0.5/GUIDE.zh.md)**。用 `python probe_challenge.py` 重算迁移和跨场景探针。

**回顾 [v0.4 · 扩充到 20 个场景，控制输入长度并重训线性探针](results/v0.4/GUIDE.zh.md)**。先运行 `python inspect_pair.py shares-zh-q1` 比较两条同为 95 个 token 的输入。已安装 NumPy 时，可运行 `python analyze_matched.py --output runs/matched-analysis` 复算。

想先学习如何提取隐藏状态和做 PCA，请从 [v0.3 · 28 层隐藏状态和线性探针](results/v0.3/GUIDE.zh.md) 开始。

想先看模型实际答了什么，请读 [v0.2 · Qwen2.5-1.5B 基准实验](results/v0.2/GUIDE.zh.md)。下面保留了 v0.1 的 Qwen3 预实验。旧的 `explore.py` 和 `score.py` 默认读取 v0.1，查看 Qwen2.5 的回复时请加 `--version v0.2`。

## 1　建一个独立环境

第一次在新电脑上运行以下命令。已有本地仓库时，从进入项目目录开始。已有 `.venv` 时，直接激活它。

```bash
git clone https://github.com/NEmiceKing/LLM-Clarify.git
cd LLM-Clarify
python3 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
```

输出路径中应有 `LLM-Clarify/.venv/bin/python`。以后每次打开新终端，进入项目目录后重新执行 `source .venv/bin/activate`。用 `deactivate` 退出。项目依赖只会安装在这个虚拟环境中。

## 2　先算一道题

一只基金从 100 涨到 121，两年里没有分红。累计收益率为 21%，复合年化收益率为 10%。删掉“两年”后，哪一个数字还能算出来？

```bash
python -m unittest -v
grep 'duration-zh' prompts.jsonl
grep 'duration-zh' key.jsonl
```

先看问题再查答案。每个场景有两道题，每道有完整和删减两个版本，每个版本有中英文两种表述。五个场景共 40 条输入。标签文件和 ID 都含有解题线索，只有 `prompt` 字段可以交给模型。

## 3　理解生成器和测试

在 [cases.py](cases.py) 找到 `build()`。沿着三个循环读一遍，解释为什么只有 `dependent` 和 `removed` 同时成立才缺必要条件。运行以下命令，最后一行不应产生差异。

```bash
python cases.py
python -m unittest -v
git diff -- prompts.jsonl key.jsonl
```

把“给对了公式”和“明确提出问题”分开思考。到[评分讨论](REVIEW.md)先选出你认可的答案，再展开评分规则。

## 4　用 Git 留下实验过程

例如，在自己的分支上写一份对评分规则的质疑。下面的命令假设你已经创建了 `notes.md` 且有远程写权限。

```bash
git switch -c review/formula
git status --short
git add notes.md
git diff --cached
git commit -m "Discuss when a formula resolves missing information"
git push -u origin review/formula
```

先检查暂存区里的文件，再推送。修改场景时同时更新答案、测试和数据版本，保留旧结果对应的原始题目。

## 5　用本地模型跑一次对照

如果你有 Ollama 和 `qwen3:8b`，打开 Ollama 后执行以下命令。这里完全使用 Python 标准库，不需要安装 PyTorch。

```bash
ollama list
python run_ollama.py --limit 4 --output runs/first.jsonl
python -m json.tool --json-lines runs/first.jsonl
```

如果 `ollama list` 中还没有模型，再执行 `ollama pull qwen3:8b`。前四个问题覆盖一个英文场景，每个问题跑两次，共八条回答。先看最后两条，模型是否说明缺少股数？有没有主动请你补充？再看前六条，模型会不会在信息充分时过度追问？

`baseline` 只使用原题。`instruction` 在原题前加一句同语言提示。两组都用新对话，其他设置相同。模型版本、输入摘要、生成参数保存在同名的 `.json` 文件。重新跑时请换文件名，避免覆盖实验。去掉 `--limit 4` 即可评测全部 40 条问题。

**练习**　用 [REVIEW.md](REVIEW.md) 的规则给最后两条回答分别打分。把结论和原文证据放在自己的笔记里。只有在两组回答都完整时，才适合讨论模型有没有因为提示而改变判断。

## 6　可选的 PyTorch 环境

v0.2 使用 Hugging Face 版本收集了对照结果。后续可以在同一模型上逐层查看隐藏状态。它使用不同的模型和推理后端，单独报告结果。初次下载需要约 3.1 GB 权重，另有依赖包和缓存开销。下面的版本清单面向 Python 3.13 的 Apple Silicon 环境。

```bash
python -m pip install -r requirements-hf.txt
python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
python run_model.py --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --limit 1 --output runs/qwen25-test.jsonl
```

如果 MPS 检查显示 `False`，推理脚本将默认使用 CPU。先核对输出，再决定是否做完整实验。在两个模型之间直接比较，无法把差异归因于单个 Transformer 层。

## 7　用已有结果练习评分

```bash
python explore.py duration-zh-dependent-full
python explore.py --changed
python score.py
```

第一条命令展示一道题的原文、标准答案和两次输出。第二条列出标签不同的题目。第三条读取已经评阅的记录，检查完整性并重算统计表。三条命令都不启动模型。

**为什么金额无关？** 设买入单位数为 n，初始价值是 100n，期末价值是 121n。比值中的 n 可以约掉，两年复合年化收益率就是 (121/100) 的平方根减 1，即 10%。如果模型说还需要知道持有单位数，这属于不必要的追问。

**读懂两张表**　第一张表把 256 个 token 之内没答完的情况单独列为截断。第二张只替换这 8 条回答，其他 72 条保持不变。两组的排名翻转了。想想为什么单看第一张表会把“表达更简短”和“判断更准确”混在一起。

**自己动手**　打开[评分规则](REVIEW.md)，再运行 `python explore.py dividend-en-dependent-removed`。回答把“一次现金股息”当成了“一美元股息”。在 [评分记录](results/review.csv) 中找到这一行，写下你选择的标签及原因。想讨论时可以在 [Issues](https://github.com/NEmiceKing/LLM-Clarify/issues) 提交题号、引用原文和建议规则，勿填写私人账户数据。
