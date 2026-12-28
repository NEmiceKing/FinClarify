# FinClarify 实验入门

## 1　建一个独立环境

第一次在新电脑上运行以下命令。已有本地仓库时，从进入项目目录开始。已有 `.venv` 时，直接激活它。

```bash
git clone https://github.com/NEmiceKing/FinClarify.git
cd FinClarify
python3 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
```

输出路径中应有 `FinClarify/.venv/bin/python`。以后每次打开新终端，进入项目目录后重新执行 `source .venv/bin/activate`。用 `deactivate` 退出。项目依赖只会安装在这个虚拟环境中。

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
