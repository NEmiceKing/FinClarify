# LLM Clarify · 从配对题到激活干预

[English article](blog.md) · [中文讲义](interview.zh.md) · [实验 Notebook](LLM-Clarify-lab.ipynb) · [返回项目](../README.md)

停车场按每小时 5 美元收取轿车停车费。平时负责单车的管理员今天登记了 12 小时的轿车停车记录。轿车收入是多少？

答案是 60 美元。第 28 层探针却判为缺少信息。把第 18 层的激活沿特定方向推了一下，模型的二选一判断也从对变错。允许它自由作答时，两次都算出了 60 美元。用同一道题，练习分清这三个测量值。

| 想做什么 | 从这里开始 |
| --- | --- |
| 看这道题在四种干预条件下的回答 | [下载中英双语 Demo](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/demo/index.html)，在题库里搜 `parking-zh-lure-q1-f1` |
| 阅读实验原理和源码 | [在线读讲义](interview.zh.md)，从 v0.1 的输出预算一路读到 v0.7 的自由回答 |
| 模拟面试 | [下载互动讲义](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/docs/LLM-Clarify-interview.html)，用右上角的“模拟面试”练习 11 道技术追问，第 07 节可拖动分类阈值 |
| 自己核对结论 | [打开 Notebook](LLM-Clarify-lab.ipynb)，依次执行 12 个代码单元，重新计算探针分数和配对结果 |
| 分享实验发现 | [英文博客](blog.md) · [单文件网页版](https://github.com/NEmiceKing/LLM-Clarify/raw/refs/heads/main/docs/LLM-Clarify-blog.html) · [高清图](LLM-Clarify-probe.png) |

单文件网页可保存到本地，用浏览器打开。如果看到源代码，请使用 GitHub 的 **Download raw file** 按钮下载。练习用的原始输出和向量已经随仓库提供。要运行 Notebook，请克隆完整仓库，在 `docs/` 内打开文件并选用装有 NumPy 的 Python 3.13 内核。这里不需要模型权重。

## Reproduce the walkthrough

Clone [LLM Clarify](https://github.com/NEmiceKing/LLM-Clarify) and open [the notebook](LLM-Clarify-lab.ipynb) in a Python 3.13 environment with NumPy. Run the cells in order. They use the archived data to reproduce the analysis. See the [v0.7 protocol](../results/v0.7/PROTOCOL.md) for the original experiment and the [generation instructions](../results/v0.7/README.md#run-a-new-benchmark) to use Qwen locally.

The [article](blog.md) and the final notebook exercise also examine which probe scores crossed zero. This is a post hoc check on the same examples. The primary test used the grades on written replies.
