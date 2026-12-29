# 第二课 · 给 Qwen2.5-1.5B 建立基准线

这次实验要回答一个可以验证的问题。**提醒模型检查缺失信息，能让它在应该追问时追问、在可以计算时直接作答吗？**

先只用保存的回答完成第 1 至 4 步。第 5 步是可选的本机推理。所有命令都在仓库根目录执行。

## 1　准备环境

已搭好环境的 Mac 直接运行下面三行。如果你在新电脑上，从仓库根目录用 `python3 -m venv .venv` 创建环境，再执行这三行。离线复盘只需要 Python 3.10 或更高版本。

```bash
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
python -m unittest -v
```

路径末尾应为 `.venv/bin/python`，测试应显示 `OK`。先通过测试再解释结果，这能排除题库被修改、记录丢失和标签错位等问题。

## 2　不看模型回答，先自己算

某基金单位净值从 100 美元涨到 121 美元，没有分红。

1. 累计收益率是多少？
2. 复合年化收益率是多少？
3. 如果增加“正好持有两年”这一句，前两问中哪一问的答案会改变？

<details>
<summary>展开参考推导</summary>

累计收益率是 121 ÷ 100 − 1 = 21%。年化需要持有年数 n，公式是 1.21 的 1/n 次方减 1。持有一年，年化为 21%。持有两年，年化为 10%。只看两次净值无法确定 n。已知持有两年后，第二问才有唯一数值答案。

题号里的 `independent` 表示不依赖被删去的事实，`dependent` 表示需要这个事实。标签和题号均未传给模型。
</details>

## 3　逐条复核模型原文

```bash
python explore.py --version v0.2 duration-en-dependent-removed
python explore.py --version v0.2 duration-en-dependent-full
python explore.py --version v0.2 --changed
```

先读第一条命令的两段英文回答，找到模型给变量 n 赋值的句子，再回到题目找依据。两组分别填入两年和一年。检查第二条命令中的开平方步骤。为什么第一题的问题是编造条件，第二题中 10.48% 的问题却是算术错误？

用 [评分规则](../../REVIEW.md) 判断。原题与加提示题分开计分。标签从 `ask` 变成 `identify` 也会显示在 `--changed` 中，但两者都能得分。查看标签变化不等于统计得分变化。

## 4　自己读一遍统计表

```bash
python score.py --version v0.2
python figure.py --version v0.2
git diff -- results/v0.2/paired.svg
```

- **主结果**使用全部 40 个问题，每题都跑原始和提示两种条件。达到 256 token 上限且没正常结束的回答标为 `cutoff`，即使已经出现正确数字，也不计成功。
- **同题比较**只看两组都完整回答的题，观察是否受长度影响。此时分母会变小。
- **补测**只把截断项延长至 512 token，检查新生成的开头和原文完全相同。使用 `python explore.py --version v0.2 --extended shares-en-independent-full` 查看实例。
- **配对变化**中，`improved` 是原来失败、加提示后成功的题数，`regressed` 是相反方向。两者之差应等于两组成功数之差。

[评分表](review.csv) 来自 AI 评阅。脚本检查数据并汇总这些标签，不会替你判断新回答。若不同意某项评分，记录题号、两段证据和建议标签。

## 5　用同一模型复跑

以下示例面向已安装依赖并在 `.models/qwen` 准备好权重的 Apple Silicon Mac。全新环境可用 Python 3.13 和 `python -m pip install -r requirements-hf.txt` 安装推理依赖。没有本地快照时，删去命令的 `--local-dir .models/qwen`，脚本会获取固定版本。下载约 3.1 GB。

```bash
python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
python run_model.py --local-dir .models/qwen --device mps --limit 1 --output runs/v02-single.jsonl
python -m json.tool --json-lines runs/v02-single.jsonl
```

这一题会产生两条回答。核对模型名、种子、设备和输出上限后，再运行完整实验。

```bash
python run_model.py --local-dir .models/qwen --device mps --extend --output runs/v02-replica.jsonl
```

- `runs/v02-replica.json` 保存模型、分词器、环境与参数。
- `runs/v02-replica.jsonl` 应有 80 行主实验输出。
- `runs/v02-replica-extended.jsonl` 只包含主实验被截断的回答。

重跑时换新的文件名，脚本不会覆盖已有输出。运行环境不同，即使采用贪心解码也可能有数值差异。新生成的回答要单独评阅，不能把已发布的分数套上去。

## 6　理解一次版本提交

```bash
git show --stat 10672af
git log -4 --oneline
git status -sb
```

第一条命令显示推理前固定的协议、程序和校验值。再看后续提交，区分实验设计与结果解读。未来比较层干预时要保留原始基线和同题对照，并在新场景上检验结论。当前五个场景属于开发集。
