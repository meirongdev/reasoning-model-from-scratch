# 后训练：本仓库的实验记录，以及领域现状与可用技术

写于 2026-12-09。范围：Ch06（RLVR/GRPO）、Ch07（改进 GRPO）、Ch08（蒸馏）三章在 Mac Studio 上跑出的实验，和这些方法在领域里的位置。

**这份文档的原则：每条结论都标明证据等级，没有证据的不写成事实。** 先读下面的“证据等级”，再读正文。

## 0. 证据等级

| 标签 | 含义 |
| --- | --- |
| 【实测】 | 本仓库的运行记录里有，文件路径写在旁边，可以自己重算 |
| 【官方日志】 | 来自官方仓库 `reasoning-from-scratch` 里的日志或 README，我读过文件，没有复现 |
| 【推断】 | 我的解释：和数据相容，但**没有做对照实验**，可能是错的 |
| 【一手】 | 我在 2026-12-09 读了 arXiv 摘要页或模型卡，引号里是页面原文片段；只读了摘要，**没有读正文**，所以摘要没写的细节一律不当事实 |
| 【未核实】 | 只来自搜索摘要、博客、厂商文章或我的记忆，没有读到一手来源 |

**局限**：
- 文献部分不是系统性综述，是围绕本仓库的问题做的定向核实。
- 我的知识截止在 2026 年 6 月，下半年的进展只覆盖了搜索碰到的那些。
- 核实一手来源时，页面内容由子任务抓取后转述给我，我只采用其中带原文引号的片段。

**复现性说明**：本节所有训练和评测的 `config.json` 里 `git_commit` 都是 `e3e3ca4`，`git_dirty` 为 false。但跑 Ch07、Ch08 和 `lib/` 的代码当时是**未跟踪的文件**，不在这个 commit 里，所以这个 commit 号并不能还原这些代码。要让这些结果可复现，需要先把代码提交（提交与否由你决定，我没有提交）。

## 1. 一页总览

评测均为 MATH-500、贪心、Ch03 的判分，设备 Apple M5 Max（128 GB），MPS，torch 2.15.0，bf16 权重。

| | 设置 | 结果 | 官方参考 | 状态 |
| --- | --- | --- | --- | --- |
| base | Qwen3 0.6B base | 79/500 = **15.8%** | 15.2%【官方日志】 | 【实测】 |
| Ch06 | GRPO，50 步 | 237/500 = **47.4%** | 47.4%【官方日志】 | 【实测】 |
| Ch07 | 7.3 基线，100 步 | 第 50 步 46/100，第 100 步 44/100（前 100 题） | 7.3 官方（500 题）：第 50 步 46.2%，第 100 步 43.4% | 【实测】 |
| Ch07 | 7.4 裁剪 + `inner_epochs 2`，100 步 | 第 50 步 52/100，第 100 步 48/100（前 100 题） | 7.4 官方（500 题）：第 50 步 45.2%，第 100 步 45.6% | 【实测】 |
| Ch08 | Qwen3-235B 数据蒸馏，1 个 epoch | 47/100 = **47.0%**（前 100 题） | 45.0%（500 题，epoch 1）【官方日志】 | 【实测】 |

标准误：n=500 约 ±2.2 个百分点，n=100 约 ±5。两个数字差在这个范围内，不能说谁更好。

## 2. 本仓库的实验

### 2.1 共同设置

- **评测**：Ch03 的做法：贪心解码、KV cache、默认 prompt 模板，答案取输出里最后一个 `\boxed{}`，没有时退回取最后一个数字。Ch06 评测最多生成 2048 token，Ch08 评测最多 4096（和官方 README 一致）。
- **题目范围**：n=100 评测的是 MATH-500 的前 100 题，n=500 是全量。
- **两套代码路径**：
  - Ch06 用官方包 `reasoning_from_scratch` 里的模型。
  - Ch07 和 Ch08 用我自己用 PyTorch 重写的模型（`lib/qwen3.py`，默认 SDPA 注意力）。它和官方逐位一致的是 eager 路径，SDPA 路径在 bf16 下 logits 最大差约 0.73（top-1 一致）。【实测】`python -m lib.check_lib`
- **评测噪声**：同一个 Ch06 step 50 checkpoint，用 Ch06 的评测和用 `lib` 的评测分别得到 54/100 和 54/100，但**逐题对错只有 90/100 一致**，各有 5 题互相翻转；回答逐字相同的只有 22/100。base 模型是 96/100 一致、78/100 逐字相同。【实测】`ch06/results/eval/main-step00050-mps-n100.jsonl` 对 `ch07/results/eval/main-step00050-mps-n100.jsonl`。所以仅数值路径不同，n=100 上就会有约 10% 的题改变对错，5 个百分点以内的差异不能当作结论。

### 2.2 Ch06：GRPO（RLVR，无 KL）

**做了什么**：每题采 8 个回答（最多 512 个新 token，temperature 0.8，top-p 0.9），答案对不对给 0/1 奖励，用组内标准化得到优势，损失是 `−mean(A·序列 logprob)`，AdamW lr 1e-5，梯度裁剪 1.0，种子 42，50 步。没有 critic、没有 KL。设置取自官方补充脚本。

**结果**【实测】（`ch06/results/eval/summary.csv`）：

| 模型 | 题数 | 正确 | 准确率 | 平均生成 token | 撞到 2048 上限的题数 |
| --- | --- | --- | --- | --- | --- |
| base | 500 | 79 | 15.8% | 103.7 | 6（0 题判对） |
| step 50 | 500 | 237 | 47.4% | 639.1 | 48（2 题判对） |

学习曲线（前 100 题）：

| 模型 | base | step 10 | step 20 | step 30 | step 40 | step 50 |
| --- | --- | --- | --- | --- | --- | --- |
| 正确 / 100 | 18 | 49 | 51 | 45 | 49 | 54 |
| 平均 token | 95 | 573 | 642 | 666 | 638 | 561 |
| 撞上限 | 1 | 4 | 9 | 10 | 9 | 4 |

**训练记录**【实测】（`ch06/results/runs/main/metrics.csv`）：用时 36.9 分钟（平均 44.2 秒/步，前 10 步 27.7 秒、后 10 步 51.1 秒），约 62 token/s，`memory_gb` 峰值 42.8 GB（MPS 驱动持有的内存，含缓存）。训练奖励前 10 步均值 0.20，后 10 步 0.61（每步题目不同，噪声大）；平均回答长度从 209 增长到 396 token；**25/50 步的 8 个回答奖励全相同，优势为 0**。

**从数据能确定的**：
- base → step 10 有一个大幅跳升（18 → 49），之后的起伏在 n=100 的噪声范围内。【实测】
- 提升**不是**因为学会了输出 `\boxed{}`：base 在 500 题里已经有 386 题（77.2%）带 `\boxed`，其中只有 68 题（17.6%）答对；step 50 有 452 题（90.4%）带 `\boxed`，其中 235 题（52.0%）答对。平均长度从 104 涨到 639 token。【实测】
- step 50 有 9.6% 的题撞到 2048 上限，其中只有 2 题被判对；去掉撞上限的，是 235/452 = 52.0%。【实测】

**没有证据的解释**：
- 【推断】提升来自“从短的直接作答变成更长的逐步推理”。数据只显示正确率和长度同时上升，没有做控制长度的实验。
- 【推断】这个配方在 0.6B 上的上限在 reasoning 模型的 48.2%【官方日志】附近。只有一个运行、一个种子，不能这样下结论。

### 2.3 Ch07：改进 GRPO

**做了什么**：在 Ch06 基础上，把书里 7.3–7.6 的改进做成开关（`ch07/train_grpo_plus.py`，默认全关）：

| 小节 | 开关 | 内容 |
| --- | --- | --- |
| 7.3 | 总是开 | 记录优势的均值/标准差、回答的平均熵 |
| 7.4 | `--clip_eps --inner_epochs` | 序列级策略比值的裁剪，每个 inner epoch 重新采样 |
| 7.5 | `--kl_coeff` | KL 惩罚，参考模型是起点的冻结副本 |
| 7.6 | `--format_reward_weight` | `<think>` 格式奖励，训练的是 reasoning 模型 |

和官方 7_3 到 7_6 逐项对照过损失、比值、KL、格式奖励，以及损失对每个参数的梯度，全部一致。【实测】`python -m ch07.check_grpo_plus`

**我实际跑的**：7.3 基线（100 步）和 7.4（`--clip_eps 10 --inner_epochs 2`，100 步）。**7.5 和 7.6 没有跑**（7.6 需要先下载约 1.5 GB 的 reasoning 权重）。

**训练记录**【实测】（`ch07/results/runs/{baseline-100,clip-100}/metrics.csv`）：

| | 7.3 基线 | 7.4 |
| --- | --- | --- |
| 用时 | 52.8 分钟（约 32 秒/步） | 106.4 分钟（约 64 秒/步） |
| 训练奖励，前 20 步 → 后 20 步 | 0.41 → 0.68 | 0.48 → 0.69 |
| 平均熵，前 20 步 → 后 20 步 | 0.40 → 0.13 | 0.30 → 0.11 |
| 平均回答长度，前 20 步 → 后 20 步 | 263 → 281 | 298 → 297 |
| 优势为 0 的步数 | 52/100 | 55/100 |
| `memory_gb` 峰值（写日志时，清缓存之前） | 64.9 GB | 73.5 GB |

7.4 的策略比值（45 个有梯度的步）：均值 1.104，中位数 1.062，最小 0.759，最大 2.348；优势为 0 的步均值 1.043（AdamW 的动量在零梯度时仍会更新参数，所以比值不恒为 1）。

**评测结果**【实测】（MATH-500 前 100 题，贪心，`max_new_tokens=2048`，n=100，标准误约 ±5 个点）：

| checkpoint | 正确 / 100 | 平均 token | 撞上限 | 带 `\boxed` |
| --- | --- | --- | --- | --- |
| Ch06 GRPO step 50（对照） | 54 | 651 | 4 | 95 |
| 7.3 基线 step 50 | 46 | 568 | 10 | 94 |
| 7.3 基线 step 100 | 44 | 458 | 8 | 91 |
| 7.4 step 50 | 52 | 592 | 11 | 88 |
| 7.4 step 100 | 48 | 509 | 6 | 96 |

逐题对比（同样的 100 题，两个 checkpoint 的对错不一致的题数）：Ch06 step 50 与 7.3 step 50 不一致 24 题（Ch06 独对 16、7.3 独对 8）；7.3 step 50 与 7.4 step 50 不一致 18 题（6 / 12）；7.3 step 100 与 7.4 step 100 不一致 14 题（5 / 9）；7.4 step 50 与 step 100 不一致 10 题（7 / 3）。

**能确定的**：
- 7.4 的耗时是基线的 2.0 倍。【实测】
- **名义上同一个算法、同一个种子的两次运行差了 8 个点**：Ch06 step 50 是 54/100，7.3 基线 step 50 是 46/100。7.3 就是 Ch06 加上跟踪指标，两边的区别只有数值路径（我自己重写的模型用 SDPA，每步清一次缓存，MPS 上的数值不会逐位相同）。这是一对样本，不是方差估计，但它说明在这个规模上，单次运行 n=100 的差距里有一部分来自训练轨迹本身的噪声。【实测】
- 7.4 对 7.3：step 50 是 52 对 46，step 100 是 48 对 44，都在 7.4 一侧高 4–6 个点，两个差距都小于上面那个 8 点的“同算法差距”。从这批数据看不出 7.4 比 7.3 好或差。【实测，结论是“看不出”】
- 7.3 基线和 7.4 的 step 50 → step 100 都下降了（46 → 44，52 → 48），平均长度也都变短（568 → 458，592 → 509）。方向与官方日志里 7.3 第 50 步后下降一致，但 n=100 的差值在噪声里，不能当作趋势。【实测，趋势未确认】
- 我们 7.3 的 46 / 44 与官方日志的 46.2 / 43.4 接近（官方是 500 题）；Ch06 step 50 在 500 题上是 47.4%（和官方 47.4% 相同），前 100 题上是 54%，可能是前 100 题比全量略容易，也可能只是抽样噪声，我没有分清。【实测】

**官方 500 步日志的走势**【官方日志】（`ch07/02_logs/*.csv`，每 50 步评测，单次运行，单位 %）：

| | 起点 | 第 50 步 | 第 100 步 | 第 500 步 | 其他 |
| --- | --- | --- | --- | --- | --- |
| 7.3 | 15.6 | 46.2 | 43.4 | 33.0 | 后 50 步平均熵 3.53（前 50 步 0.29） |
| 7.4 | 15.6 | 45.2 | 45.6 | 41.6 | 后 50 步平均熵 0.37 |
| 7.5（KL 0.001） | 15.6 | 40.8 | **0.0** | **0.0** | 第 100 步起崩溃：回答撞满 1024 token，熵约 11.93（接近 ln(151936) = 11.931） |
| 7.6（reasoning 模型 + 格式奖励） | 50.8 | 56.2 | 54.8 | 35.0 | 第 300 步 9.4，波动大 |

我重算官方 7.4 日志里有梯度的 172 步（共 500 步）：策略比值均值 1.88、中位数 1.23、最大 17.5。

**官方日志的读法**：
- 官方日志里，这些改进体现为“减缓第 50 步之后的退化”，而不是抬高峰值：7.3 在第 50 步附近最高，之后一路下降。【官方日志】
- 官方 7.5 这次运行崩了（KL 项没有防住），单次运行，原因没有搞清楚。【官方日志】

**没有证据的**：
- 【推断】官方日志里 7.3 和 7.4 的差异出现在 100 到 500 步之间（第 100 步 43.4 对 45.6，第 500 步 33.0 对 41.6）。我们只跑了 100 步，所以我们的结果本来就看不到这一段，这与“看不出区别”相符，但不能说明 7.4 在 500 步时没有用。
- 【推断】官方 7.4 用 `clip_eps=10` 是因为不做长度归一化的序列级比值波动很大（日志里最大 17.5）。我没有查到作者的说明。
- 【推断】我的 7.4 比值（均值 1.10）小于官方（均值 1.88），原因不明，可能只是两条训练轨迹不同。我们的日志里 `policy_ratio` 是每步 8 个回答的均值，最大 2.35；单个回答的比值没有记录，所以**不能说 `clip_eps=10` 在我们的 100 步里没有触发过**（上限是 11）。要回答“7.4 起作用的是裁剪还是第二个 inner epoch”，需要逐回答的比值，或者做一个 `inner_epochs 2` 但不裁剪的对照。
- 【推断】SDPA 比官方的手写注意力快（基线约 32 秒/步，Ch06 同类训练约 44 秒/步，回答长度相近），没有单独测。

### 2.4 Ch08：蒸馏（监督微调）

**做了什么**：用教师（Qwen3-235B-A22B）已经写好的“思考加答案”做监督训练。目标文本是 `<think>{thinking}</think>\n\n{content}` 加 EOS，**只在答案 token 上算交叉熵**（不包含 prompt）。权重从 base 开始，tokenizer 用 reasoning 的（`<think>` 是单个特殊 token）。batch size 1，AdamW，lr 1e-5，梯度裁剪 1.0，常数学习率，每个 epoch 重新打乱。设置取自官方 README 结果表对应的那一行。`ch08/train_distill.py`。

和官方 `distill.py` 逐项对照过：目标文本、分词、过滤、划分、损失，以及两个 epoch 训练后权重逐位相同（小模型）。在全量数据上，官方的 tokenizer 加官方函数得到的 12000 条样本 token id 与我的逐条一致。【实测】`python -m ch08.check_distill`

**数据**【实测】：12000 条记录；6242 条超过 2048 token 被丢弃（**52%**），保留 5758 条（平均 1025 token）；其中 25 条做验证，每个 epoch 5733 步。官方日志写的是每个 epoch 5746 步，对不上，用官方的函数算也是 5758 条，我无法确认官方当时用的是不是另一个版本的数据。

**训练**【实测】（`ch08/results/runs/qwen235b-1ep/`）：46.1 分钟，约 1950 token/s（按答案 token 算），约 0.5 秒/步；训练 loss 约 0.50 降到约 0.36；验证 loss（25 条）0.601（base 权重）降到 0.326。官方表里 epoch 1 的验证 loss 是 0.4043，对不上：我用官方的 bf16 logits 公式在同一批验证样本上算是 0.3263，和我的 0.3260 几乎一样，排除了数值精度；更可能是数据版本或验证集不同，没有证实。

**内存问题**【实测】：第一次完整训练到第 1150 步时 MPS 内存涨到 115 GB（机器共 128 GB），交换区用满，训练几乎停住，我中止了（记录在 `ch08/results/runs/qwen235b-1ep-aborted-swap/`）。原因是样本长度每步都不同，MPS 的缓存分配器不断保留不同大小的缓冲块；真实占用约 15 GB。加了每 10 步释放缓存（`torch.mps.empty_cache()`）之后，完整 5733 步里内存在 29–47 GB 之间，速度不变，前 3 个日志点的 loss 与中止的那次逐位相同。

**评测**【实测】（`ch08/results/eval/summary.csv`，前 100 题，贪心，`max_new_tokens=4096`，reasoning tokenizer）：

| 项目 | 结果 |
| --- | --- |
| 正确 | 47/100 = 47.0% |
| 平均生成 token（中位数） | 1961（1138） |
| 评测用时 | 34.9 分钟 |
| 撞到 4096 上限 | 34 题，其中 4 题被判对 |
| 没撞上限 | 66 题，其中 43 题对 |
| 带 `\boxed` 的回答 | 67 题，其中 43 题对 |

- 撞上限却被判对的 4 题：已看过 2 题的内容（n=20 评测里），模型在 `<think>` 里已经算出了正确答案，然后一直循环“Wait, let me check again”，没有输出 `</think>` 和 `\boxed{}`，Ch03 的判分在没有 `\boxed` 时退回“取最后一个数字”，恰好取到正确答案。判分逻辑没有改。【实测】
- **只算带 `\boxed` 的，是 43/100 = 43%。**【实测】
- 撞上限的题**不只是难题**：Ch06 的 step 50 模型在这 34 题上答对了 15 题（44%），在其余 66 题上答对 39 题（59%）。所以平均更难，但并不是都做不出来。【实测】

**没有证据的**：
- 【推断】撞上限的循环有一部分是贪心解码造成的。Qwen3 模型卡明确说 thinking 模式“**DO NOT use greedy decoding**, as it can lead to performance degradation and endless repetitions”【一手·模型卡】，但**没有拿我们的 checkpoint 做过采样解码对照**，不知道循环的比例会降多少。
- 【推断】2048 的训练长度过滤（丢掉 52% 的数据）与评测用 4096 的上限不匹配，可能是原因之一。没有实验。
- 对照官方：官方 epoch 1 是 45.0%（500 题）【官方日志】，我们的 47.0% 在 n=100 的标准误（±5）之内，说明大体一致，不能说更好。

### 2.5 其他需要知道的实验事实

- **自带重写与官方的等价检查**：`lib/` 的判分、top-p、RoPE、tokenizer、fp32 模型、采样、贪心解码都和官方逐项对照通过；bf16 下 eager 路径逐位相同，SDPA 路径 top-1 一致率 100%（26 个位置）。【实测】`python -m lib.check_lib`
- **MPS 评测速度**：Ch06 用官方模型路径评测约 50–75 token/s；`lib` 的 SDPA 路径评测 Ch06 step 50 约 104 token/s。同一个模型和同样的题，n=500 那次比 n=100 那次慢了约 1.5 倍，原因没查到，所以 `summary.csv` 里的耗时不是干净的基准。【实测】
- **bf16 纯权重训练**：一步 AdamW 之后只有 7.6% 的 bf16 权重元素变了（记录在 `ch06/notes.md`）。【实测】这个现象对学习效果的影响没有验证。

## 3. 领域现状与可用技术

以下都是**围绕本仓库的问题**核实过的一手来源，不是完整综述。每条都只引用我读到的摘要原文，摘要没有写的细节不当事实。

### 3.1 时间线（均为 arXiv 首次提交日期）

| 日期 | 工作 | 摘要原文里的关键信息【一手】 |
| --- | --- | --- |
| 2023-06-23 | GKD：On-Policy Distillation of Language Models（arXiv 2306.13649，ICLR 2024） | “GKD trains the student on its self-generated output sequences by leveraging feedback from the teacher on such sequences.” 摘要没有给数字 |
| 2024-02-05 | DeepSeekMath（arXiv 2402.03300） | 提出 GRPO，“a variant of Proximal Policy Optimization (PPO)”；7B 模型 MATH 上“51.7%”（不借助外部工具和投票）；64 个样本的 self-consistency 是 60.9% |
| 2024-11-22 | Tulu 3（arXiv 2411.15124） | “a novel method we call Reinforcement Learning with Verifiable Rewards (RLVR)”；摘要还说“training methods that did not reliably improve performance”也有讨论 |
| 2025-01-22 | DeepSeek-R1（arXiv 2501.12948） | 推理能力“can be incentivized through pure reinforcement learning (RL)”；推理模式“can be systematically harnessed to guide and enhance the reasoning capabilities of smaller models” |
| 2025-01-31 | s1（arXiv 2501.19393） | 1,000 条题目加推理过程（s1K）做监督微调，Qwen2.5-32B-Instruct；budget forcing，AIME24 上“from 50% to 57%”；作者自报，纯 SFT 没有 RL |
| 2025-03-18 | DAPO（arXiv 2503.14476） | “Decoupled Clip and Dynamic sAmpling Policy Optimization”；Qwen2.5-32B base 上 AIME 2024“50 points”；摘要说有四个关键技术，正文引言列出名称：Clip-Higher、Dynamic Sampling、Token-Level Policy Gradient Loss、Overlong Reward Shaping |
| 2025-03-20 | RL for Reasoning in Small LLMs（arXiv 2503.16219） | 1.5B 的 DeepSeek-R1-Distill-Qwen-1.5B，4 张 A40，24 小时内，7,000 条样本，成本 $42；AMC23 从 63% 到 80%，AIME24 达到 46.7%；“challenges such as optimization instability and length constraints emerged with prolonged training” |
| 2025-03-26 | Understanding R1-Zero-Like Training（arXiv 2503.20783，Dr. GRPO） | 指出“an optimization bias in Group Relative Policy Optimization (GRPO)”，会“artificially increases response length (especially for incorrect outputs)”；提出 Dr. GRPO；7B base 上 AIME 2024“43.3%” |
| 2025-04-18 | Does RL Really Incentivize Reasoning Capacity…（arXiv 2504.13837，NeurIPS 2025 Oral） | “While RLVR-trained models outperform their base models at small k (e.g., k = 1), the base models achieve a higher pass@k score when k is large.” “the observed reasoning abilities originate from and are bounded by the base model.” “distillation can introduce new reasoning patterns from the teacher and genuinely expand the model's reasoning capabilities.” |
| 2025-04-30 | Phi-4-Mini-Reasoning（arXiv 2504.21233） | 四步配方：“(1) large-scale mid-training on diverse distilled long-CoT data, (2) supervised fine-tuning on high-quality long-CoT data, (3) Rollout DPO ..., and (4) Reinforcement Learning (RL) with Verifiable Reward.” 3.8B 模型；Math-500 上超过 DeepSeek-R1-Distill-Qwen-7B 3.2 分、DeepSeek-R1-Distill-Llama-8B 7.7 分（作者自报） |
| 2025-05-14 | Qwen3 技术报告（arXiv 2505.09388） | 参数规模“ranging from 0.6 to 235 billion”；“by leveraging the knowledge from the flagship models, we significantly reduce the computational resources required to build smaller-scale models”，摘要没有给数字，也没有使用“strong-to-weak”这个词 |
| 2025-07-24 | GSPO（arXiv 2507.18071） | 重要性比值定义在**序列似然**上，做序列级的裁剪、奖励和优化；“notably stabilizes Mixture-of-Experts (MoE) RL training”；摘要只有定性对比，没有数字、模型大小或基准 |

### 3.2 可用技术清单与本仓库的关系

“摘要里的依据”是我读到的；“作用”一栏里**来自我的记忆而没有读摘要的**，已经标出，实现前应该读原文。

| 技术 | 解决什么 | 摘要里的依据 | 本仓库里的相关证据 |
| --- | --- | --- | --- |
| **GRPO / RLVR**（Ch06） | 用可验证的 0/1 奖励做 RL，不需要价值网络 | DeepSeekMath、DeepSeek-R1、Tulu 3 | Ch06：15.8% → 47.4%【实测】 |
| **动态采样 / 过滤全对或全错的组**（DAPO 的 Dynamic Sampling；也可以按题目难度预筛选） | 避免一整组奖励相同、没有梯度的步 | 名称一手核实；**具体做法来自我的记忆，未核对原文** | 约一半的训练步优势为 0：Ch06 25/50、基线 52/100、7.4 55/100【实测】；我们的 `--skip_zero_adv` 只省 backward，不省生成 |
| **长度偏差修正**（Dr. GRPO） | GRPO 的优化偏差使回答（尤其错误回答）被“人为拉长” | 摘要只写了长度偏差这一条；**“同时去掉标准差归一化”是我的记忆，未核对** | Ch06 训练中平均回答长度从 209 增长到 396 token【实测】，没有对照实验 |
| **Token 级损失、Clip-Higher、超长奖励塑形**（DAPO 其余三项） | DAPO 报告的稳定训练技巧 | 名称一手核实；**作用来自我的记忆，未核对原文**（例如 Clip-Higher 针对熵坍缩的说法没有核实） | 两个 Ch07 运行里熵在约 40 步内从 0.3–0.4 降到约 0.1【实测】 |
| **序列级重要性比值**（GSPO） | 比值按整条序列的似然定义，裁剪也在序列级 | 摘要核实；**是否做长度归一化，摘要没写，实现前要读正文** | 书里 7.4 本来就是序列级比值；官方日志里最大比值 17.5【官方日志】 |
| **蒸馏（SFT on 教师轨迹）**（Ch08） | 把强模型的推理过程教给小模型 | DeepSeek-R1、Qwen3 技术报告、Yue 等（“distillation can introduce new reasoning patterns”） | Ch08：47.0%（n=100）；但 34/100 撞 4096 上限【实测】 |
| **先蒸馏再 RL** | 先打底，再用可验证奖励精调 | Phi-4-Mini-Reasoning 的四步配方（3.8B，作者自报） | 本仓库代码可以直接串联：`ch07.train_grpo_plus --which_model reasoning --init_checkpoint <Ch08 的 checkpoint>`，没有跑过 |
| **在线策略蒸馏（on-policy distillation）** | 学生在自己的输出上得到教师的反馈 | GKD 摘要核实（2023）；**用于现代推理模型的效果声明没有读到一手来源** | 需要教师在学生输出上的 logprob；235B 教师在本机（128 GB）装不下，需要换成小一些的教师（我的判断） |
| **解码设置**（temperature 0.6、top-p 0.95、top-k 20、不要贪心、重复时 presence_penalty 1.5） | 避免 thinking 模式的无限重复 | Qwen3-0.6B 模型卡原文【一手·模型卡】，也说了较高的 presence_penalty“may occasionally result in language mixing and a slight decrease in model performance” | 我们的评测一直用贪心；Ch08 有 34% 撞上限【实测】；采样解码对照没有做 |
| **更长的输出上限** | 让思考写完 | 模型卡建议“an output length of 32,768 tokens for most queries”，数学和编程竞赛题建议 38,912 | 我们的评测上限是 2048（Ch06）和 4096（Ch08），差一个量级；Ch06 step 50 有 9.6% 撞 2048【实测】 |
| **用 pass@k 评估 RL 的上限** | 检查 RL 是不是只在 k=1 时更好 | Yue 等：RLVR 模型在小 k 时更好，大 k 时 base 的 pass@k 更高 | 我们只测了贪心的 pass@1，没有测过 pass@k |

**小模型上的 RL**：Li 等的小模型研究（arXiv 2503.16219）说明了几件事（只对那个 1.5B 模型和那个预算成立）：用很小的预算（7,000 条样本、24 小时内、$42）就能显著提升；但“prolonged training”会出现不稳定和长度问题。这和官方 7.3 日志在第 50 步后下降的现象方向一致【官方日志】，但模型、数据、算法都不同，只能说方向相容，不能互相证明。

### 3.3 没有核实的说法（不要当事实用）

这些我在对话里或搜索里碰到过，但**没有读到一手来源**：

- ReasonLite-0.6B（AMD）“课程式蒸馏，AIME 2024 上 75.2%”：厂商文章页面两次超时，没有读到，数字只来自搜索摘要，且是厂商自报。
- Self-Distilled Reasoner（arXiv 2601.18734）声称在线策略蒸馏比 GRPO 省 4–8 倍 token：只来自搜索摘要，没有读摘要页。
- “On-Policy SFT for Efficient Reasoning”（arXiv 2602.13407）、Marco-o1 v2（arXiv 2503.01461）关于小模型蒸馏长思维链后出现重复和过度反思：只来自搜索摘要，是单篇观察。
- G2RPO-A（arXiv 2508.13023）称 RLVR 对小模型提升有限：只来自搜索摘要。
- Turing Post、DEV Community 等博客对 DAPO / Dr. GRPO / GSPO 的概述：二手，只当线索。
- DAPO 各项技术的具体做法、Dr. GRPO 是否同时去掉标准差归一化、GSPO 是否做长度归一化：我的记忆，未核对原文。

## 4. 值得做的单变量实验（候选，由你定）

按我的判断，“性价比”指预计耗时（用本仓库的实测速度推算）和能回答的问题的价值。**这些是实验，不是调参：每次只改一个变量，另起 `--run_name`，如实记录结果，不要为了凑数字而选样本或改判分。**

| 编号 | 变量 | 要回答的问题 | 动机（证据等级） | 预计成本 |
| --- | --- | --- | --- | --- |
| A | 对 Ch08 的 epoch-1 checkpoint 改用采样解码（temperature 0.6、top-p 0.95）评测，其余不变 | 撞上限的比例降多少？准确率变多少？ | 模型卡建议【一手·模型卡】；Ch08 撞上限 34%【实测】 | 不需重训，n=100 约 35 分钟（同量级，采样要多次才稳）；需要先在 `lib/generate.py` 加 top-k（现在只有 temperature 和 top-p） |
| B | 评测 `max_new_tokens` 从 4096 提高 | 撞上限的题里，有多少能写完并答对？ | 模型卡建议 32,768【一手·模型卡】 | 评测时间会大幅增加（撞上限的回答占满上限），先在 n=20 上看 |
| C | 训练时只对回答不全相同的题做更新（动态采样 / 按难度预筛选） | 同样的训练时间里，有梯度的步数翻倍后，评测提升多少？ | 约一半的步优势为 0【实测】；DAPO 的 Dynamic Sampling【一手·名称】 | 需要改采样循环；训练时间与基线同量级（生成是大头） |
| D | 损失的归一化方式（去掉长度归一化的相关偏差） | 回答长度的增长和准确率有没有关系？ | Dr. GRPO 摘要【一手】；Ch06 长度增长【实测】 | 100 步基线约 53 分钟；实现前先读 Dr. GRPO 正文 |
| E | Ch08 的 `max_seq_len` 从 2048 提高到 4096 | 保留更多长轨迹，会不会减少循环、提高准确率？ | 丢掉 52% 的数据【实测】；评测用 4096 | 训练时间和内存都会涨（样本变长），先小规模看内存是否稳定 |
| F | 先蒸馏再 RL：用 Ch08 的 checkpoint 作为 Ch07 训练的起点 | 蒸馏后的模型再做 RL 能不能进一步提高？ | Phi-4-Mini-Reasoning 的配方【一手】（3.8B，非 1B 以下） | 零新代码，约 1–2 小时（100 步），评测要用 reasoning tokenizer 和 4096 token |
| G | pass@k（多次采样）评测 base、Ch06、Ch08 | RL 后的模型是不是只在 k=1 时更好？ | Yue 等的发现【一手】 | 每个模型要采样多次，n=100 乘以 k，成本明显增加 |
| H | fp32 主权重（混合精度）训练 Ch06 | 纯 bf16 只改动小权重的现象是否限制了学习？ | 一步后只有 7.6% 权重元素变化【实测】；文献未核实 | 内存和速度的变化未知，需要先测 |
| I | Ch08 的教师换成本机的 Qwen4-35B-A3B（先生成数据，再用同样的设置训练 1 个 epoch） | 更小、更新的教师，对 0.6B 学生是更好还是更差？ | 50 题试探：中位 292 token，思考很短；教师自评 80%（判分偏严）【实测】；见 [ch08/README.md](../ch08/README.md) | 生成 12000 题约 6–16 小时（估算，占用共享的 omlx 服务）；训练约 1 小时量级；教师和轨迹长度同时变了，不是干净的单变量 |

**建议顺序（仅供参考）**：先做 A，它不需要重训，直接回答“Ch08 的循环是训练问题还是解码问题”；再做 C 或 F，它们对应“浪费一半算力”和“蒸馏后能否继续提高”两个有数据支撑的问题。G 能检验 3.2 里“RL 是否只是在 k=1 时更好”，更偏向理解，不是为了提高数字。

## 5. 参考资料

一手来源（2026-12-09 读过摘要页或模型卡）：

- [GKD: On-Policy Distillation of Language Models (arXiv 2306.13649)](https://arxiv.org/abs/2306.13649)
- [DeepSeekMath (arXiv 2402.03300)](https://arxiv.org/abs/2402.03300)
- [Tulu 3 (arXiv 2411.15124)](https://arxiv.org/abs/2411.15124)
- [DeepSeek-R1 (arXiv 2501.12948)](https://arxiv.org/abs/2501.12948)
- [s1: Simple test-time scaling (arXiv 2501.19393)](https://arxiv.org/abs/2501.19393)
- [DAPO (arXiv 2503.14476)](https://arxiv.org/abs/2503.14476)
- [RL for Reasoning in Small LLMs: What Works and What Doesn't (arXiv 2503.16219)](https://arxiv.org/abs/2503.16219)
- [Understanding R1-Zero-Like Training: A Critical Perspective (arXiv 2503.20783)](https://arxiv.org/abs/2503.20783)
- [Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (arXiv 2504.13837)](https://arxiv.org/abs/2504.13837)
- [Phi-4-Mini-Reasoning (arXiv 2504.21233)](https://arxiv.org/abs/2504.21233)
- [Qwen3 Technical Report (arXiv 2505.09388)](https://arxiv.org/abs/2505.09388)
- [Group Sequence Policy Optimization (arXiv 2507.18071)](https://arxiv.org/abs/2507.18071)
- [Qwen3-0.6B 模型卡（采样参数、Best Practices）](https://huggingface.co/Qwen/Qwen3-0.6B)

本仓库的原始记录：

- Ch06：`ch06/results/runs/main/`、`ch06/results/eval/`，说明见 [ch06/README.md](../ch06/README.md)
- Ch07：`ch07/results/runs/`、`ch07/results/eval/`，说明见 [ch07/README.md](../ch07/README.md)
- Ch08：`ch08/results/runs/`、`ch08/results/eval/`，说明见 [ch08/README.md](../ch08/README.md)
- 官方仓库日志：`reasoning-from-scratch/ch07/02_logs/`、`ch08/04_train_with_distillation/README.md`（clone 在本仓库旁边）
