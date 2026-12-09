# Ch06 笔记

## 本章要解决的问题（用自己的话）

（读完 6.1–6.2 后自己写。）

**读前自测**（问题是 Claude 出的，答案自己写）：

1. **预训练和 RLVR 的训练信号有什么不同？** 预训练里每个 token 都有标准答案；RLVR 只在整段回答写完后给一个 0/1 奖励。只有一个奖励，模型怎么知道该加强哪些 token？Ch05 的哪个函数会在这里再用到？
2. **GRPO 的优势 $A_i = (r_i - \mu_r) / (\sigma_r + \epsilon)$**：一组 4 个回答的奖励是 `[1, 1, 0, 0]` 时，优势大约是多少？全对或全错时呢？这对训练题目的难度意味着什么？
3. **损失 $-\frac{1}{N}\sum_i A_i \log p(y^{(i)} \mid x)$**：为什么有负号，为什么要对优势 `.detach()`？这里用的是求和的序列 logprob，不是 Ch05 的平均值，这对长回答有什么影响？采样时为什么用 `@torch.no_grad()`，而不是 Ch05 用的 `@torch.inference_mode()`？

## 知识图谱

实线是流程，虚线是影响、对照或旁支，粗线和虚线框指向后续章节；橙色虚线框是推断。图里官方的数字来自官方 `ch06_main.ipynb` 的 6.12，本仓库的数字来自 [README.md](README.md#实测结果) 和 `results/`（还没有 `ch06.ipynb`，所以出处是这两处）。三道自测题的答案由我自己写，所以涉及它们的节点只画结构，标了“→ 自测题 N”。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch06 knowledge map: boxes are concepts, edge labels say how they relate.

  subgraph S1["6.1–6.2 为什么用 RL，为什么是 GRPO"]
    PRE["预训练：每个 token 都有标准答案<br/>优化下一个 token 的预测"]
    RLHF["RLHF（InstructGPT，2022）<br/>人类偏好标签 + 另训一个奖励模型（大而贵）"]
    RLVR["RLVR：可自动验证的确定性奖励<br/>数学：答案对不对 · 代码：编译或运行<br/>整段回答写完后只给一个 0 或 1"]
    PPO["PPO：策略梯度算法<br/>另需一个 LLM 来算价值函数"]
    GRPO["GRPO（DeepSeekMath 首用，R1 采用）<br/>不要价值模型<br/>同一道题采样多个回答，互相比较得到学习信号"]
    PRE -.->|"RL 是预训练之后的阶段<br/>也可直接作用在 base 模型（R1-Zero 式）"| RLVR
    RLHF -->|"换掉学出来的奖励模型"| RLVR
    PPO -->|"去掉价值模型"| GRPO
    RLVR -->|"本章：RLVR + GRPO，规模小很多"| GRPO
  end

  PARTS["前面章节的零件<br/>Ch02 KV cache 生成 · Ch03 判分器<br/>Ch04 温度和 top-p · Ch05 logprob 打分"]

  subgraph S2["6.4–6.11 一步训练（每道题一步，不做 batching）"]
    PROB["6.4 一道题：problem + answer<br/>12000 题，与 MATH-500 不重叠<br/>不用 solution，让模型自由探索解法"]
    SAMP["6.5 采样 8 个回答（rollout）<br/>no_grad：不建计算图<br/>温度 0.8 · top-p 0.9 · 最多 512 token"]
    REW["6.6 奖励：Ch03 的判分<br/>末个 boxed 答案对 → 1，否则 0<br/>没有 boxed 也是 0（隐含的格式奖励）"]
    ADV["6.7 优势 A_i = (r_i − 均值) / (标准差 + ε)<br/>8 个奖励全相同 → A 全为 0 → 这一步不更新"]
    LP["6.8 序列 logprob：答案 token 的 logprob 求和<br/>带梯度地重新前向 · gather 取实际 token<br/>Ch05 打分用的是平均（求和与平均的区别 → 自测题 3）"]
    LOSS["6.9 损失 = −mean(A_i · 序列 logprob_i)<br/>负号与 detach 的原因 → 自测题 3"]
    UPD["6.11 backward → 梯度裁剪 1.0 → AdamW（lr 1e-5）<br/>其余都是标准训练循环，只有损失是新的"]
    PROB --> SAMP
    SAMP -->|"每个回答一个 0 或 1"| REW
    REW -->|"8 个奖励"| ADV
    SAMP -->|"token_ids（提示 + 回答）"| LP
    ADV --> LOSS
    LP --> LOSS
    LOSS --> UPD
    UPD -.->|"下一道题"| PROB
  end

  PARTS -.->|"复用"| SAMP
  PARTS -.->|"复用"| REW
  PARTS -.->|"复用"| LP
  GRPO ==>|"算法"| ADV

  subgraph S3["6.12 官方结果（MATH-500 全量 500 题，贪心）"]
    OFF["base 15.2%（平均 78.85 token）<br/>reasoning 模型 48.2%（1369.79）<br/>GRPO 50 步 47.4%（586.11）<br/>设置：8 rollout · 512 token"]
    UNSTABLE["书中提醒：训练更久不一定更好<br/>GRPO 相对不稳定 → 下一章改进"]
    OFF --> UNSTABLE
  end

  subgraph S4["本仓库实测（M5 Max · MPS · 种子 42 · 单次运行）"]
    OURS["500 题：base 79/500 = 15.8% → step 50 237/500 = 47.4%（平均 639 token）<br/>前 100 题曲线：18 → 49 → 51 → 45 → 49 → 54<br/>大跳升在前 10 步，之后在 ±5 的噪声里"]
    COST["训练 50 步 36.9 分钟<br/>memory_gb 峰值 42.8 GB（含分配器缓存）<br/>step 50 的全量评测约 94 分钟"]
    ZERO["50 步里有 25 步 8 个奖励全相同 → 没有梯度<br/>训练奖励 前 10 步 0.20 → 后 10 步 0.61<br/>平均回答长度 209 → 396 token"]
    BOX["提升不是学会了 boxed：<br/>base 已有 77.2% 的回答带 boxed，其中 17.6% 对<br/>step 50 有 90.4% 带 boxed，其中 52.0% 对"]
    NOISE["评测有噪声：同一 checkpoint 两套评测代码都是 54/100<br/>但逐题只有 90/100 一致"]
    INFER["（推断）提升来自更长的逐步推理<br/>只看到长度和正确率同时上升，没做控制长度的实验"]
    OURS --> COST
    OURS --> ZERO
    OURS --> BOX
    OURS --> NOISE
    BOX -.-> INFER
  end

  OFF -.->|"对照：47.4% 相同，但我们只有一个种子"| OURS
  ADV -.->|"实测：一半的步没有信号"| ZERO

  %% Next chapters: dashed boxes.
  CH7["下一章 Ch07 改进 GRPO<br/>跟踪优势和熵 · 裁剪策略比值 · KL 项 · 格式奖励<br/>针对：训练更久变得不稳定"]
  CH8["下一章 Ch08 蒸馏<br/>同一批 12000 题，用教师写好的回答代替自己采样<br/>损失换成交叉熵"]
  UNSTABLE ==>|"训练更久不稳定"| CH7
  PROB ==>|"同一批训练题"| CH8

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  classDef infer fill:#fff7e6,stroke:#d19a3a,stroke-dasharray:4 3
  class CH7,CH8 next
  class INFER infer
```



## 核心概念 / 公式


## 我的实现
- 文件：[grpo.py](grpo.py)（核心，按 6.5–6.11 的顺序）、[check_grpo.py](check_grpo.py)（和官方逐项对比）、[train_grpo.py](train_grpo.py)、[eval_math500.py](eval_math500.py)；用法和偏离见 [README.md](README.md)。代码是我让 Claude 直接写的（“直接帮我写”）。
- 和书的不同之处：用脚本而不是 notebook 训练，因为训练要在 Studio 上跑很久；每个 rollout 都先采样完再算 logprob（结果相同，已验证）；每步写日志，每 10 步存一个 checkpoint。

## 验证与结果
| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| `check_grpo.py --train_step` | Qwen3 0.6B base、题目 “What is $2+3$?”、4 rollout × 24 token、CPU（M5）、PyTorch 2.15 | 全部通过：种子 0 时奖励 `[0, 1, 0, 1]`，loss −2.0174；一步训练后的权重和官方 `train_rlvr_grpo` 逐位相同 | 与官方实现一致 |
| 正式训练 50 步，MATH-500 全量 500 题 | 默认设置（8 rollout × 512 token，温度 0.8，lr 1e-5，种子 42），M5 Max，MPS，贪心，`max_new_tokens=2048` | step 50：**237/500 = 47.4%**，平均 639 token；base：79/500 = 15.8% | 官方：47.4%（step 50）、15.2%（base）；一致，但只有一个种子 |
| 学习曲线，前 100 题 | base、step 10 / 20 / 30 / 40 / 50 | 18 → 49 → 51 → 45 → 49 → 54（/100，标准误约 ±5） | 大跳升在前 10 步，之后在噪声里 |

**观察：一步 AdamW 之后，只有 7.6% 的 bf16 权重元素变了。** 上面那次一步训练里，其余 92% 的元素一位都没动。我的推断如下（未查证书里是否提到）：

- AdamW 第一步的更新幅度约等于 lr，也就是 1e-5，因为偏差修正后 m̂/√v̂ = ±1。
- bf16 只有 8 位有效位。|w| ≥ 2⁻⁸ ≈ 0.0039 时，相邻两个可表示的数相差至少 3e-5，加减 1e-5 会被舍入回原值。在 REPL 里可以验证：`b = torch.tensor(0.004, dtype=torch.bfloat16); (b - 1e-5) == b` 得到 `True`，换成 0.0039 则得到 `False`。
- 所以纯 bf16 训练时，lr 1e-5 只能改动绝对值很小的权重，RMSNorm 的权重（约等于 1）根本不会变。可以追问：官方 50 步就从 15% 涨到 47%，主要靠的是哪些权重？如果用 fp32 主权重（mixed precision），结果会不同吗？这可以作为之后“只改一个变量”的实验，要不要做由我决定。

**观察（实测数字见 [README.md](README.md#实测结果)）**：
- **提升不是因为学会了 `\boxed{}`**：base 在 500 题里已有 77.2% 的回答带 `\boxed{}`（其中只有 68 题对），step 50 是 90.4%（其中 235 题对）。平均回答长度 104 → 639 token。“更长的逐步推理带来了提升”只是推断，没有控制长度的实验。
- **50 步里有 25 步 8 个回答的奖励全相同，优势为 0，没有梯度**（只有 AdamW 的动量和权重衰减还在改权重）。这和自测题 2 有关，答案留给你自己写。
- **评测噪声**：同一个 checkpoint 换一套评测代码，总数一样（54/100），逐题却有 10% 翻转。所以 n=100 上几个百分点的差异不能解读。

## 踩坑记录
- **笔记本 CPU 上的 bf16 backward 极慢**：一步（4 rollout × 24 token）里，采样加 logprob 用了 3.8 s，backward 用了 183 s，AdamW 只用了 0.4 s，峰值内存约 8 GB。所以训练放到 Studio 上跑（[docs/studio.md](../docs/studio.md)），`check_grpo.py` 的一步训练对比也改成用 `--train_step` 显式开启。
- **smoke test 的前几步不能用来估时**：base 模型对前几道训练题只回答几个 token（官方日志第 1–4 步的平均长度是 6–82），速度要看回答长到几百 token 的那几步。
- 找一个奖励有对有错的例子：“Half the value of $3x-9$ ...”（答案 83）在 24 token 内 12 个种子全错，loss 恒为 0；换成 “What is $2+3$?” 后，种子 0 就得到了 `[0, 1, 0, 1]`。为什么奖励全错时 loss 恒为 0，留给自测题 2 回答。


## 没看懂 / 待追问


## 练习
- [ ]
