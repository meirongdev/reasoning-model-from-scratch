# Ch06 笔记

## 本章要解决的问题（用自己的话）

（读完 6.1–6.2 后自己写。）

**读前自测**（问题是 Claude 出的，答案自己写）：

1. **预训练和 RLVR 的训练信号有什么不同？** 预训练里每个 token 都有标准答案；RLVR 只在整段回答写完后给一个 0/1 奖励。只有一个奖励，模型怎么知道该加强哪些 token？Ch05 的哪个函数会在这里再用到？
2. **GRPO 的优势 $A_i = (r_i - \mu_r) / (\sigma_r + \epsilon)$**：一组 4 个回答的奖励是 `[1, 1, 0, 0]` 时，优势大约是多少？全对或全错时呢？这对训练题目的难度意味着什么？
3. **损失 $-\frac{1}{N}\sum_i A_i \log p(y^{(i)} \mid x)$**：为什么有负号，为什么要对优势 `.detach()`？这里用的是求和的序列 logprob，不是 Ch05 的平均值，这对长回答有什么影响？采样时为什么用 `@torch.no_grad()`，而不是 Ch05 用的 `@torch.inference_mode()`？

## 知识图谱
<!-- 收尾时画（Mermaid），做法见 docs/workflow.md -->


## 核心概念 / 公式


## 我的实现
- 文件：[grpo.py](grpo.py)（核心，按 6.5–6.11 的顺序）、[check_grpo.py](check_grpo.py)（和官方逐项对比）、[train_grpo.py](train_grpo.py)、[eval_math500.py](eval_math500.py)；用法和偏离见 [README.md](README.md)。代码是我让 Claude 直接写的（“直接帮我写”）。
- 和书的不同之处：用脚本而不是 notebook 训练，因为训练要在 Studio 上跑很久；每个 rollout 都先采样完再算 logprob（结果相同，已验证）；每步写日志，每 10 步存一个 checkpoint。

## 验证与结果
| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| `check_grpo.py --train_step` | Qwen3 0.6B base、题目 “What is $2+3$?”、4 rollout × 24 token、CPU（M5）、PyTorch 2.15 | 全部通过：种子 0 时奖励 `[0, 1, 0, 1]`，loss −2.0174；一步训练后的权重和官方 `train_rlvr_grpo` 逐位相同 | 与官方实现一致 |
| 正式训练（50 步）与评测 | 见 [README.md](README.md)，在 Studio 上跑 | 待跑 | 官方：47.4%（MATH-500 全量） |

**观察：一步 AdamW 之后，只有 7.6% 的 bf16 权重元素变了。** 上面那次一步训练里，其余 92% 的元素一位都没动。我的推断如下（未查证书里是否提到）：

- AdamW 第一步的更新幅度约等于 lr，也就是 1e-5，因为偏差修正后 m̂/√v̂ = ±1。
- bf16 只有 8 位有效位。|w| ≥ 2⁻⁸ ≈ 0.0039 时，相邻两个可表示的数相差至少 3e-5，加减 1e-5 会被舍入回原值。在 REPL 里可以验证：`b = torch.tensor(0.004, dtype=torch.bfloat16); (b - 1e-5) == b` 得到 `True`，换成 0.0039 则得到 `False`。
- 所以纯 bf16 训练时，lr 1e-5 只能改动绝对值很小的权重，RMSNorm 的权重（约等于 1）根本不会变。可以追问：官方 50 步就从 15% 涨到 47%，主要靠的是哪些权重？如果用 fp32 主权重（mixed precision），结果会不同吗？这可以作为之后“只改一个变量”的实验，要不要做由我决定。

## 踩坑记录
- **笔记本 CPU 上的 bf16 backward 极慢**：一步（4 rollout × 24 token）里，采样加 logprob 用了 3.8 s，backward 用了 183 s，AdamW 只用了 0.4 s，峰值内存约 8 GB。所以训练放到 Studio 上跑（[docs/studio.md](../docs/studio.md)），`check_grpo.py` 的一步训练对比也改成用 `--train_step` 显式开启。
- **smoke test 的前几步不能用来估时**：base 模型对前几道训练题只回答几个 token（官方日志第 1–4 步的平均长度是 6–82），速度要看回答长到几百 token 的那几步。
- 找一个奖励有对有错的例子：“Half the value of $3x-9$ ...”（答案 83）在 24 token 内 12 个种子全错，loss 恒为 0；换成 “What is $2+3$?” 后，种子 0 就得到了 `[0, 1, 0, 1]`。为什么奖励全错时 loss 恒为 0，留给自测题 2 回答。


## 没看懂 / 待追问


## 练习
- [ ]
