# Ch07 脚本与运行手册：改进 GRPO

在 Ch06 的 GRPO 上逐步加入书中 7.3–7.6 的改进：**跟踪指标、裁剪的策略比值、KL 项、格式奖励**。训练和长评测放在 Mac Studio 上跑（MPS），见 [docs/studio.md](../docs/studio.md)。概念和笔记见 [notes.md](notes.md)。

> 状态：代码和检查已就绪，真实 0.6B 模型上的 smoke test 已通过。**已跑完 7.3 基线和 7.4（`--clip_eps 10 --inner_epochs 2`）各 100 步，并各评测了 step 50 / step 100**（前 100 题，见下面“实测结果”）。**7.5 和 7.6 没有跑**（7.6 要先下载约 1.5 GB 的 reasoning 权重）。

## 文件

| 文件 | 作用 |
| --- | --- |
| [grpo_plus.py](grpo_plus.py) | 核心实现：`sequence_logprob_and_entropy`（7.3）、`clipped_objective`（7.4）、`kl_penalty`（7.5）、`reward_format`（7.6）、`compute_grpo_loss_plus`、`train_grpo_plus` |
| [train_grpo_plus.py](train_grpo_plus.py) | 训练入口。每个改进是一个开关，**默认全关**，默认值就是 Ch06 的 GRPO（外加 7.3 的跟踪列） |
| [eval_math500.py](eval_math500.py) | MATH-500 评测（贪心、Ch03 的判分），支持 `--which_model reasoning` 和 `--attn eager` |
| [check_grpo_plus.py](check_grpo_plus.py) | 检查：和官方 `7_3`…`7_6` 脚本逐项对照，几秒钟，不需要权重 |
| `results/` | 小体积结果：`runs/<run>/` 是训练日志，`eval/` 是评测记录 |

共用代码在仓库根的 [`lib/`](../lib/)（自己用 PyTorch 重写的 Qwen3、tokenizer、采样、判分），**不 import 官方包**；官方包只出现在各 `check_*.py` 里当对照。脚本要**从仓库根目录用模块方式运行**（`uv run python -m ch07.xxx`），这样 `import lib` 和 `import ch07` 才能解析。

## 四个开关（每次只开一个，另起 `--run_name`）

| 书中小节 | 开关 | 做什么 | 官方脚本里的值 |
| --- | --- | --- | --- |
| 7.3 跟踪 | 总是开 | 额外记录优势的均值/标准差和回答的平均熵 | — |
| 7.4 裁剪比值 | `--clip_eps E --inner_epochs K` | 目标 `min(r·A, clip(r, 1−E, 1+E)·A)`，`r` 是整条回答的新旧概率之比 | `E=10`，`K=2`（7.6 里 `K=1`） |
| 7.5 KL 项 | `--kl_coeff C` | loss 加 `C · mean(log π_新 − log π_参考)`，参考模型是起点的冻结副本 | `C=0.001`（7.6 脚本的命令行默认 0） |
| 7.6 格式奖励 | `--format_reward_weight W [--conditional_reward]` | 奖励加 `W` × [`<think>` 出现在 `</think>` 之前] | `W=1.0` |

- **7.6 训练的是 reasoning 模型，不是 base 模型**：要加 `--which_model reasoning`。官方脚本也是这样（它的 README 解释了原因：reasoning 模型已经熟悉这些标签）。reasoning 权重约 1.5 GB，第一次用到时自动下载；tokenizer（11 MB）已经下载过。
- `--inner_epochs 2` 不是“重复用同一批回答”：官方脚本每个 inner epoch 都**重新采样**一批（从这一步开始时的旧策略）。所以第一个 inner epoch 里比值恒为 1，裁剪不起作用，只有第二个才有意义。这是我读官方代码得到的，书里怎么讲我没有核对。
- `--clip_eps 10` 时上限是 11，而官方 7.4 日志里序列级比值的**步均值**约 1.3–1.4（前 50 步和后 50 步都是），所以大多数步裁剪不起作用。但不是从不起作用：我后来重算了有梯度的 172 步，最大值是 17.5，超过了 11。我们自己的日志里 `policy_ratio` 是每步 8 个回答的均值，100 步里最大 2.35，**单个回答的比值没有记录**，所以不知道我们的运行里裁剪有没有触发过。想看到裁剪真的起作用，可以试更小的值，但那就是偏离官方设置，要另外记录。
- 想复现官方 7_4 / 7_5 的设置：`--clip_eps 10 --inner_epochs 2`（再加 `--kl_coeff 0.001`）。

## 和书 / 官方实现的关系

- **一致性已验证**（`check_grpo_plus.py`，小模型 + 固定 rollout）：优势、熵、奖励、loss、策略比值、KL 项、格式奖励，以及 loss 对每个参数的**梯度**，和官方 7_3、7_4（`eps` 0.2 和 10）、7_5、7_6（含 `conditional_reward`）、`skip_zero_adv` 全部一致。
- **没有验证的**：真实 0.6B 模型上的一步训练、MPS 上 SDPA 的 backward。这两项要在 Studio 上用 smoke test 看。
- **偏离官方（都不影响算法，但要知道）**：
  - 我自己重写了 Qwen3 模型。默认用 `scaled_dot_product_attention`（`--attn sdpa`），数值和官方不逐位相同（bf16 logits 差约 0.1–0.7，top-1 一致）。`--attn eager` 的算术和官方一致，logits **逐位相同**（`python -m lib.check_lib` 验证过）。要和 Ch06 的结果做严格对比，用 `--attn eager`；这个差异需要时可以单独做一次对照实验。
  - 裁剪是可选的；官方 7_4–7_6 总是开着（`clip_eps=10`）并且每步都复制一份旧模型。这里 `inner_epochs=1` 时不复制（比值恒为 1，结果相同）。
  - **每步结束后释放一次分配器缓存**（`--empty_cache_every 1`，`torch.mps.empty_cache()`），不改变任何张量和结果，只管内存。这是 Ch08 的训练在 MPS 上把内存涨到 115 GB、交换区用满之后加的（见 [ch08/README.md](../ch08/README.md)）；Ch06 的 50 步峰值只有 42.8 GB，所以这里是预防性的。
  - 训练中**不**定期评测 MATH-500（官方有 `--eval_on_checkpoint`）。评测用 `eval_math500.py` 单独跑。
  - 默认 `--checkpoint_every 50`，官方日志是 500 步的运行。

## 在 Studio 上的运行顺序

以下命令都在仓库根目录执行，长任务放 `tmux` 并用 `caffeinate -i`，做法见 [docs/studio.md](../docs/studio.md)。

**1. 检查（几秒，CPU，不需要权重）**

```bash
uv run python -m lib.check_lib --no_model        # 共用代码：tokenizer、判分、top-p、RoPE
uv run python -m lib.check_lib                   # + 模型 / 采样 / 贪心，对照官方（CPU，约 20 秒）
uv run python -m ch07.check_grpo_plus            # 本章的 loss
```

**2. smoke test：测速度和内存**

```bash
uv run python -m ch07.train_grpo_plus --steps 6 --no_save --run_name smoke7
```

看 `ch07/results/runs/smoke7/metrics.csv` 里的 `tokens_per_sec`、`step_seconds`、`memory_gb`、`entropy_avg`。再把开关逐个打开各跑几步，确认没有报错。前几步回答很短，速度不能直接外推（见 [ch06/README.md](../ch06/README.md)）。

**3. 正式训练（`--steps` 没有默认值，由你定）**

```bash
mkdir -p checkpoints/ch07/logs
PYTHONUNBUFFERED=1 caffeinate -i uv run python -m ch07.train_grpo_plus --steps N --run_name baseline \
  2>&1 | tee checkpoints/ch07/logs/baseline.log
```

**耗时估算**（依据：我在 Ch06 里实测，8 rollout × 512 token，50 步 36.9 分钟，约 44 秒/步，MPS；以下是线性外推，必须以 smoke test 为准）：

| 设置 | 每步 | 500 步（官方日志的长度） |
| --- | --- | --- |
| 7.3 基线（`inner_epochs=1`） | 约 44 秒（**实测约 31 秒**，100 步 52.8 分钟） | 约 6 小时（按实测约 4.3 小时） |
| 7.4 / 7.5（`inner_epochs=2`，每个 inner epoch 重新采样并 backward） | 约 88 秒（**7.4 实测约 63 秒**，100 步 106.4 分钟） | 约 12 小时（按实测约 8.8 小时） |
| 7.6（reasoning 模型，回答更长，更容易撞 512 上限） | 未知，可能更慢 | 未知 |

官方日志（`ch07/02_logs/*.csv`，各 500 步，单次运行，每 50 步在 MATH-500 上评测，`eval_acc` 单位是 %）的走势，对**步数**的选择很有参考价值：

| 官方日志 | 起点 | 第 50 步 | 第 100 步 | 第 500 步 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 7.3（等价于 Ch06 + 跟踪） | 15.6 | 46.2 | 43.4 | 33.0 | 峰值在第 50 步附近，之后缓慢下降；后 50 步平均熵 3.5（前 50 步 0.29） |
| 7.4（裁剪，`inner_epochs=2`） | 15.6 | 45.2 | 45.6 | 41.6 | 下降更慢；后 50 步平均熵 0.37 |
| 7.5（再加 KL 0.001） | 15.6 | 40.8 | **0.0** | **0.0** | 第 100 步起崩溃：回答撞满 1024 token、奖励 0、熵约 11.9、`kl_loss` 约 27 |
| 7.6（reasoning 模型 + 格式奖励） | 50.8 | 56.2 | 54.8 | 35.0 | 中途波动大（第 300 步 9.4） |

这些是官方单次运行的结果，我没有复现，也不知道换个种子会怎样；但它们说明：（1）Ch06 官方 README 说的“原始 GRPO 超过 50 步就不太稳定”，在这些日志里确实能看到；（2）7.5 的 KL 项在官方这次运行里**没有**防止崩溃，原因我还没有搞清楚，是值得做实验和想一想的地方。所以**步数是需要你权衡的决定**：我倾向先跑 100 步（用 `--checkpoint_every 25` 或 50 保存），看 `entropy_avg`、`avg_response_len` 和 `zero_adv` 的走势，再决定要不要继续；不必一开始就对齐官方的 500 步（约 6–12 小时）。内存：Ch06 峰值 42.8 GB；本章**实测更高**：7.3 基线 64.9 GB，7.4 73.5 GB（`memory_gb` 是 MPS 驱动持有的内存，包括分配器缓存，写日志时还没清缓存，所以高估了真正在用的；见 [docs/studio.md](../docs/studio.md)）。原因没有深究。官方日志里 7.4 的 `tokens_per_sec` 约为 7.3 的一半（24 vs 46），和“`inner_epochs=2` 耗时翻倍”的估算一致。

**4. 评测**

```bash
# base 模型训练的 checkpoint（7.3–7.5）
uv run python -m ch07.eval_math500 --n 100 --checkpoint checkpoints/ch07/baseline/qwen3-0.6B-rlvr-grpo-step00050.pth
# 7.6：reasoning 模型训练的 checkpoint，要用 reasoning tokenizer
uv run python -m ch07.eval_math500 --n 100 --which_model reasoning --checkpoint checkpoints/ch07/fmt/qwen3-0.6B-rlvr-grpo-step00050.pth
```

和 Ch06 的数字比较时，评测设置要一致：贪心、`max_new_tokens=2048`（默认）、Ch03 的判分，并写清 `--attn`。前 100 题的标准误约 ±5 个百分点，趋势看 100 题，对比用 500 题。

## 实测结果

设置：8 rollout × 最多 512 token，温度 0.8、top-p 0.9，lr 1e-5，种子 42，SDPA，bf16，MPS（M5 Max），每步清缓存；`results/runs/{baseline-100,clip-100}/`。评测：MATH-500 前 100 题，贪心，`max_new_tokens=2048`，base tokenizer，Ch03 的判分，`results/eval/`。

**训练**（`metrics.csv`，窗口均值）：

| | 7.3 基线 | 7.4（`clip_eps 10`、`inner_epochs 2`） |
| --- | --- | --- |
| 用时 | 52.8 分钟（约 31 秒/步） | 106.4 分钟（约 63 秒/步） |
| `memory_gb` 峰值 | 64.9 GB | 73.5 GB |
| 训练奖励，第 1–50 步 → 第 51–100 步 | 0.57 → 0.66 | 0.62 → 0.66 |
| 平均熵，第 1–50 步 → 第 51–100 步 | 0.235 → 0.126 | 0.179 → 0.102 |
| 平均回答长度（token） | 313 → 326 | 330 → 325 |
| 优势为 0 的步（8 个奖励全相同） | 56% → 48% | 66% → 44% |
| `policy_ratio`（每步 8 个回答的均值） | – | 均值 1.07，范围 0.58–2.35 |

两个运行里都约有 40 步至少有一个回答撞满 512 token。训练奖励的提高在两个运行里都主要发生在前 50 步，之后基本持平；每步题目不同，噪声大。

**评测**（n=100，标准误约 ±5 个点）：

| checkpoint | 正确 / 100 | 平均 token | 撞 2048 上限 | 官方日志（500 题） |
| --- | --- | --- | --- | --- |
| Ch06 GRPO step 50（对照） | 54 | 651 | 4 | 47.4% |
| 7.3 基线 step 50 | 46 | 568 | 10 | 46.2% |
| 7.3 基线 step 100 | 44 | 458 | 8 | 43.4% |
| 7.4 step 50 | 52 | 592 | 11 | 45.2% |
| 7.4 step 100 | 48 | 509 | 6 | 45.6% |

**这些数字能说什么、不能说什么**：
- **同一个算法两次运行差了 8 个点**：7.3 基线就是 Ch06 加上跟踪指标，种子相同；Ch06 step 50 是 54，基线 step 50 是 46，逐题有 24 题对错不一致。区别只有数值路径（我重写的模型 + SDPA + 每步清缓存，MPS 上不逐位相同）。这是一对样本，不是方差估计，但它说明 n=100 下单次运行之间的差距有一部分是训练轨迹的噪声。
- **看不出 7.4 比 7.3 好或差**：7.4 在 step 50、step 100 各高 6 分和 4 分，都小于上面这个 8 分的“同算法差距”。而且官方日志里两者的差异出现在 100 到 500 步之间（第 500 步 33.0 对 41.6），我们只跑了 100 步，看不到这一段。
- **step 50 到 step 100 两个运行都略降**（46 → 44，52 → 48），平均长度也变短。方向和官方 7.3 第 50 步后下降一致，但 n=100 的差值在噪声里，不是趋势。
- 7.4 起作用的是裁剪还是第二个 inner epoch（同样的步数里多了一倍的采样和更新），这批数据分不开；见上面关于 `policy_ratio` 的说明。想分开需要一个 `inner_epochs 2` 但 `clip_eps` 很大的对照，由你决定要不要做。
- 没有跑 7.5（KL 项）和 7.6（格式奖励）。官方日志里 7.5 在第 100 步起崩溃，我们没有复现，也不知道换个种子会怎样。

## 输出文件

- `results/runs/<run>/config.json`：命令行参数，以及 git commit、Python / torch 版本、芯片、内存、设备、attention 实现、开始和结束时间、完成的步数、是否中断。
- `results/runs/<run>/metrics.csv`：每步一行，列为 `step, total_steps, problem_index, loss, pg_loss, kl_loss, policy_ratio, reward_avg, rlvr_reward_avg, format_reward_avg, zero_adv, skipped_update, avg_response_len, max_response_len, adv_avg, adv_std, entropy_avg, step_seconds, tokens_per_sec, memory_gb`。`inner_epochs > 1` 时，loss、奖励、比值取这一步最后一个 inner epoch 的值，`tokens_per_sec` 按全部 inner epoch 生成的 token 算。
- `results/runs/<run>/samples.jsonl`：每步一行，记录题号、标准答案、奖励、优势，以及每个 rollout 的全文（最后一个 inner epoch 的）。
- `results/eval/<label>-<device>-n<N>.jsonl` 和 `summary.csv`：同 Ch06，`summary.csv` 多了 `which_model` 和 `attn` 两列。

## 值得想一想的几个问题（我读代码时的观察，未核对书中说法，也未做实验）

- 7.5 的 KL 项 `C · mean(log π_新 − log π_参考)` 对参数的梯度是 `C · mean(∇ log π_新)`。想想这等价于对每个回答的优势减去什么？这个项在期望上为什么不是 0？
- 7.4 里 `inner_epochs=1` 时比值恒为 1，裁剪和不裁剪的**梯度**相同。那 7.4 的稳定作用从哪里来？
- 官方日志里，7.3 的后 50 步平均熵（3.5）比 7.4（0.37）高得多，7.5 崩溃时熵约 11.9（接近均匀分布的量级吗？词表大小 151936，`ln(151936) ≈ 11.9`，可以自己算一下）。熵在训练中上升意味着什么？该怎么用 `entropy_avg`、`avg_response_len` 和 `zero_adv` 这几列去判断“正在崩”？
