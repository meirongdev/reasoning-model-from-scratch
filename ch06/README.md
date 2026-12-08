# Ch06 脚本与运行手册：GRPO（RLVR，无 KL）

本章的训练和完整评测放在 **homelab 的 Mac Studio** 上跑（MPS）。笔记本上只写代码、跑轻量检查，不训练。Studio 的环境准备、长任务防中断、结果带回见 [docs/studio.md](../docs/studio.md)。概念和自测题见 [notes.md](notes.md)，讲解和结果分析之后放进 `ch06.ipynb`。

## 文件

| 文件 | 作用 |
| --- | --- |
| [grpo.py](grpo.py) | 核心实现，按书 6.5–6.11 的顺序：`sample_response`、`reward_rlvr`、`compute_advantages`、`sequence_logprob`、`compute_grpo_loss`、`train_grpo` |
| [common.py](common.py) | 路径、设备选择、加载模型、记录运行环境（不含主机名和用户路径） |
| [check_grpo.py](check_grpo.py) | 训练前的检查：在 CPU 上逐项和官方 `reasoning_from_scratch.ch06` 对比 |
| [train_grpo.py](train_grpo.py) | 训练入口：每步写日志，按间隔保存 checkpoint，Ctrl-C 时也保存 |
| [eval_math500.py](eval_math500.py) | MATH-500 评测，做法同 Ch03（贪心、KV cache、默认模板、`max_new_tokens=2048`、`number_then_full` 抽取）；逐题追加写入，可 `--resume` |
| `results/` | 小体积结果，可以提交：`runs/<run>/` 是训练日志，`eval/` 是评测记录 |

checkpoint 写到 `checkpoints/ch06/<run>/`（每个约 1.5 GB，已被 git 忽略）。

## 和书 / 官方实现的关系

- **一致性已验证**：`check_grpo.py` 在笔记本 CPU（M5、PyTorch 2.15）上全部通过。同一种子下，采样的 token、奖励、优势、loss 都和官方一致；加 `--train_step` 时还会比对一步 AdamW 更新，结果和官方 `train_rlvr_grpo` 的权重逐位相同。
- **默认超参**取自官方补充脚本 `ch06/02_rlvr_grpo_scripts_intro`，也就是官方结果表里 47.4% 那一行：50 步、8 个 rollout、512 个新 token、temperature 0.8、top-p 0.9、lr 1e-5、种子 42。书中函数签名的默认值更小（`num_rollouts=2`、`max_new_tokens=256`），只用来演示。
- **不影响训练结果的改动**：
  - 先采样完全部 rollout 再算 logprob（书里是每采一个就算一个；打分不消耗随机数，结果相同，已验证）。
  - 每步都写 `metrics.csv` 和 `samples.jsonl`。
  - 每 10 步存一个 checkpoint（官方是 50 步），方便画学习曲线；不在整 10 步结束时补存一个 `-final`。
- **会改变训练的开关**，默认关闭，开了就算偏离，要在 notes 和 README 结果表里写明：
  - `--skip_zero_adv`：奖励全相同时跳过 backward 和 optimizer step。省时间，但这些步不再有 AdamW 的权重衰减和动量更新。
  - `--sample_on_device`：在 GPU 上抽 token。官方说快约 20%，但随机数和 CPU 抽样不同。
- **不支持断点续训**（官方也不支持）：checkpoint 只存权重，不存优化器状态，数据也会从第 1 题重新开始。训练中断了就从头跑，或者把中断前的 checkpoint 当作“N 步”的结果来评测。

## 在 Studio 上的运行顺序

以下命令都在仓库根目录执行。长任务放在 `tmux` 里，并用 `caffeinate -i` 防止睡眠，做法见 [docs/studio.md](../docs/studio.md)。

**1. 检查（约 1 分钟，CPU）**

```bash
uv run python ch06/check_grpo.py               # 首次运行会下载 base 权重（约 1.5 GB）
uv run python ch06/check_grpo.py --train_step  # 可选：再比对一步训练；CPU 上约 7 分钟、约 12 GB 内存（估算）
```

**2. smoke test：测速度和内存（不存 checkpoint）**

```bash
uv run python ch06/train_grpo.py --steps 6 --no_save --run_name smoke
```

看 `ch06/results/runs/smoke/metrics.csv` 里的 `tokens_per_sec`、`step_seconds`、`memory_gb`。**前几步的速度不能直接外推**：官方日志里第 1–4 步的平均回答只有 6–82 个 token，第 5 步才到 486 个。只看 `avg_response_len` 在几百以上的那几步：

```
预计分钟数 ≈ 50 步 × 8 个 rollout × 约 500 token ÷ tokens_per_sec ÷ 60
```

500 这个数来自官方日志前 50 步的平均长度（约 457）和官方表里 step 50 模型的平均长度（586），是我的取值。官方日志的硬件没有注明，速度约 50 tokens/s；这里的 tokens/s 是“生成的 token 数 ÷ 整步时间”，包含了训练时间，折算下来 50 步约 63 分钟。在 MPS 上会快还是慢，以 smoke test 实测为准。

**3. 正式训练**

```bash
mkdir -p checkpoints/ch06/logs
PYTHONUNBUFFERED=1 caffeinate -i uv run python ch06/train_grpo.py --run_name main \
  2>&1 | tee checkpoints/ch06/logs/main.log
```

会产出 `checkpoints/ch06/main/qwen3-0.6B-rlvr-grpo-step000{10,20,30,40,50}.pth`（共约 7.5 GB）和 `ch06/results/runs/main/`。其余超参保持默认；要改的话一次只改一个，并另起一个 `--run_name`。

**4. 评测**

先小样本，再全量。每题都会写入 `ch06/results/eval/<label>-<device>-n<N>.jsonl`，中断后加 `--resume` 接着跑。

```bash
# 学习曲线：base 和 5 个 checkpoint，各评前 100 题
uv run python ch06/eval_math500.py --n 100
uv run python ch06/eval_math500.py --n 100 --checkpoint checkpoints/ch06/main/qwen3-0.6B-rlvr-grpo-step000{10,20,30,40,50}.pth

# 和官方表对比：全量 500 题
uv run python ch06/eval_math500.py --n 500
uv run python ch06/eval_math500.py --n 500 --checkpoint checkpoints/ch06/main/qwen3-0.6B-rlvr-grpo-step00050.pth
```

label 由目录名和步数组成，例如 `main-step00050`。每次评测结束都会往 `ch06/results/eval/summary.csv` 追加一行。

评测耗时主要取决于回答长度。官方表里 base 平均 79 个 token，500 题总共约 4 万 token；step 50 的模型平均 586 个 token，总共约 29 万 token，差了 7 倍多。训练时最多生成 512 个 token，评测按 Ch03 的做法最多 2048 个（官方 README 说明的就是这样）。**训练后的模型全量评测可能要几个小时，先用 `--n 20` 计时，再决定跑多少**（推断，未实测）。

**5. 可选：官方 checkpoint 对照（约 1.5 GB 下载）**

用来区分差异来自“我的训练”还是“我的评测 / 设备”：

```bash
uv run python -c "from reasoning_from_scratch.qwen3 import download_qwen3_grpo_checkpoints as d; \
d(grpo_type='no_kl', step='00050', out_dir='checkpoints/official-no_kl')"
uv run python ch06/eval_math500.py --n 500 --checkpoint checkpoints/official-no_kl/qwen3-0.6B-rlvr-grpo-step00050.pth
```

label 会是 `official-no_kl-step00050`。

**6. 带回结果**：只带 `ch06/results/`，checkpoint 留在 Studio 上，方法见 [docs/studio.md](../docs/studio.md#带回结果)。

## 资源预估

| 项目 | 数值 | 来源 |
| --- | --- | --- |
| 磁盘 | base 权重 1.5 GB + 5 个 checkpoint 7.5 GB（+ 官方 checkpoint 1.5 GB）+ `.venv` 约 0.9 GB + 数据 12 MB | 实测文件大小 |
| 内存（8 rollout × 512 token） | 20.31 GB；8 × 1024：30.50 GB；8 × 256：15.60 GB；4 × 512：12.80 GB | 官方 `ch06/02_rlvr_grpo_scripts_intro/README.md`（设备未注明） |
| 训练时间 | 用 smoke test 测；官方日志的折算约 63 分钟 / 50 步 | 见上面第 2 步 |
| 日志大小 | `samples.jsonl` 约 1 MB / 50 步；每个评测 jsonl 每 100 题约 0.5 MB | 估算 |

如果内存不够而要减少 rollout 数或 token 数，这就是偏离，会影响效果（官方 README 原话："will likely negatively affect the performance"），要记录下来。

## 输出文件

- `results/runs/<run>/config.json`：命令行参数，以及 git commit、Python / torch / 官方包版本、芯片、内存、设备、dtype、开始和结束时间、完成的步数、是否中断。
- `results/runs/<run>/metrics.csv`：每步一行，列为 `step, total_steps, problem_index, loss, reward_avg, zero_adv, skipped_update, avg_response_len, max_response_len, step_seconds, tokens_per_sec, memory_gb`。
- `results/runs/<run>/samples.jsonl`：每步一行，记录题号、标准答案、奖励、优势，以及每个 rollout 的全文。
- `results/eval/<label>-<device>-n<N>.jsonl`：每题一行（标准答案、抽取结果、对错、token 数、耗时、全文）；`results/eval/summary.csv` 是每次评测的汇总。

## 结果怎么对比

官方表（`ch06/02_rlvr_grpo_scripts_intro/README.md`，MATH-500 全量，设备未注明）：base 15.2%（平均 79 token）；Ch06 GRPO 无 KL，50 步、8 rollout、512 token：47.4%（平均 586 token）；100 步：44.0%。官方 README 还提醒：原始 GRPO 用这组设置训练超过 50 步不太稳定，这正是 Ch07 要解决的问题。

- 比较时写清设备、样本数和 PyTorch 版本。MPS 和官方设备的数值路径不同，结果有几个百分点的差异是正常的。
- 前 100 题的标准误约 ±5 个百分点，500 题约 ±2.2 个百分点。学习曲线用 100 题看趋势，和官方数字的比较用 500 题。
- 不要为了接近 47.4% 去调参、换种子或挑 checkpoint。结果不好就如实记录，再分析原因（回答长度、格式、奖励曲线）。
