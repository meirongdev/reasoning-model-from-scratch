# 在 homelab Mac Studio 上跑训练与长评测

从 Ch06 起，训练和完整评测都在 **homelab 的 Mac Studio**（Apple Silicon，MPS）上跑。

| 机器 | 做什么 |
| --- | --- |
| 笔记本 | 写代码和文档；跑轻量检查（秒级到几分钟，不对整个模型做优化器更新）；分析带回来的结果，写 notebook 和笔记 |
| Mac Studio | 训练、全量评测、下载 checkpoint；把 `chXX/results/` 带回笔记本 |

原因：在笔记本 CPU 上，bf16 模型的 backward 非常慢。一步 GRPO（4 个 rollout × 24 token）就要约 190 秒，内存约 8 GB。正式训练一步是 8 个 rollout × 最多 512 token。各章的具体命令见本章的 README，例如 [ch06/README.md](../ch06/README.md)。

## 第一次准备

```bash
git clone git@github.com:meirongdev/reasoning-model-from-scratch.git
cd reasoning-model-from-scratch
brew install uv tmux          # 已安装就跳过
uv sync                       # .venv 约 0.9 GB；没有 Python 3.15 时 uv 会自动下载
uv run python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

- 版本要和笔记本一致：Python 3.15、`uv.lock` 锁定的 torch（目前是 2.15）、`reasoning-from-scratch==0.1.21`。`config.json` 会记录这些版本，两边对不上时结果不可直接比较。
- 如果要从 Studio push：先运行 `git config core.hooksPath .githooks`，再 `brew install gitleaks`（见 [environment.md](environment.md#git-hooks密钥扫描)）。
- 记下芯片和内存（`sysctl -n machdep.cpu.brand_string hw.memsize`），之后填进笔记的结果表。训练脚本也会自动写进 `config.json`。

需要下载的东西，脚本会在第一次用到时自动下载，体积如下：

| 内容 | 大小 | 位置（已被 git 忽略） |
| --- | --- | --- |
| Qwen3 0.6B base 权重和分词器 | 约 1.5 GB | `checkpoints/qwen3/` |
| MATH 训练集（12,000 题） | 11 MB | `data/math_train.json` |
| MATH-500 测试集 | 0.5 MB | `data/math500_test.json` |
| 官方 GRPO checkpoint（可选） | 约 1.5 GB | `checkpoints/official-no_kl/` |

## 长任务不中断

SSH 断开时任务不能停，机器也不能睡眠：

```bash
tmux new -s ch06                               # 断开后用 tmux attach -t ch06 回来
mkdir -p checkpoints/ch06/logs
PYTHONUNBUFFERED=1 caffeinate -i uv run python ch06/train_grpo.py --run_name main \
  2>&1 | tee checkpoints/ch06/logs/main.log
```

- `caffeinate -i` 只在命令运行期间阻止系统空闲睡眠，命令结束后自动失效。
- 终端日志放在 `checkpoints/` 下，不进 git。它和 `metrics.csv`、`samples.jsonl` 的内容重复，只用来排查问题。
- 看进度：`tail -f ch06/results/runs/main/metrics.csv`。`memory_gb` 列是 MPS 驱动当前分配的内存。
- 要停就在 tmux 里按 Ctrl-C：训练脚本会保存一个 `-interrupt` checkpoint。训练不能续跑，评测可以用 `--resume` 续跑。

## MPS 注意事项

- **结果不保证逐位可复现**。MPS 上同一种子不一定得到相同的 token（见 [environment.md](environment.md#设备) 里 bf16 平局的例子）。需要逐位对照时用 CPU，`check_grpo.py` 默认就跑在 CPU 上。比较不同运行时，看趋势和全量准确率，不要逐 token 对比。
- **内存**：MPS 用统一内存，官方给的内存需求见本章 README。显存不够报错时，先确认没有别的大进程。减少 rollout 数或 token 数会改变实验，算偏离，要记录。
- **MPS 的分配器缓存会越涨越大，长任务要定期释放**。Ch08 蒸馏第一次完整训练时，样本长度每步都不同，`memory_gb`（`torch.mps.driver_allocated_memory`，含缓存）涨到 115 GB（机器共 128 GB），交换区用满，训练几乎停住。解决办法是每隔几步调用 `torch.mps.empty_cache()`（Ch08 每 10 步，Ch07 每步；代码在 `lib/runtime.py` 的 `free_cached_memory`），它不改任何张量和结果（同样的数据和种子，第 50 步的 loss 逐位相同），之后 Ch08 全程 29–47 GB。教训：（1）长训练开始时就盯 `memory_gb` 和交换区（`sysctl vm.swapusage`），不要等它爆；（2）`memory_gb` 含缓存，所以会高估真正在用的内存，但缓存涨到顶就会开始换页，不能忽略。
- **本机实测的峰值内存**（`memory_gb`，含缓存）：Ch06 GRPO 50 步 42.8 GB；Ch07 7.3 基线 64.9 GB、7.4 73.5 GB；Ch08 蒸馏 46.6 GB（加了定期释放之后）。官方给的 Ch06 内存需求是 20.31 GB（8 × 512），我们高很多，主要是缓存的缘故，没有逐项拆分。
- 遇到 MPS 不支持的算子报错时，可以设 `PYTORCH_ENABLE_MPS_FALLBACK=1` 回退到 CPU（会变慢）。用了就在笔记里注明。

## 带回结果

只带 `chXX/results/`（小文件：CSV、JSONL、JSON），checkpoint 留在 Studio 上。

**方式 A：git（推荐，有记录）**：在 Studio 上开分支，只提交 results：

```bash
git switch -c ch06-studio-results
git add ch06/results
git commit -m "Add Ch06 GRPO training logs and MATH-500 evals from the Mac Studio"
git push -u origin ch06-studio-results
```

回到笔记本后 `git fetch` 并合并这个分支。

**方式 B：rsync（不产生 commit）**：在笔记本上执行：

```bash
rsync -av <studio>:<repo路径>/ch06/results/ ch06/results/
```

不要带回或提交的东西：`checkpoints/`（每个 1.5 GB）、`data/`、`.venv/`、终端日志。提交前用 `git status` 确认，只看到 `chXX/results/` 下的小文件才提交。需要在笔记本上用某个 checkpoint 时，单独 rsync 那一个文件到同样的 `checkpoints/...` 路径。
