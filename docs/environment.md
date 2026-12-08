# 环境与命令

## 现状

已运行 `uv sync`（`.venv` 约 0.9 GB，`uv.lock` 已生成）。Python 3.15.2、torch 2.15.0、tokenizers 0.23.3，设备检测到 MPS，无 CUDA。以下为默认选择，可改，改了请同步更新本文件。

## Python 与依赖

- 用 **uv** 管理环境。Python 用**最新稳定版**（目前 3.15，见 `.python-version`），系统已有，无需另装。升级 Python 前先确认 torch 等依赖已有对应 wheel。
- 核实过的情况：torch 2.15、numpy、matplotlib 等都有 cp315 的 macOS arm64 wheel；`tokenizers` 用 `cp310-abi3` wheel，3.15 可用。
- 官方包 `reasoning-from-scratch` **固定在 `0.1.21`**：`0.2.0` 起它在元数据里声明 `Requires-Python <3.15`，会挡住最新 Python，而 `0.1.21` 是最后一个没有上限的版本，且是纯 Python wheel。我对比过 `0.1.21` 与 `0.3.0`：Ch2 用到的 API（`download_qwen3_small`、`Qwen3Tokenizer`、`Qwen3Model`、`KVCache`、`reset_kv_cache`）名字和签名一致，整个包只有约 99 行差异（主要在 `ch02`/`ch04`/`ch06` 辅助模块和 batched/optimized 变体，`qwen3.py` 只多了上下文长度检查）。已验证在 3.15 上可正常 import。
- 到了 Ch4 及以后，如果发现 notebook 用到的辅助函数与 0.1.21 不一致，先对照最新版本的源码再决定：升级到有上限的版本并换 Python 3.14，还是继续固定旧版。待某个版本去掉 `<3.15` 后移除这个固定。
- 需要对照官方实现（notebook、练习解答）时，把官方仓库 clone 到本仓库**旁边**（如 `../reasoning-from-scratch`），不要 clone 进本仓库。
- 若某个依赖在 3.15 上装不上或行为异常，先停下来讨论：等待上游、换用 3.14，还是个别处理。不要擅自降级 Python。

## 设备

- 选择顺序：`cuda` → `mps` → `cpu`。开发机是 macOS（Apple Silicon），大概率用 `mps`。
- 部分算子在 MPS 上不支持，或数值与 CUDA 略有差异，结果与书中数字有小幅偏差是正常的，先别当成 bug。
- bf16 的 logits 精度很粗（17–32 之间间隔 0.125），会出现精确平局。我在 MPS 上实测过：无缓存和有缓存的贪心输出在第 33 个 token 处分歧（两个候选 logit 都是 23.000）。CPU 上两者完全一致，所以 notebook 里“输出必须一致”的检查只在 CPU 上严格断言。
- Ch5 以后（涉及训练或大量采样）较吃算力。需要 GPU 的实验，先估算耗时和显存/内存，再决定本地跑、缩小规模，还是放到云 GPU 上。
- 从 Ch06 起，训练和长评测放到 homelab 的 Mac Studio 上跑，见 [studio.md](studio.md)。笔记本 CPU 上 bf16 的 backward 很慢：一步 GRPO（4 个 rollout × 24 token）约 190 秒。
- 官方说明：Ch2–Ch4 在 CPU 和 GPU 上都能顺畅运行；Ch5、Ch6 想复现结果的话建议用 GPU。

## 模型与数据

- 书中使用小规模模型（Qwen3 0.6B 量级的 base 模型）和 MATH 类数据集，具体版本以书为准。这只是**参考配置，不是约束**，见 [experiments.md](experiments.md)。
- 下载权重和数据前先确认体积。权重和数据放 `checkpoints/`、`data/`，已被 `.gitignore` 忽略。
- Qwen3 0.6B base 的权重（约 1.5 GB）和分词器放在 `checkpoints/qwen3/`，由 `download_qwen3_small` 从 Hugging Face（`rasbt/qwen3-from-scratch`）下载，备份在 Backblaze。`torch.load` 在 torch ≥ 2.6 默认 `weights_only=True`，加载 `.pth` 不会执行任意 pickle 代码。

## Git hooks（密钥扫描）

- `.githooks/pre-push` 在 push 前用 [gitleaks](https://github.com/gitleaks/gitleaks) 扫描**即将推送的 commit**（已在远端的不重复扫），发现疑似密钥就中止 push。输出中的密钥会被 `--redact` 遮住。
- hooks 路径是本地配置，不随仓库走，**每个 clone 需执行一次** `git config core.hooksPath .githooks`。需要本机装有 gitleaks（`brew install gitleaks`，当前 8.30.1）；没装时 hook 会拒绝 push 并提示。
- 被拦下时：真密钥要从历史中移除（`git reset` / `git rebase` 改写尚未推送的 commit），稳妥起见同时**作废并重新生成该密钥**；确认是误报再把 finding 的 `Fingerprint` 写进 `.gitleaksignore`。
- 紧急情况可 `git push --no-verify` 跳过，不要养成习惯。
- 手动扫全部历史：`gitleaks git --redact --verbose .`

## 常用命令

```bash
uv sync                      # 安装依赖
uv run jupyter lab           # 启动 JupyterLab，打开 chXX/chXX.ipynb
# 无头执行整本 notebook（需在仓库内执行，notebook 靠 pyproject.toml 定位仓库根目录）
uv run jupyter nbconvert --to notebook --execute --inplace ch02/ch02.ipynb
```
