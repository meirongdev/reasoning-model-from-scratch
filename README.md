# Build a Reasoning Model (From Scratch) — 学习仓库

跟着 Sebastian Raschka 的 *Build a Reasoning Model (From Scratch)* 一章一章从零实现推理模型，并记录笔记和实验。

- 官方配套代码：https://github.com/rasbt/reasoning-from-scratch
- 与 AI 协作的约定：[AGENTS.md](AGENTS.md)（`CLAUDE.md` 是指向它的符号链接）

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/book-guide.md](docs/book-guide.md) | 书的结构与学习路线、前置知识（需不需要先学 LLM 那本）、参考资料 |
| [docs/environment.md](docs/environment.md) | Python/uv、依赖取舍、设备选择、常用命令 |
| [docs/experiments.md](docs/experiments.md) | 实验可以用最新技术栈，以及偏离书中设置时要守的规则 |
| [docs/workflow.md](docs/workflow.md) | 每章工作流、代码约定、常见坑清单 |
| [docs/studio.md](docs/studio.md) | 在 homelab Mac Studio 上跑训练和长评测（Ch06 起） |

## 快速开始

```bash
uv sync            # 首次会下载 torch 等依赖，体积较大
uv run jupyter lab # 打开 chXX/chXX.ipynb，从上到下运行
git config core.hooksPath .githooks  # 每个 clone 一次：push 前用 gitleaks 扫描密钥
```

Python 使用最新稳定版 3.15（见 `.python-version`）。官方包 `reasoning-from-scratch` 固定在 `0.1.21`（`0.2.0` 起限制 `Python <3.15`）；需要对照官方 notebook 和练习解答时，把官方仓库 clone 到本仓库旁边。详见 [docs/environment.md](docs/environment.md)。

## 仓库结构

```
.
├── AGENTS.md              # 给 AI 的协作约定（CLAUDE.md 为其符号链接）
├── README.md              # 本文件：进度与结果
├── docs/                  # 参考文档（见上表）
├── pyproject.toml         # 依赖（uv 管理，直接声明 torch 等库）
├── .python-version        # 最新稳定版 Python（3.15）
├── .githooks/             # 版本化的 git hooks（pre-push 跑 gitleaks）
├── ch01/ … ch08/          # 每章一个目录，镜像官方仓库的章节划分
│   ├── notes.md           # 本章笔记：要点、公式、踩坑、没看懂的问题、练习
│   ├── chXX.ipynb         # 本章 notebook：跟着书写代码、做实验、跑 sanity check
│   └── results/           # 小体积的评估结果、日志、曲线（JSON/CSV/PNG）
├── appendix/              # 附录与练习解答
└── data/ , checkpoints/   # 数据集、模型权重：已在 .gitignore 中，需要时再创建
```

目前 [ch02/ch02.ipynb](ch02/ch02.ipynb)、[ch03/ch03.ipynb](ch03/ch03.ipynb)、[ch04/ch04.ipynb](ch04/ch04.ipynb) 和 [ch05/ch05.ipynb](ch05/ch05.ipynb) 有内容，其余章节只有笔记模板。本章相关文件放本章目录，不要往根目录堆脚本。

## 进度

章节主题为我的整理，以书为准，读到时再修正。

| 章节 | 主题 | 状态 | 笔记 |
| --- | --- | --- | --- |
| Ch01 | 理解推理模型 | ☐ | [notes](ch01/notes.md) |
| Ch02 | 用预训练 LLM 生成文本 | ☑（2.2–2.9 和练习 2.1、2.2） | [notebook](ch02/ch02.ipynb) · [notes](ch02/notes.md) |
| Ch03 | 评估推理模型 | ◐（3.2–3.9 已跑通，练习未做） | [notebook](ch03/ch03.ipynb) · [notes](ch03/notes.md) |
| Ch04 | 推理时扩展提升推理 | ◐（4.2–4.6 已跑通，练习未做） | [notebook](ch04/ch04.ipynb) · [notes](ch04/notes.md) |
| Ch05 | 自我改进（self-refinement） | ◐（5.2–5.8 已跑通，练习未做） | [notebook](ch05/ch05.ipynb) · [notes](ch05/notes.md) |
| Ch06 | 用强化学习训练推理模型 | ◐（脚本与检查已就绪，训练待在 Studio 上跑） | [README](ch06/README.md) · [notes](ch06/notes.md) |
| Ch07 | 改进 GRPO | ☐ | [notes](ch07/notes.md) |
| Ch08 | 蒸馏推理模型 | ☐ | [notes](ch08/notes.md) |
| 附录 | 参考资料与练习解答 | ☐ | [appendix](appendix/) |

## 结果对比

随着章节推进，在这里记录同一评测集上各方法的成绩（模型、数据子集、解码参数、设备要写清楚）。实验允许使用比书中更新的模型和技术栈，凡是与书中设置不同的地方，请在“与书中设置的差异”一列写明（规则见 [docs/experiments.md](docs/experiments.md)）。

| 章节 | 方法 | 模型 | 评测集 / 样本数 | 准确率 | 与书中设置的差异 |
| --- | --- | --- | --- | --- | --- |
| Ch03 | 基线：贪心 + 默认模板，`number_then_full` 抽取，`max_new_tokens=2048` | Qwen3 0.6B base | MATH-500 前 10 题 | 30%（3/10） | 无；CPU（Apple M5）、PyTorch 2.15（书中表为 PyTorch 2.8，CPU 也是 30%） |
| Ch05 | 自我改进 1 轮，logprob 打分（T 0.7、top-p 0.9、批评 192 token、种子 42） | Qwen3 0.6B base | MATH-500 前 20 题 | 20%（4/20）；同 20 题贪心基线 25%（5/20），不打分 25%（5/20） | 设置同官方补充脚本；CPU（Apple M5）、PyTorch 2.15（官方为全量 500 题、CUDA：21.4%） |
