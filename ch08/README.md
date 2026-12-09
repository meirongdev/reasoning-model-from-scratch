# Ch08 脚本与运行手册：蒸馏（监督微调）

和 Ch06/Ch07 不同，这一章**没有奖励、没有采样**：拿教师模型（DeepSeek-R1 或 Qwen3-235B）已经写好的推理过程和答案，对 Qwen3 0.6B 做普通的下一个 token 预测（SFT）。训练和长评测放在 Mac Studio 上跑（MPS），见 [docs/studio.md](../docs/studio.md)。概念和笔记见 [notes.md](notes.md)。

> 状态：代码和检查已就绪，并已在 Mac Studio 上用 Qwen3-235B 数据训练过 1 个 epoch（5733 步，46 分钟，实测数字见下面“实测结果”）。评测做了前 100 题：47/100 = 47.0%（`max_new_tokens=4096`，贪心），但有 34 题撞到 4096 上限，见下面“实测结果”。

## 文件

| 文件 | 作用 |
| --- | --- |
| [distill.py](distill.py) | 核心实现：读数据、`format_distilled_answer`（训练目标文本）、`build_examples`（分词，记下 prompt 长度）、`compute_example_loss`（只对答案 token 算交叉熵）、`train_distillation` |
| [train_distill.py](train_distill.py) | 训练入口；`--data` 必填（教师选哪个由你定，没有默认值） |
| [eval_math500.py](eval_math500.py) | MATH-500 评测（贪心、Ch03 的判分）；蒸馏后的模型要加 `--which_model reasoning --max_new_tokens 4096` |
| [generate_teacher_data.py](generate_teacher_data.py) | 用本机 OpenAI 风格的服务（omlx 上的 Qwen4-35B-A3B）生成教师轨迹，输出字段和书里的蒸馏数据一致；也用来做吞吐和教师准确率的小规模试探。检查：[check_teacher_generation.py](check_teacher_generation.py)（桩服务器，不碰真实模型） |
| [check_distill.py](check_distill.py) | 检查：和官方 `distill.py` 逐个函数对照，包括同样的数据顺序下训练 2 个 epoch 后权重**逐位相同**；几秒钟，不需要权重和数据 |
| `results/` | 小体积结果：`runs/<run>/{config.json,metrics.csv}` 和 `eval/` |

共用代码在仓库根的 [`lib/`](../lib/)，**不 import 官方包**；官方代码只出现在 `check_*.py` 里当对照。脚本要**从仓库根目录用模块方式运行**（`uv run python -m ch08.xxx`）。

## 训练的是什么

```
prompt  = 书里的数学 prompt（用 reasoning tokenizer 套上 chat 模板）
answer  = <think>{message_thinking}</think>\n\n{message_content} + EOS(<|im_end|>)
loss    = 只在 answer 的 token 上算的交叉熵（position P-1 … T-2 预测 token P … T-1；P 是 prompt 长度）
```

- 每步一个样本（batch size 1），AdamW，lr 1e-5，梯度裁剪 1.0，和官方一致。
- **权重从 base 模型开始**，但 tokenizer 用 reasoning 的（里面 `<think>` / `</think>` 是单个特殊 token，id 151667 / 151668；base tokenizer 会把它们拆成好几个 token）。这是官方 `--use_think_tokens` 的做法。
- `--no-think_tokens`：改用 base tokenizer 和纯文本 `{thinking}\n\n{content}`，评测时用 `--which_model base`。官方脚本**自己的**默认就是这个（不加 think 标签），而且默认 `epochs=2`、`lr=5e-6`；官方 README 表格里的各行用的是 `--use_think_tokens --epochs 3 --lr 1e-5 --max_seq_len 2048 --grad_clip 1.0 --validation_size 25`，**本脚本的默认值就是这一组**。
- 数据里缺 `problem` 或 `message_content` 为空的记录会被跳过，并在开头打印数量；超过 `--max_seq_len`（2048）的样本被丢掉；然后留 25 条做验证集。

## 和官方实现的关系

- **一致性已验证**（`check_distill.py`）：目标文本、分词后的样本（含官方仓库自带的 5 条示例数据）、过滤、划分、loss 数值，以及整个训练循环——同样的数据顺序下，2 个 epoch 后权重逐位相同。
- **没有验证的**：真实 0.6B 模型上的一步训练（MPS 上 SDPA 的 backward、内存）。这要用 smoke test 看。
- **偏离官方**（都不改变算法，但要知道）：
  - loss 用 **float32 的 logits** 算（官方用 bf16 的 logits）。数值上更准，但和官方日志里的 loss 不会逐位相同。
  - 日志里的 `train_loss` 是最近 `log_every` 步的**平均**（官方只记最后一步的值，噪声很大，因为每步只有一个样本）。
  - 自己重写的 Qwen3 默认用 `scaled_dot_product_attention`（`--attn sdpa`）；`--attn eager` 的算术和官方一致。
  - **每 10 步释放一次分配器缓存**（`--empty_cache_every 10`，`torch.mps.empty_cache()`）。这不改变任何张量和结果（同样的数据和种子，第 50 步的 loss 逐位相同），只管内存：不清的话，MPS 的缓存会随着样本长度不断变化而增长，第一次完整训练到第 1150 步时已占 115 GB（机器共 128 GB），交换区用满，训练几乎停住，我只能中止（记录留在 `results/runs/qwen235b-1ep-aborted-swap/`）。清理后完整的 5733 步里内存在 29–47 GB 之间，速度不变；两次运行前 3 个日志点（第 50、100、150 步）的训练和验证 loss 逐位相同。官方脚本说“最多约 15 GB”，没有碰到这个问题（它跑在 CUDA 上，分配器不同）。
  - 官方的批处理版本 `distill_batched.py` 没有实现。
  - 默认没有中途 checkpoint，只在每个 epoch 结束时保存；`--checkpoint_every N` 可以多存。

## 数据

数据来自 Hugging Face 数据集 [rasbt/math_distill](https://huggingface.co/datasets/rasbt/math_distill)（官方 README 里引用的位置），第一次用到时下载到 `data/`（已 git-ignore）：

| `--data` | 大小（约） | 说明 |
| --- | --- | --- |
| `deepseek-r1-math-train` | 约 103 MB | 官方日志里每个 epoch 6682 步（共 20046 步） |
| `qwen3-235b-a22b-math-train` | 约 132 MB | 每个 epoch 5746 步（共 17238 步） |
| `deepseek-r1-math500`、`qwen3-235b-a22b-math500` | — | 按名字推断是教师在 **MATH-500 测试题**上的回答（我没有打开核对）。**不要拿它们训练**，否则评测就泄漏了；脚本不会拦你 |

也可以给一个自己的 JSON 文件，格式是记录的数组，每条至少要有 `problem` 和 `message_content`，`message_thinking` 可选：

```json
{"problem": "Compute 1/2 + 1/6.", "gtruth_answer": "2/3",
 "message_thinking": "Common denominator 6: 3/6 + 1/6.", "message_content": "The sum is \\boxed{\\tfrac{2}{3}}."}
```

下载前需要你确认（见下面“需要你决定”）。

## 在 Studio 上的运行顺序

以下命令都在仓库根目录执行，长任务放 `tmux` 并用 `caffeinate -i`，做法见 [docs/studio.md](../docs/studio.md)。

**1. 检查（几秒，CPU，不需要权重和数据；第一次会下载 11 MB 的 reasoning tokenizer）**

```bash
uv run python -m ch08.check_distill
```

**2. smoke test：测速度和内存（需要先下载一份教师数据，100–130 MB）**

```bash
uv run python -m ch08.train_distill --data deepseek-r1-math-train --dataset_size 200 --epochs 1 --log_every 20 --no_save --run_name smoke8
```

看开头那行统计（跳过了多少条、多少条超长、平均多少 token），以及 `ch08/results/runs/smoke8/metrics.csv` 里的 `tokens_per_sec`、`memory_gb`、`train_loss` / `val_loss`。**用 `steps ÷ 每步秒数` 去外推全量训练的时间**，不要直接信下面的数字。

注意 `memory_gb` 在这里是 MPS 驱动持有的内存，含分配器缓存；smoke test 只有 128 步，看不出缓存会涨多少。我第一次就是因为没发现这点，到第 1150 步才发现内存到了 115 GB（见上面的偏离一节）。现在默认每 10 步清一次缓存；**正式训练前，如果改了数据或批大小，先跑几百步看内存是否稳定**。

**3. 正式训练**

```bash
mkdir -p checkpoints/ch08/logs
PYTHONUNBUFFERED=1 caffeinate -i uv run python -m ch08.train_distill --data qwen3-235b-a22b-math-train --run_name qwen235b \
  2>&1 | tee checkpoints/ch08/logs/qwen235b.log
```

**官方给的数字**（官方 README，不是我测的）：上面这个设置约 30 分钟（H100）或约 3 小时（DGX Spark），最多约 15 GB 内存。

**我在 M5 Max 上的实测**（Qwen3-235B 数据，1 个 epoch，MPS，sdpa，`--empty_cache_every 10`）：5733 步共 46.1 分钟，约 1950 token/s（按答案 token 算），每步约 0.5 秒；`memory_gb` 在 29–47 GB 之间（含分配器缓存）。蒸馏每步是一次前向 + 反向、没有生成，所以比 Ch06 的 RLVR 快得多（Ch06 约 44 秒/步）；3 个 epoch 约 2.3 小时（线性外推，没有实测）。官方的 5746 / 6682 步里，**步数对不上**：用官方的 tokenizer 和官方的函数在我下载的同一份数据上算，12000 条里有 5758 条不超过 2048 token，留 25 条验证后是 5733 步，和我的实现逐条一致；官方 README 的 5746 可能来自另一个版本的数据，我无法确认。

磁盘：每个 checkpoint 约 1.5 GB，3 个 epoch 约 4.5 GB；两份教师数据各训练一次约 9 GB；本机还剩约 250 GB，没问题。

**4. 评测**

```bash
uv run python -m ch08.eval_math500 --n 100 --which_model reasoning --max_new_tokens 4096 \
  --checkpoint checkpoints/ch08/qwen235b/qwen3-0.6B-distill-step05746-epoch1.pth
```

官方表格是 500 题、`max_new_tokens=4096`、`--which_model reasoning`。评测很慢：蒸馏后的回答带着很长的推理过程。实测 n=20（epoch-1 checkpoint）用了 7.7 分钟，平均 1910 token（Ch06 的评测约 640），6/20 撞到 4096 上限；按这个速度，500 题约 3.2 小时（线性外推，且那 7.7 分钟里有一部分和 Ch07 的训练共用 GPU）。n=100 实测 34.9 分钟（独占 GPU），线性外推到 500 题约 2.9 小时。所以**先用 `--n 20` 或 `--n 100` 看耗时，再决定每个 checkpoint 跑多少题**。前 100 题的标准误约 ±5 个百分点，500 题约 ±2.2。

### 官方的结果（供对照，没有复现）

| 教师数据 | epoch | MATH-500（500 题） | 验证集 loss |
| --- | --- | --- | --- |
| base（Ch03） | – | 15.2% | – |
| reasoning（Ch03） | – | 48.2% | – |
| DeepSeek R1 | 1 / 2 / 3 | 30.6% / 32.4% / 33.6% | 0.5436 / 0.5349 / 0.5343 |
| Qwen3 235B A22B | 1 / 2 / 3 | 45.0% / 43.8% / 44.2% | 0.4043 / 0.3963 / 0.3948 |

我们的评测是在 MPS 上，数值不会和官方逐位相同；比较时要写清设备、题数、`max_new_tokens` 和 `--attn`。

## 实测结果

Qwen3-235B 数据，1 个 epoch，种子 42，MPS（M5 Max），记录在 `results/runs/qwen235b-1ep/`：

| 项目 | 结果 |
| --- | --- |
| 数据 | 12000 条，6242 条超过 2048 token 被丢弃，剩 5758 条（保留的平均 1025 token）；5733 训练 + 25 验证 |
| 训练 | 5733 步，46.1 分钟；训练 loss（每 50 步平均）从约 0.50 降到约 0.36；`memory_gb` 峰值 46.6 GB |
| 验证 loss（25 条） | base 权重 0.601 → epoch 1 后 0.326。官方表里同一行是 0.4043，**对不上**。我查了数值精度：用官方的 bf16 logits 公式在同一批验证样本上算是 0.3263，和我的 0.3260 几乎一样，所以不是精度造成的；更可能是官方用的数据版本不同，验证集的 25 条也不同（步数同样对不上，见上），但我无法确认 |
| MATH-500 前 20 题（`max_new_tokens=4096`，reasoning tokenizer，贪心） | 8/20 = 40%；6/20 撞到 4096 上限，其中 2 题被判对；带 `\boxed{}` 的 14 题里 6 题对。**只算带 `\boxed{}` 的是 6/20 = 30%**。n=20 的标准误约 ±11 个百分点，只能说明评测流程是通的，不能和官方的 45.0%（500 题）比 |

**撞到上限却被判对的那 2 题**：看了内容，模型在 `<think>` 里已经算出了正确答案，然后一直循环“Wait, let me check again”，没有输出 `</think>` 和 `\boxed{}`，Ch03 的判分在没有 `\boxed` 时退回“取最后一个数字”，恰好取到正确答案。判分逻辑我没有改（和 Ch03 一致，也是官方 README 的评测方式），但这意味着准确率偏乐观，评测结果里要把“带 `\boxed{}` 的正确数”和“撞上限的题数”一起看。

**前 100 题（`max_new_tokens=4096`，reasoning tokenizer，贪心，MPS）**【实测】：

| 项目 | 结果 |
| --- | --- |
| 正确 | 47/100 = **47.0%**，用时 34.9 分钟，平均 1961 token |
| 没撞上限 | 66 题，全部带 `\boxed{}`，其中 43 题对（65%） |
| 撞到 4096 上限 | 34 题，其中 4 题被判对（靠“取最后一个数字”的退路，没有 `\boxed{}`） |
| **只算带 `\boxed{}` 的** | 43/100 = 43% |

- 官方 epoch 1 是 45.0%（500 题）。47.0% 在 n=100 的标准误（±5）之内，说明大体一致，不能说谁更好。
- 撞上限的题**不只是难题**：Ch06 的 step 50 模型在这 34 题上答对 15 题（44%），在其余 66 题上答对 39 题（59%）。
- 有 34% 的回答没有写完。我的推断（没有对照实验）是贪心解码是原因之一：Qwen3 模型卡对 thinking 模式明确写了不要用贪心，容易无休止重复。要验证就用采样解码（温度 0.6、top-p 0.95）重评同一个 checkpoint，其余不变；`lib/generate.py` 现在没有 top-k，要加（见 [docs/post-training.md](../docs/post-training.md) 的实验 A）。
- 对照 Ch06：同样的前 100 题，Ch06 step 50 是 54/100（平均 651 token）。蒸馏模型这一次没有更好；两者逐题不一致的有 29 题（Ch06 独对 18，蒸馏独对 11），平均回答长度差 3 倍。

## 试探：用本机的 Qwen4-35B-A3B 当教师（50 题）

2026-12-09 做的小规模试探，只生成了 50 条，**没有训练**，也没有生成正式数据。`results/teacher/pilot-qwen4/`（`summary.json` 和 `config.json` 进 git；`records.jsonl` 是模型原文，约 100 KB，被 `.gitignore` 忽略，只在本机）。命令：

```bash
uv run python -m ch08.generate_teacher_data --run_name pilot-qwen4 --rounds 1:6,4:16,8:28 --max_tokens 8192
```

设置：服务是本机 omlx（`127.0.0.1:8000`，对话接口不需要密钥），模型名 `Qwen__Qwen4-35B-A3B`；据服务的部署记录，它是 4-bit 混合精度的 MLX 版本，质量没有和 bf16 比较过（这里没有复核）。题目是书里训练数据的前 50 题（只用题面和标准答案，不用 235B 教师的轨迹），书里的数学 prompt 作为一条用户消息，温度 0.6、top-p 0.95（这是 Qwen3 模型卡的建议，**我没有核对 Qwen4 的**），`max_tokens` 8192。服务把思考过程放在单独的 `reasoning_content` 字段，答案在 `content` 里，50 条都是这样。

**吞吐**【实测，一次运行】：

| 并发 | 题数 | 墙钟 | 生成 token | 聚合 token/s | 每个请求平均 token/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 6 | 16.3 秒 | 1917 | 117.8 | 117.5 |
| 4 | 16 | 91.3 秒 | 16052 | 175.8 | 62.0 |
| 8 | 28 | 32.9 秒 | 10078 | 305.9 | 43.5 |

这张表**不能当成并发扩展曲线**：三轮用的是不同的题（平均 320 / 1003 / 360 token），并发 4 那一轮里有一条 8192（撞上限）、一条 2837、一条 1714 的长轨迹，墙钟由它们拖长；每个设置只跑了一次；这个服务是共享的，当时有没有别的客户端我没有查。只能说：并发 8、短轨迹的一批达到了约 306 token/s，单路约 118 token/s。

**轨迹长度**【实测】：生成 token 的中位数 292，90 分位 592，最大 8192（50 条里 1 条撞上限）。用 reasoning tokenizer 套上 `<think>…</think>` 后：中位数 388，90 分位 684，49 条里 48 条不超过 2048。对比书里的 Qwen3-235B 数据：平均约 3800 token，12000 条里只有 5758 条（48%）不超过 2048。**也就是说这个教师的思考很短**，换教师同时换了推理风格和长度，不是只换了“质量”；这是教师自己的特点，不是我设置的。

**教师自己的准确率**【实测，但要看细节】：Ch03 的判分下 40/50 = 80%（只认 `\boxed{}` 和退回取最后一个数字，结果相同）。我读了没被判对的 10 条的结尾（只读了结尾，没有通读）：1 条撞上限没有答案；7 条看起来数学上相等，但写成了 `a = 10`、`k = -16.5`（标准答案 `k = \frac{-33}{2}`）、`2`（标准答案 `2 \text{ euros}`）、`2, 3, 4`（标准答案 `2, 3, \text{ and } 4`）这类，Ch03 的判分不认；1 条（区间）看起来是真的错了；1 条（带 `\$` 的金额）我看不出来。这是我的判断，没有逐条验算。所以：80% 低估了教师；而且**如果用这个判分去过滤轨迹，会丢掉一批内容正确的**，是否过滤、怎么过滤要你定。

**如果要全量生成**（估算，规模没有实测）：50 条平均约 560 token（含那条 8192）。12000 题约 670 万 token，按 118 token/s 约 16 小时，按 306 token/s 约 6 小时；3000 题约 1.5–4 小时。生成期间会占用这个共享服务，评测和训练最好不要同时跑。

和书里 235B 数据对比时的设计要点：教师不同、轨迹长度不同，丢弃的比例也不同（2048 的上限下 235B 保留约 48%，这个教师约 98%），所以保留下来的题目集合不一样。要把“教师”当单变量，需要先决定怎么对齐题目（例如两边都只取这批题里都保留的）。

## 需要你决定（我没有替你定）

1. **先用哪个教师**：官方结果里 Qwen3 235B 的数据明显更好（44–45% vs 31–34%）。它的文件反而更大（132 MB vs 103 MB），但官方日志里每个 epoch 的训练步数更少（5746 vs 6682），原因我没查（可能是记录条数不同，也可能是更多样本被过滤掉）。想对照书里两行的差距就两个都跑；只跑一个的话，我倾向先 Qwen3 235B。选哪个、是否两个都跑，由你定。
2. **要不要下载**：教师数据约 100–130 MB；reasoning 的 tokenizer 已经下载过（11 MB）。reasoning **权重**（约 1.5 GB）只有 Ch07 的 7.6 和“评测书里的 reasoning 模型做对照”才会用到，Ch08 训练本身从 base 权重开始，不需要。
3. **跑多少个 epoch / 评测多少题**：官方是 3 个 epoch。Qwen3 数据的三个 epoch 在 43.8–45.0% 之间波动，没有趋势；R1 数据从 30.6% 升到 33.6%，一共 +3 个点，和 500 题的标准误（约 ±2.2）同量级。所以先跑 1 个 epoch 就能看到大部分效果，但多跑是否值得，由你判断（每个 epoch 同时会存一份 checkpoint，可以事后各评一次）。

## 输出文件

- `results/runs/<run>/config.json`：命令行参数，git commit、Python / torch 版本、芯片、内存、设备、attention 实现、记录数 / 跳过数 / 超长数 / 训练和验证样本数、开始和结束时间、总耗时。
- `results/runs/<run>/metrics.csv`：列为 `epoch, step, total_steps, train_loss, val_loss, tokens_per_sec, elapsed_minutes, memory_gb`。每 `log_every` 步一行，每个 epoch 结束多一行汇总。
- `results/eval/<label>-<device>-n<N>.jsonl` 和 `summary.csv`：同 Ch06/Ch07。

## 值得想一想的几个问题（我读代码时的观察，未核对书中说法，也未做实验）

- loss 只算答案 token、不算 prompt token，会有什么不同？如果也算，模型多学到了什么、浪费了什么？（`check_distill.py` 里有一个断言专门保证两者数值不同，可以看一下。）
- 官方表格里，R1 数据的验证 loss（0.53）比 Qwen3 数据（0.39）高，而且准确率更低。能不能说“loss 低 ⇒ 准确率高”？两份数据的哪些差别（推理过程长短、写法）可能造成这个差距？先在 `build_examples` 之后打印两份数据的平均 token 数和超过 2048 被丢弃的比例看看。
- 为什么蒸馏后的模型要用 4096 的 `max_new_tokens` 评测，而 Ch06 的评测只用 2048？
- 蒸馏、Ch06 的 RLVR、和 base 模型的“思考”各自教会了模型什么？怎么设计一个实验把“学会了格式”和“学会了推理”分开？
