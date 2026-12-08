# Ch02 笔记

## 本章要解决的问题（用自己的话）

> Claude 起草，待我用自己的话改写。

拿一个现成的预训练模型（Qwen3 0.6B base），让它一个 token 一个 token 地生成文本，再让生成变快。这是后面所有章节的地基：本书不改模型结构，评估、采样、self-refinement、RL 训练都要反复调用生成函数，所以生成要正确、可复现、够快。

## 知识图谱

实线是流程或因果，虚线是依赖或影响，粗线和虚线框指向后续章节（Ch04 一项是根据章节描述推断的）。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch02 knowledge map: boxes are concepts, edge labels say how they relate.

  subgraph S1["2.4 分词"]
    TXT["文本"] -->|"encode"| BPE["字节级 BPE 分词器<br/>生词拆成子词，最坏拆到字节<br/>没有 unk，decode 可原样还原"] --> IDS["token IDs (1, n)"]
  end

  subgraph S2["2.5–2.6 一次前向"]
    MODEL["Qwen3 0.6B base<br/>tok_emb 与 out_head 共享权重"] --> HID["隐藏状态 (1, n, 1024)<br/>28 层 transformer，因果 mask"] -->|"out_head 投影"| LOGITS["logits (1, n, 151936)<br/>位置 i 预测第 i+1 个 token"]
  end

  subgraph S3["2.7 生成循环"]
    LAST["只取最后一行 logits<br/>前面各行的 out_head 是多余的"]
    GREEDY["贪心：argmax"]
    LOOP["拼到序列末尾，再前向<br/>（自回归）"]
    STOP["遇到 EOS 或 max_new_tokens 停止<br/>EOS 在 yield 前判断"]
    LAST --> GREEDY --> LOOP -->|"下一步"| LAST
    GREEDY --> STOP
  end

  IDS --> MODEL
  LOGITS --> LAST
  HID -.->|"最后一行要通过注意力<br/>读前面位置的 K/V"| LAST

  subgraph S4["2.8–2.9 加速"]
    NOCACHE["无缓存：每步重算整个前缀"]
    KV["KV cache<br/>prefill 一次，之后每步只喂 1 个 token"]
    POS["current_pos 在模型上<br/>每次生成前 reset"]
    MEM["每 token 112 KiB<br/>长上下文受显存限制"]
    COMPILE["torch.compile<br/>算子融合 · warm-up · 重编译上限"]
    MPS["练习 2.2：MPS 比 CPU<br/>无缓存快约 9 倍，KV cache 快约 1.3 倍"]
    NOCACHE -->|"因果 mask 保证旧 K/V 不变<br/>CPU 上快约 10 倍"| KV
    KV --- POS
    KV --- MEM
    COMPILE -->|"CPU 上只帮 KV cache 版"| KV
  end

  subgraph S5["可复现与验证"]
    DET["前向是确定函数<br/>贪心没有随机数"]
    SAME["同设备、同版本、同计算路径<br/>输出逐 token 一致"]
    BF16["bf16：logits 落在 0.125 网格"]
    TIE["精确平局<br/>换计算路径可能选出不同 token"]
    CHECK["sanity check<br/>缓存 = 无缓存（CPU 严格）<br/>teacher forcing · 重复调用一致"]
    DET --> SAME --> CHECK
    BF16 --> TIE -->|"非 CPU 只警告"| CHECK
  end

  LOOP -->|"朴素实现"| NOCACHE
  GREEDY --> DET
  MPS -.->|"第 33 个 token 分歧"| TIE

  %% Next chapters: dashed boxes, placed under the concepts they build on.
  CH4["下一步 Ch04 采样（按章节描述推断）<br/>temperature / top-p · self-consistency"]
  CH3["下一章 Ch03 评估<br/>贪心生成 → 抽取 boxed 答案 → 规范化<br/>→ sympy 判等 → 准确率"]

  KV ==>|"生成函数被反复调用"| CH3
  DET ==>|"贪心换成采样"| CH4

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  class CH3,CH4 next
```

## 核心概念 / 公式

### 生成循环（2.6–2.7）

- `input_ids (batch, seq_len) → logits (batch, seq_len, vocab)`，位置 i 的 logits 预测第 i+1 个 token。
- 生成只用最后一行：`argmax` → 拼到序列末尾 → 再喂进去，遇到 EOS 或 `max_new_tokens` 就停。EOS 在 `yield` 之前判断，调用方看不到它。
- 前面位置的**隐藏状态**必须算，因为最后一个位置要通过注意力读它们。多余的只有前面各行的 `out_head` 投影（1024 → 151,936），约占每个位置计算量的 26%。

### KV cache（2.8）

- 缓存每一层里每个 token 的 K、V。因果 mask 保证后面的 token 不会改变前面 token 的 K、V，所以算一次就能存起来。Q 不用存。
- 每个 token 的缓存 = `2 (K, V) × 28 层 × 8 个 KV 组 × 128 维 × 2 字节 = 112 KiB`。上下文拉满 40,960 个 token 时约 4.4 GiB，比权重（约 1.2 GB）还大。
- 位置计数器 `current_pos` 在**模型**上，不在缓存里：每次生成前必须 reset，同一个模型实例不能交错跑两个带缓存的生成。

### `torch.compile`（2.9）

- 把前向追踪成计算图，再把小算子融合成更少的 kernel。第一次调用要编译（warm-up），输入形状变化可能触发重新编译。
- 本机 CPU 上只对 KV cache 版本有用（约 1.2 倍）；MPS 上对两个版本都有约 1.2 倍。

### 同样的输入，输出确定吗？模型是确定的，随机性来自解码

一次前向就是 `token IDs → logits`，里面只有矩阵乘法、归一化、softmax，**没有随机数**。同样的输入、同样的环境，logits 每次都一样。输出会不会变，取决于**怎么从 logits 里挑 token**：

- **贪心**（本章两个生成函数用的）：取 `argmax`，每次挑同一个 token，输出确定，和随机种子无关。
- **采样**：先算 `p = softmax(logits / T)`，再按概率抽签。T 是温度：T 越小分布越尖，T → 0 退化成贪心；T 越大越平均。聊天产品默认用采样（通常还配合 top-p），所以同一个问题每次回答不同。采样可以复现，前提是固定随机种子（`torch.manual_seed`）。按 [book-guide](../docs/book-guide.md)，采样和 self-consistency 在 Ch4（这是根据章节描述推断的）。

数字例子：2.6 节 prompt `"Explain large language models."` 在最后一个位置的 top-5：

| token | logit | p（T = 1） |
| --- | --- | --- |
| `' Large'` | 20.50 | 0.579 |
| `' A'` | 17.75 | 0.037 |
| `' What'` | 17.62 | 0.033 |
| `' Explain'` | 17.50 | 0.029 |
| `' How'` | 17.12 | 0.020 |

- 贪心永远选 `' Large'`；按 T = 1 采样，约 42% 的情况会抽到别的 token。第一个 token 一旦不同，后面每一步的输入都不同，整段回答就分开了。
- 两个 token 的概率比只取决于 logit 差：`p_i / p_j = exp((z_i − z_j) / T)`。`' Large'` 对 `' A'`：T = 1 时约 16 倍（e^2.75），T = 0.5 时约 245 倍（e^5.5）。

在 notebook 2.6 节之后可以自己试（`last`、`probs` 来自那里）：

```python
torch.manual_seed(123)                             # fix the RNG to make sampling repeatable
samples = torch.multinomial(probs, num_samples=20, replacement=True)
print([tokenizer.decode([i]) for i in samples.tolist()])
probs_T = torch.softmax(last.float() / 0.5, dim=-1)  # T = 0.5: sharper distribution
```

### 贪心的确定性有前提：同一环境、同样的计算

- **带缓存的生成重复调用是确定的**：每次调用都新建 `KVCache` 并 `reset_kv_cache()`，上一次的状态带不过来。每次执行的形状序列也一样（先 prefill，之后每步 `(1, 1)`），用到的 kernel 和浮点累加顺序相同，bf16 舍入结果也就相同。notebook 的 sanity check（CPU）和练习 2.2（MPS 上的四种组合）都验证过重复调用一致。
- **"重复调用确定"不等于"两条代码路径一致"**：缓存版和无缓存版的矩阵形状不同，累加顺序也不同。在 MPS 上的第 33 个生成 token，无缓存路径里 `' articles'` 和 `' essays'` 都是 23.000（精确平局），缓存路径里 `' essays'` 是 23.125，只高一个 bf16 刻度，两个版本就选了不同的 token（见 notebook 练习 2.2）。CPU 上两者一致。
- **换环境不保证一致**：换设备、换 PyTorch 版本、开关 `torch.compile`，都可能改变平局时选出的 token。PyTorch 官方不保证跨平台、跨版本可复现。CPU 线程数变化理论上也可能改变累加顺序，这一点我没验证。
- **线上 API 温度设成 0 也不一定每次一样**：服务器会把你的请求和别人的请求拼成一个 batch，batch 大小随负载变化。如果 kernel 不是 batch-invariant（输出依赖 batch 大小），累加顺序就会变，几乎打平的 token 就可能翻转。这和上面 MPS 平局是同一种机制。本章是单进程、batch = 1、形状固定，所以遇不到。延伸阅读：Horace He 与 Thinking Machines Lab，*Defeating Nondeterminism in LLM Inference*（2025 年 9 月；我只通过搜索摘要和二手报道核对过标题和核心观点，没读原文）。


## 我的实现
- 文件：[ch02.ipynb](ch02.ipynb)（2.2–2.9 和两道练习）
- 分词器、Qwen3 模型和 `KVCache` 用官方包 `reasoning_from_scratch`（0.1.21）。
- 两个生成函数 `generate_text_basic_stream` 和 `generate_text_basic_stream_cache` 写在 notebook 里（Claude 写的，思路与官方一致），还没有抽成 `.py` 模块。

## 验证与结果

共同设置：Qwen3 0.6B base、bf16、贪心解码、1 个 prompt（`"Explain large language models in a single sentence."`）、`max_new_tokens=100`（遇到 EOS 停在 41 个 token）、PyTorch 2.15、Apple M5。数字取自 notebook 的同一次运行，速度会随机器负载波动。对比的是官方 notebook 里的表（Mac Mini M4），硬件不同，只看趋势。

| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| sanity checks | 见上 / CPU | 全部通过：形状、确定性、重复性、EOS、teacher forcing | — |
| KV cache | 见上 / CPU，不编译 | 3.6 → 36.7 tokens/sec（约 10 倍），输出与无缓存一致 | 官方 M4 CPU：5 → 29 |
| `torch.compile` | 见上 / CPU | 无缓存 3.6 → 3.6；KV cache 36.7 → 43.8（约 1.2 倍）；输出不变 | 官方 M4 CPU：5 → 5；29 → 68 |
| GPU（练习 2.2） | 见上 / MPS | 无缓存 34.0，编译后 41.7；KV cache 48.4，编译后 58.8。不编译的 KV cache 版在第 33 个 token 与 CPU 分歧（bf16 平局） | 官方 M4 GPU：27 / 43；41 / 71 |

## 踩坑记录

- **`current_pos` 在模型上**：忘记 reset，或者在同一个模型上交错两个带缓存的生成器，都会因为 mask 形状对不上而报 `RuntimeError`（notebook 的踩坑实验）。
- **bf16 精确平局**：不同计算路径（缓存 / 无缓存、编译 / 不编译、CPU / MPS）可能选出不同的 token。所以跨路径的逐 token 对照只在 CPU 上严格断言。
- **重复性断言比错了对象**：sanity check 最初拿第二次运行和无缓存的参考输出比，而不是和自己的第一次运行比。在路径合理分歧的设备上会误报 "not repeatable"。已修。
- **dynamo 的 `recompile_limit`**：同一进程里先编译 CPU 模型，再编译 GPU 上的副本，会撞上每个函数 8 个编译版本的上限，打印警告后退回不编译执行，速度和输出看起来都像没编译。编译前先 `torch._dynamo.reset()`。
- **参数量 752M 而不是 0.6B**：`.pth` 把共享权重的 `tok_emb` 和 `out_head` 存了两份，`model.parameters()` 数了两遍。
- **流式打印可能出现 `�`**：逐 token decode 时，emoji、生僻字的单个 token 只是半个 UTF-8 字符（练习 2.1 的推论，没有专门验证）。

## 没看懂 / 待追问

- Inductor 是不是把编译产物缓存到了磁盘？KV cache 版的 warm-up 从最早的 34.6 秒降到了约 7 秒，缓存位置没核实。
- 无缓存版编译的 warm-up 更久（约 15 秒），是不是每步序列长度都在变、触发了多次重编译？可以用 `TORCH_LOGS="recompiles"` 验证。
- 编译后的 KV cache 版在 MPS 上为什么反而和 CPU 一致？推测是计算顺序变了，没验证。
- CPU 线程数变化会不会改变贪心输出？
- 官方在 H100 上看到 KV cache 反而略慢（51 对 48 tokens/sec），我没有 CUDA 环境验证。

## 练习
- [x] 练习 2.1：编码未知词（Claude 代做，见 notebook 末尾）
- [x] 练习 2.2：在 GPU 设备上运行代码（在 MPS 上做的，Claude 代做，见 notebook 末尾）
