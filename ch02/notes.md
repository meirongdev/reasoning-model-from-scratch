# Ch02 笔记

## 本章要解决的问题（用自己的话）


## 核心概念 / 公式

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
- 文件：

## 验证与结果
| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| | | | |

## 踩坑记录


## 没看懂 / 待追问


## 练习
- [ ]
