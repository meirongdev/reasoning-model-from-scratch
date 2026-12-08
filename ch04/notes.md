# Ch04 笔记

## 本章要解决的问题（用自己的话）

（读完 4.1 后自己写。）

**读前自测**（问题是 Claude 出的，答案自己写）：

1. **思维链提示（"Explain step by step."）为什么可能提高准确率？** 联系 Ch03 的观察：套上默认模板后，base 模型 10 道题里有 7 道直接报答案、不写推理。
2. **温度 T 是把 logits 除以 T 再做 softmax。T → 0 和 T → ∞ 时，分布分别变成什么样？为什么除以 T 不改变 argmax？** 既然已经有温度，为什么还要 top-p？
3. **自洽投票在什么样的题上有效，什么样的题上没用？** 投票时 `\frac{1}{2}` 和 `0.5` 算不算同一票？采样每次结果都不同，评估结果怎么复现、怎么和 Ch03 的贪心基线比较？

## 知识图谱

实线是流程，虚线是影响或旁支，粗线和虚线框指向后续章节。图里的数字来自 [ch04.ipynb](ch04.ipynb) 的输出，官方的数字来自官方 notebook；标了"推断"的是没有直接验证的解释。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch04 knowledge map: boxes are concepts, edge labels say how they relate.

  WHY["4.1 推理时扩展（书中图 CH04_F03）<br/>不训练，生成时多花算力换准确率<br/>3 种方法：本章讲前 2 种，第 3 种在 Ch05"]
  CH3["Ch03：抽取 \boxed、判分<br/>base 套模板后多半直接报答案"]

  FLEX["4.2 generate_text_stream_concat_flex<br/>Ch03 的包装函数 + 可替换的 generate_func<br/>其余参数原样转交（temperature、top_p）"]

  COT["方法 1 · 4.3 思维链提示<br/>prompt 末尾加 Explain step by step.<br/>base 模型本来会写推理，默认不写<br/>例题：6 → 300 个 token，20（错）→ 83（对）"]

  subgraph S["4.4–4.5 从贪心到采样（logits 和概率都是 (1, 151936)，抽出 (1, 1)）"]
    direction LR
    LOGIT["4.4.1 一步生成<br/>最后一个位置的 logits<br/>贪心 = argmax"]
    TEMP["4.4.2 温度：softmax(z / T)<br/>T 小于 1 更尖，大于 1 更平<br/>argmax 不变；T = 0 退回贪心"]
    TOPP["4.5 top-p<br/>排序 → 累加 → 留下跨过 p 的那个<br/>→ 放回原位 → 归一化"]
    DRAW["4.4.3 torch.multinomial 抽样<br/>T = 0.35：Berlin 498/1000 次<br/>加 top-p 0.8：只剩 3 个 token"]
    LOGIT --> TEMP --> TOPP --> DRAW
    TEMP -.->|"4.4.4 不加 top-p"| DRAW
  end

  SC["方法 2 · 4.6 自洽投票<br/>同一题采样 n 次（T = 0.8，top-p 0.9）<br/>各自抽出答案 → 相对多数投票，平票为 None<br/>按原始字符串计票：x = 83 和 83 算两票"]

  RES["例题结果（CPU，种子 123）<br/>自洽 n = 5：5 个答案各一票 → 平票，15.9 s<br/>自洽 n = 5 + 思维链：5 个都算出 83 → 83，对，56.8 s<br/>（其中 x = 83 单独一票，判分器也判它错）<br/>T = 1.1：括号不配对的乱码，退路取到 16"]

  REPRO["同一种子，采样结果约一半和官方不同<br/>随机数一致，但 T = 0.35 时 P(Berlin)<br/>0.4961 vs 官方 0.4199（推断：PyTorch 版本）<br/>贪心输出（含思维链）和官方逐字相同"]

  OFF["官方全量 MATH-500（CUDA）<br/>贪心 15.2% → 思维链 40.6%<br/>top-p 17.8% · 自洽 n = 3 / 5 / 10：29.6 / 27.8 / 31.6%<br/>top-p + 思维链 33.4% · reasoning 模型 48.2%"]

  EX["练习 4.1–4.3（待做）<br/>在 MATH-500 上比较各方法<br/>练习 4.4：自洽投票的提前停止"]

  WHY --> FLEX
  CH3 -->|"包装函数"| FLEX
  FLEX -->|"同一个函数，只改 prompt"| COT
  FLEX -->|"换成采样生成器"| S
  S -->|"采样 n 次"| SC
  COT -.->|"叠加"| SC
  CH3 -.->|"每个样本都要抽取答案"| SC
  SC --> RES
  RES -.->|"单条采样不能比较方法"| REPRO
  REPRO -.->|"要在多道题上统计"| EX
  OFF -.->|"对照"| EX

  %% Next chapters: dashed boxes.
  CH5["Ch05 方法 3：logprob 打分 + 自我改进<br/>打分也可以给自洽投票的平票做裁决（官方 notebook）"]
  CH6["Ch06 GRPO：每题采样多个回答再算奖励<br/>官方代码默认 T = 0.8，top-p 0.9"]
  SC ==>|"平票怎么办"| CH5
  S ==>|"采样生成器"| CH6

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  class CH5,CH6 next
```

## 核心概念 / 公式


## 我的实现
- 文件：[ch04.ipynb](ch04.ipynb)
- **代码是 Claude 写的**（我选了"直接帮我写"），偏离了"核心组件第一次自己写"的约定。逻辑照官方 notebook，每个函数都和官方包 `reasoning_from_scratch.ch04` 的同名函数对照过。
- 各节的函数：
  - 4.2 `generate_text_stream_concat_flex`：Ch03 的包装函数加上可替换的 `generate_func` 和透传的 `**generate_kwargs`。
  - 4.3 思维链：prompt 末尾加 `" \n\nExplain step by step."`。
  - 4.4 `scale_logits_by_temperature`（`logits / T`）、`count_samples`、`generate_text_temp_stream_cache`（缩放 → softmax → 在 CPU 上抽样；T 为 0 时走贪心）。
  - 4.5 `top_p_filter`：排序 → 累加 → 保留跨过阈值的那个 token → 放回原位 → 归一化，至少留 1 个；`generate_text_top_p_stream_cache`。
  - 4.6 `plurality_vote`（单独拆出来，平票返回 None）和 `self_consistency_vote`。

## 验证与结果

共同设置：Qwen3 0.6B base、bf16、KV cache、CPU（Apple M5）、PyTorch 2.15、书中例题（`3x-9` 那题，答案 83）、`max_new_tokens=2048`。官方 notebook 也是在 CPU 上跑的，但官方表注是 PyTorch 2.8。

| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| sanity checks | 4.2–4.6 每节一组 | 全部通过；和官方函数输出一致（生成函数用 0.8、1.1 这类温度，避开 0.1.21 的 bug） | — |
| 贪心基线 | 默认模板 | ` \boxed{20}`，错 | 相同 |
| 思维链 | 贪心 | 6 → 300 个 token，`\boxed{83}`，对，9.4 s | 逐字相同 |
| 温度 1.1 | 种子 123 | 括号不配对的长串根式，退路抽出 `16`，错 | 不同（官方 `\frac{90}{7}`） |
| 温度 0.5 + top-p 0.8 | 种子 123 | ` \boxed{18}`，错 | 相同 |
| 自洽投票 n = 5 | 温度 0.8、top-p 0.9、种子 123 | 5 个答案各一票，平票 → None，错，15.9 s | 不同（官方两票 83 胜出） |
| 自洽投票 n = 5 + 思维链 | 同上 | 5 个样本都算出 83，但 `x = 83` 单独一票、判分器也判它错（`=` 解析不了）→ 投票结果 83，对，56.8 s | 相同 |
| T = 0.35 时 Berlin 的概率 | "The capital of Germany is" | 0.4961 | 不同（官方 0.4199） |

结论：确定性的输出（贪心、argmax）和官方逐字一致；7 项采样输出里有 4 项和官方不同。原因见"踩坑记录"。

## 踩坑记录
- **同一个种子，采样结果和官方不一样**：随机数是一致的（T = 5 时同一种子抽 1 次，抽到同一个 token），但概率本身不同：T = 0.35 时 Berlin 的概率这里是 0.4961，官方是 0.4199。所以模型算出的数值和官方那次运行不是逐位相同的（推断：PyTorch 2.15 和 2.8 的差异；没法直接验证）。差异小到不改变 argmax，但低温度会把它放大，一个 token 抽得不同，后面的文本就全变了。**单条采样输出不能拿来比较方法，要在多道题上统计。**
- **fp32 的 softmax 在 15 万个 token 上加起来不是精确的 1**：T = 1 时实测为 1.000056，sanity check 的容差设成了 1e-4。
- **自洽投票按原始字符串计票**：`x = 83` 和 `83` 被算成两个不同的答案。官方实现也是这样，没有先做 Ch03 的规范化。而且即使规范化，`x = 83` 也过不了 Ch03 的判分器：`grade_answer("x = 83", "83")` 是 False。
- **本仓库装的官方包 0.1.21，`generate_text_top_p_stream_cache` 对温度的处理和书不一致**（Claude 读代码发现，已实测）：`temperature=1.0` 被当成贪心，3 个不同种子的输出都和贪心一样；默认的 `temperature=0.` 会报 `ValueError: Temperature must be positive`。官方 notebook 和 GitHub 上的最新版本是 `temperature == 0.0` 时才走贪心。拿官方函数做对照时，生成函数要避开温度 0 和 1；`top_p_filter`、`generate_text_temp_stream_cache` 没有这个问题。

## 没看懂 / 待追问


## 练习
- [ ] 练习 4.1：在 MATH-500 上使用思维链提示
- [ ] 练习 4.2：在 MATH-500 上使用温度缩放和 top-p 过滤
- [ ] 练习 4.3：在 MATH-500 上使用自洽采样
- [ ] 练习 4.4：自洽采样的提前停止
