# Ch07 笔记

## 本章要解决的问题（用自己的话）


## 知识图谱

实线是流程，虚线是影响、对照或旁支，粗线和虚线框指向后续章节；橙色虚线框是推断。图里官方的数字来自官方 `ch07_main.ipynb`（7.4–7.6 的讲解文字）和官方 500 步日志（见 [README.md](README.md) 的官方日志表），本仓库的数字来自 [README.md](README.md#实测结果) 和 `results/`（还没有 `ch07.ipynb`，所以出处是这两处）。7.5 和 7.6 我们没有训练，只和官方逐项对照过损失与梯度。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch07 knowledge map: boxes are concepts, edge labels say how they relate.

  PROBLEM["Ch06 留下的问题：训练久了会变差（书的原话是 GRPO 相对不稳定，没有给机制）<br/>书在 7.2 点名的现象，来自官方 500 步基线运行：<br/>① MATH-500 准确率先快升后降（日志：第 50 步 46.2% → 第 500 步 33.0%）<br/>② 回答长度在第 400 步前下降，loss 后期出现尖峰<br/>书的解释只有一句：原因之一是算法不够稳定（等于没解释），并排除了题目变难"]

  subgraph S1["7.2–7.3 先学会看训练曲线"]
    BASIC["7.2 基础指标：loss · 平均奖励 · 平均回答长度<br/>回答长度应先升（最好准确率同升）<br/>loss 不像预训练那样有意义，大致平稳即可<br/>平均奖励到 1.0 → 没有训练信号，应停止或换更难的题"]
    ADV["7.3.1 优势的均值和标准差<br/>均值恒为 0（只是正确性检查）<br/>std 约 1：信号合适 · 远小于 1：信号消失 · 远大于 1：更新过猛<br/>所有奖励相同 → std = 0 → 没有信号"]
    ENT["7.3.2 熵 = −Σ p · log p，按答案 token 取平均<br/>低（约 0–0.5）：几乎确定，可能坍缩<br/>高：概率摊得很开，探索多"]
    BASIC --> ADV
    BASIC --> ENT
  end

  subgraph S2["7.4 裁剪策略比值（序列级）"]
    RATIO["比值 = exp(新 logp − 旧 logp)，整条回答一个<br/>旧 = 步初冻结的副本，新 = 正在训练的模型<br/>目标 min(r · A, clip(r, 1−ε, 1+ε) · A)"]
    EPS["ε：R1 用 10（很弱，上限 11） · 其他流程常用 0.1"]
    INNER["inner epoch：每个 inner epoch 重新采样<br/>R1：一次采 8192 条，分 16 个小批<br/>本书：8 个回答的小批，采样多次"]
    VAR["token 级 vs 序列级（书中的表）<br/>DeepSeekMath、DAPO：token 级<br/>R1：序列级 · GSPO：序列级且按长度归一化"]
    RATIO --> EPS
    RATIO --> INNER
    RATIO -.-> VAR
  end

  subgraph S3["7.5 KL 项"]
    KL["loss 加上 kl_coeff · mean(新 logp − 参考 logp)<br/>参考 = 起点的冻结副本，要多留一份模型<br/>惩罚离原模型太远的更新"]
    KLWHY["官方 7.5 日志：第 50 步之后不久崩溃，回答变成乱码（第 100 步的评测已是 0.0）<br/>书给的原因：KL 用求和 logprob，随长度增大<br/>奖励全为 0 后，KL 成了唯一的梯度"]
    NOKL["Dr. GRPO · Olmo 3 · DeepSeek V3.2：干脆不用 KL<br/>书给的替代：token 级 logprob · 降低 kl_coeff<br/>重加权 KL · 小的格式奖励"]
    KL --> KLWHY --> NOKL
  end

  subgraph S4["7.6 格式奖励"]
    THINK["#lt;think#gt; 标签<br/>base 分词器把它拆成多个子词<br/>reasoning 分词器里是单个 token"]
    FMT["奖励 = 正确性 + w · 格式分<br/>格式分：两个标签都出现，且 #lt;think#gt; 在前，才得 1<br/>训练的是 reasoning 模型（base 没见过这些标签）"]
    FMTRES["官方：先升后降，回答变短<br/>书的猜测：格式奖励占比太大<br/>可降 w 到 0.1，或改成答对才给格式分"]
    THINK --> FMT --> FMTRES
  end

  TIPS["7.7 书里列的 15 项其他改进（只列名，细节在补充材料 03_rlvr_grpo_scripts_advanced）<br/>DAPO：零梯度过滤 · active sampling · token 级损失 · 去掉 KL · Clip-Higher<br/>Dr. GRPO：去掉 KL · 去掉标准差归一化 · 截断重要性采样<br/>DeepSeek V3.2：按领域调 KL（数学为零） · 重加权 KL · off-policy 序列掩码<br/>保留 top-p 和 top-k 的采样掩码 · 保留原始优势归一化<br/>GDPO：按奖励分组归一化 · GSPO：序列级重要性采样和裁剪 · CISPO：裁剪重要性权重"]

  OFFLOG["官方 500 步日志（MATH-500，单次运行，单位 %）<br/>7.3：起点 15.6 → 第 50 步 46.2 → 第 100 步 43.4 → 第 500 步 33.0<br/>7.4：第 50 步 45.2 → 第 100 步 45.6 → 第 500 步 41.6<br/>7.5：第 50 步 40.8 → 第 100 步 0.0 → 第 500 步 0.0<br/>7.6（reasoning 模型）：起点 50.8 → 56.2 → 54.8 → 第 500 步 35.0"]

  subgraph S5["本仓库实测（100 步 · 每个 checkpoint 评前 100 题 · 标准误约 ±5）"]
    RES["7.3 基线：step 50 46/100 · step 100 44/100<br/>7.4（ε = 10 · inner epoch 2）：step 50 52/100 · step 100 48/100<br/>耗时 52.8 分钟 vs 106.4 分钟（2.0 倍） · 内存峰值 64.9 vs 73.5 GB"]
    GAP["同一个算法、同一个种子，两次运行差了 8 分<br/>Ch06 step 50 是 54/100，7.3 基线 step 50 是 46/100<br/>逐题有 24 题对错不一致"]
    NODIFF["7.4 对 7.3 只高 6 分和 4 分，小于上面的 8 分<br/>→ 看不出 7.4 比 7.3 好或差"]
    DYN["训练指标：约一半的步优势为 0（52/100 和 55/100）<br/>熵约 40 步内从 0.3–0.4 降到约 0.1"]
    RATIOLOG["policy_ratio 是每步 8 个回答的均值，范围 0.58–2.35<br/>单个回答的比值没有记录，不知道 ε = 10 的裁剪是否触发过<br/>官方 7.4 日志里有梯度的步，最大比值 17.5，超过上限 11"]
    NORUN["7.5 和 7.6 没有训练<br/>只通过了和官方的损失、梯度逐项对照"]
    RES --> GAP --> NODIFF
    RES --> DYN
    RES -.-> RATIOLOG
  end

  PROBLEM -->|"先要能看出问题"| BASIC
  PROBLEM -->|"限制每步更新的幅度"| RATIO
  PROBLEM -->|"限制离原模型的距离"| KL
  PROBLEM -->|"奖励的设计"| THINK
  ENT -.->|"熵 + 平均奖励 + 优势 std 要一起看"| ADV
  RATIO -.->|"书：和 KL 的作用相近<br/>都在约束更新幅度"| KL
  KLWHY -.->|"一次官方运行，原因未查清"| OFFLOG
  RATIO -.->|"我们的实现"| RES
  ADV -.->|"实测"| DYN

  %% Next chapter and what lies beyond the book: dashed boxes.
  CH8["下一章 Ch08 蒸馏（书：Ch08 不依赖本章）<br/>base 模型没见过 #lt;think#gt; 标签，可先做指令微调<br/>训练信号来自教师文本，不再采样"]
  LIT["文献核实、候选实验和 2026 年的新变体<br/>见 docs/post-training.md（新变体未核实）"]
  FMTRES ==>|"书：先微调，再做 RL"| CH8
  TIPS -.-> LIT
  S4 -.-> TIPS

  INFER["（推断）7.4 的作用来自裁剪还是第二个 inner epoch<br/>这批数据分不开，要做 inner epoch 2 但不裁剪的对照"]
  RATIOLOG -.-> INFER

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  classDef infer fill:#fff7e6,stroke:#d19a3a,stroke-dasharray:4 3
  class CH8,LIT next
  class INFER infer
```



## 核心概念 / 公式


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
