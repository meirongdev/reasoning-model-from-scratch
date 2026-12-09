# Ch08 笔记

## 本章要解决的问题（用自己的话）


## 知识图谱

实线是流程，虚线是影响、对照或旁支，粗线和虚线框指向后续章节；橙色虚线框是推断。图里官方的数字来自官方 `ch08_main.ipynb` 的 8.8 和 [README.md](README.md) 的官方结果表，本仓库的数字来自 [README.md](README.md#实测结果) 和 `results/`（还没有 `ch08.ipynb`，所以出处是这两处）。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch08 knowledge map: boxes are concepts, edge labels say how they relate.

  RLVRSIG["Ch06、Ch07：RLVR<br/>训练信号来自验证器的 0 或 1，回答由自己采样"]

  subgraph S1["8.1 蒸馏是什么"]
    DIST["蒸馏：学生（这里是 Qwen3 0.6B）学教师（更大的模型）<br/>书：R1 报告里，小模型用蒸馏比自己做 RLVR 效果更好"]
    HARD["硬蒸馏：教师生成的文本当标签<br/>损失 = 交叉熵，等于在合成数据上做 SFT<br/>不需要教师的 logits（R1 小模型的做法）"]
    SOFT["软蒸馏：匹配教师的词表概率分布<br/>损失 = KL(教师 ‖ 学生)，需要 logits 和相同分词"]
    MIX["两者结合：CE + λ · KL（经典知识蒸馏）"]
    WHY["实践中硬蒸馏更常见：logits 通常拿不到<br/>软蒸馏要求同一分词 · 存储分布很贵<br/>复用输出文本可能违反服务条款"]
    DIST --> HARD
    DIST --> SOFT
    HARD --> MIX
    SOFT --> MIX
    HARD -.-> WHY
  end

  subgraph S2["8.2–8.4 数据：教师写好，学生多个 epoch 反复用"]
    GEN["8.2 生成：12000 题（与 Ch06、Ch07 相同）交给教师<br/>书：R1 671B，经 OpenRouter，约 50 美元<br/>书里直接用预生成的数据"]
    REC["8.3 每条记录：problem · gtruth_answer<br/>message_thinking · message_content<br/>教师自己的准确率可以用 Ch03 判分器算出来"]
    TGT["8.4 目标文本 = #lt;think#gt; 包住推理，空一行，再接最终回答，再加 EOS<br/>reasoning 分词器：think 标签是单个 token，EOS 是 im_end<br/>RLVR 每题只用一次，所以边采样边格式化<br/>这里会看多个 epoch，所以先分词存下来"]
    FILT["过滤：超过 max_len（2048）的丢掉<br/>留 25 条做验证集"]
    GEN --> REC --> TGT --> FILT
  end

  subgraph S3["8.5–8.7 训练：骨架同 Ch06，损失换成交叉熵"]
    START["8.5 从 base 权重开始<br/>分词器用 reasoning 的（官方脚本的做法）"]
    LOSS8["8.6 损失 = 答案 token 的交叉熵<br/>等于答案 token 的平均 logprob 取负<br/>F.cross_entropy 是它的优化版"]
    LOOP8["8.7 训练循环几乎同 Ch06<br/>forward → 损失 → backward → 裁剪 → AdamW<br/>多个 epoch · 不做 batching（batch = 1）<br/>序列 2048 时约 15 GB 内存（官方）"]
    START --> LOSS8 --> LOOP8
  end

  PREV["Ch05、Ch06 的 logprob<br/>Ch05 的平均 · Ch06 的求和"]

  OFF8["8.8 官方（500 题 · 4096 token · reasoning 分词器）<br/>base 15.2% · reasoning 模型 48.2%<br/>R1 数据 epoch 1/2/3：30.6 / 32.4 / 33.6%（验证 loss 0.5436 → 0.5343）<br/>Qwen3-235B 数据：45.0 / 43.8 / 44.2%（0.4043 → 0.3948）<br/>3 个 epoch 约 3 小时 5 分（DGX Spark，15 GB）"]

  subgraph S5["本仓库实测（Qwen3-235B 数据 · 1 个 epoch · M5 Max · MPS）"]
    DATA8["12000 条 → 6242 条超过 2048 被丢弃 → 留 5758 条（平均 1025 token）<br/>5733 训练 + 25 验证"]
    TRAIN8["46.1 分钟 · 训练 loss 约 0.50 → 0.36<br/>验证 loss 0.601 → 0.326（官方 0.4043，对不上，原因未明）"]
    MEM8["MPS 分配器缓存涨到 115 GB，交换区用满<br/>→ 每 10 步 empty_cache → 之后 29–47 GB（结果不变）"]
    EVAL8["前 100 题（±5）：47/100 = 47.0%，平均 1961 token<br/>34 题撞到 4096 上限，其中 4 题靠取最后一个数字判对<br/>只算带 boxed 的：43/100"]
    CAP["撞上限的不只是难题：<br/>Ch06 step 50 在这 34 题解对 15 题，在其余 66 题解对 39 题<br/>同样前 100 题，Ch06 step 50 是 54/100"]
    LOOPS["（推断）循环有一部分来自贪心解码<br/>Qwen3 模型卡对 thinking 模式明确写了不要用贪心<br/>没有做采样解码的对照"]
    PILOT["教师换成本机 Qwen4-35B-A3B（只试探了 50 题，没有训练）<br/>轨迹中位 292 token（235B 数据平均约 3800）<br/>教师自评 40/50，判分偏严 · 全量生成估计 6–16 小时"]
    DATA8 --> TRAIN8 --> EVAL8 --> CAP
    TRAIN8 -.-> MEM8
    EVAL8 -.-> LOOPS
  end

  RLVRSIG -.->|"换了训练信号：教师的文本取代验证器的 0 或 1"| DIST
  FILT -->|"留下的样本"| START
  PREV -.->|"logprob 的来历"| LOSS8
  LOOP8 -.->|"我们的实测"| DATA8
  OFF8 -.->|"对照：我们的 47% 在标准误之内，不能说谁更好"| EVAL8
  GEN -.->|"本机教师换一个试试"| PILOT

  %% Beyond the book: dashed boxes.
  FUT["8.9 展望（书里无代码，附录 A 有参考文献，我没读到内容）<br/>本仓库的后续实验候选（来自 docs/post-training.md，不是书里的）<br/>采样解码重评 · 先蒸馏再做 RL · 在线策略蒸馏，都没有跑"]
  CAP ==>|"没写完的回答 → 采样解码和更长上限的实验"| FUT

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  classDef infer fill:#fff7e6,stroke:#d19a3a,stroke-dasharray:4 3
  class FUT next
  class LOOPS infer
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
