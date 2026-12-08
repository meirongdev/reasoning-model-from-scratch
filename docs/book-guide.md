# 书的结构、前置知识与参考资料

> 章节主题是我的整理，细节以书和官方仓库为准。读到具体章节后如有出入，请直接修改本文件和 [README](../README.md) 的进度表。

## 学习路线

阶段划分和章节范围来自书中图 CH03_F01（官方 Ch03 notebook 的章首图）。Ch1 不在图里，是全书导论；主题一列 Ch4 之后的细节是根据章节描述推断的。

| 阶段（书中图 CH03_F01） | 章节 | 主题 |
| --- | --- | --- |
| 导论 | Ch1 | 什么是推理模型 |
| Stage 1：LLM 基础 | Ch2 | 加载预训练权重；文本生成（含 KV cache） |
| Stage 2：衡量性能 | Ch3 | 评估分两类：基于 benchmark 的（选择题、**verifier**）和基于评判的（排行榜、LLM 裁判）；本章做 verifier：数学题 + 自动判分 |
| Stage 3：不训练的推理 | Ch4–Ch5 | 推理时技巧：进阶的文本生成与投票（采样、self-consistency）；self-refinement |
| Stage 4：带训练的推理 | Ch6–Ch8 | 强化学习（推断：RLVR/GRPO 及其改进，如 format reward）；蒸馏 |
| 附录 | A–G | 参考资料、练习解答等 |

整体主线：**一个基础模型 → 能可靠评估 → 不训练也能变强 → 用 RL 训练变强 → 蒸馏到小模型**。每一章的评估结果应该能和上一章对比，这是检验自己是否做对的主要依据。

## 前置知识：要先学完《Build a Large Language Model (From Scratch)》吗？

**不需要。** 可以直接从 Ch1 开始读。

官方来源能确认的事实：

- 本书从一个**现成的预训练模型**（开源的 Qwen3 base 模型）出发，在上面逐步加推理能力，不要求先从零训练一个 LLM。
- PyPI 项目页把它描述为一本聚焦“提升 LLM 推理的方法”的独立书籍。
- 作者的[配套主页](https://sebastianraschka.com/reasoning-from-scratch/)把 LLM 那本放在“接下来读什么”里，不是前置要求。较早版本的 PyPI README 曾建议想看常规 base 模型实现的读者去读 LLM 那本。
- O'Reilly 标注难度为 Intermediate；主体章节设计为主要在消费级硬件上运行。
- **Manning 图书页的 “about the reader” 只有一句话：“For readers who know Python and have some knowledge of machine learning.”**（会 Python，并有一些机器学习知识）。同一页上另有读者评语说它对几乎没有 LLM 经验的读者也友好，那是评语，不是官方要求。
- 官方没有给出更细的前置知识清单，下面的细化是我的观察和推断。

下表中“Ch2 实际用到”来自我做完 Ch2 notebook 的实际体验；Ch3 之后的内容我还没读到，只是根据 Manning 的章节描述（数学 verifier、self-consistency、RLVR/GRPO、蒸馏）和官方包依赖了 `sympy` 做的**推断**。

| 领域 | 需要程度 | Ch2 实际用到 | Ch3 之后（推断） |
| --- | --- | --- | --- |
| Python | 熟练 | 生成器与 `yield`、装饰器、列表推导、`pathlib`、读 traceback | 字符串处理、答案抽取 |
| PyTorch | 会基本张量操作 | `unsqueeze`/`squeeze`、`argmax`、`topk`、`cat`、`inference_mode`、dtype 与 device | 采样、优化器与 `backward`（RL 训练章节） |
| 机器学习基础 | 官方要求“some knowledge” | 概率分布、softmax、logits 与概率的区别 | 损失函数、梯度下降、对数概率 |
| LLM 概念 | 知道大意即可 | token 与分词、next-token 预测、自回归生成、贪心解码、EOS；KV cache 需要 attention 里 Q/K/V 的直觉和因果 mask | temperature / top-p 采样 |
| 强化学习 | 不需要预先学 | 完全没用到 | 书里 Ch6 以后会讲 |
| 数学 | 张量 shape 和矩阵乘法 | 看 shape 就够，不需要推导 attention | 概率与对数概率；策略梯度书里会讲 |

### 建议的做法

1. **直接读，不要先补完整本 LLM 书。** 它的大部分内容（tokenizer、从零实现 attention、预训练、微调）在本书用不到。
2. **按需补课。** 遇到不懂的概念就停下来问 agent，或读 LLM 书对应章节：
   - Ch2 的 KV cache 与生成循环：如果对 attention 和自回归生成没概念，补 LLM 书中 attention 和生成的部分。
   - Ch3 的评估：不涉及 transformer 内部，基本不用补。
   - Ch6 以后的 RL：书里自带讲解，LLM 那本帮不上。
3. **自检：** 能不能口头解释“给定一段 prompt，模型是怎么一个 token 一个 token 吐出答案的”？能，就直接读；说不清，先花半天到一天补这一块。

## 参考资料

- [官方代码仓库 rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)
- [官方配套主页（含附录与练习解答索引）](https://sebastianraschka.com/reasoning-from-scratch/)
- [PyPI: reasoning-from-scratch](https://pypi.org/project/reasoning-from-scratch/)
- [Manning 图书页](https://www.manning.com/books/build-a-reasoning-model-from-scratch)
- [O'Reilly 图书页](https://www.oreilly.com/library/view/-/9781633434677/)
