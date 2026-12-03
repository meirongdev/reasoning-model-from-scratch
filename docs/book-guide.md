# 书的结构、前置知识与参考资料

> 章节主题是我的整理，细节以书和官方仓库为准。读到具体章节后如有出入，请直接修改本文件和 [README](../README.md) 的进度表。

## 学习路线

| 阶段 | 章节 | 主题 |
| --- | --- | --- |
| 基础与评估 | Ch1–Ch3 | 什么是推理模型；用预训练 LLM 生成文本（含 KV cache）；用数学题 + verifier 评估模型 |
| 不改权重地提升推理 | Ch4–Ch5 | 推理时扩展（chain-of-thought、采样、self-consistency）；self-refinement |
| 训练推理模型 | Ch6–Ch8 | 可验证奖励的强化学习（RLVR/GRPO）；GRPO 改进（如 format reward 等）；蒸馏 |
| 附录 | A–G | 参考资料、练习解答等 |

整体主线：**一个基础模型 → 能可靠评估 → 不训练也能变强 → 用 RL 训练变强 → 蒸馏到小模型**。每一章的评估结果应该能和上一章对比，这是检验自己是否做对的主要依据。

## 前置知识：要先学完《Build a Large Language Model (From Scratch)》吗？

**不需要。** 可以直接从 Ch1 开始读。

官方来源能确认的事实：

- 本书从一个**现成的预训练模型**（开源的 Qwen3 base 模型）出发，在上面逐步加推理能力，不要求先从零训练一个 LLM。
- PyPI 项目页把它描述为一本聚焦“提升 LLM 推理的方法”的独立书籍。
- 作者的[配套主页](https://sebastianraschka.com/reasoning-from-scratch/)把 LLM 那本放在“接下来读什么”里，不是前置要求。较早版本的 PyPI README 曾建议想看常规 base 模型实现的读者去读 LLM 那本。
- O'Reilly 标注难度为 Intermediate；主体章节设计为主要在消费级硬件上运行。

以下是**我的推断**（官方没有列出前置要求清单）：

| 需要 | 程度 |
| --- | --- |
| Python | 熟练 |
| PyTorch | 会写训练循环，懂张量 shape、`no_grad`、`autograd` |
| LLM 基础概念 | 知道 token、next-token prediction、logits 与 softmax、采样（temperature / top-p）、transformer 大致结构 |
| 强化学习 | 不需要预先学，书里 Ch6 以后会讲 |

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
