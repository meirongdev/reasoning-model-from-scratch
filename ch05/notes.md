# Ch05 笔记

## 本章要解决的问题（用自己的话）

（读完 5.1 后自己写。）

**读前自测**（问题是 Claude 出的，答案自己写）：

1. **只看格式和长度的规则打分能区分对错吗？** 举一个它会选错的例子。它适合用在什么地方（官方 notebook 提到了平票裁决和 Best-of-N）？
2. **给一段已知文字打分时，为什么一次前向就够了，不用一步步生成？** T 个 token 能得到几个概率？为什么用 logprob 求和而不是概率连乘，用 `log_softmax` 而不是 `log(softmax)`？为什么只算回答部分，而且取平均而不是求和？
3. **自我改进循环里，修改稿什么时候被接受？** 分数高就一定更对吗？和 Ch04 的自洽投票（n = 5）比，迭代 2 次的自我改进一共要生成几段文字？

## 知识图谱
<!-- 收尾时画（Mermaid），做法见 docs/workflow.md -->


## 核心概念 / 公式


## 我的实现
- 文件：[ch05.ipynb](ch05.ipynb)
- **代码是 Claude 写的**（我选了"直接帮我写"），偏离了"核心组件第一次自己写"的约定。逻辑照官方 notebook，每个函数都和官方包 `reasoning_from_scratch.ch05` 的同名函数对照过。Ch04 的 `generate_text_stream_concat_flex`、`generate_text_top_p_stream_cache` 直接从官方包导入（官方 notebook 也这样做；Ch04 已核对过和我那一章的实现一致）。
- 各节的函数：
  - 5.2 `sample_text`：设种子 + top-p 采样生成，只是为了少写重复代码。
  - 5.3 `heuristic_score`：有 box 加 2，没 box 但有数字加 1，再加简短分 $1.5 e^{-\text{len}/500}$（按字符数）。
  - 5.4 `calc_next_token_probas`：一次前向，取每个位置上真实下一个 token 的概率，连乘。
  - 5.5 `calc_next_token_logprobas`：`softmax` → `log_softmax`，连乘 → 求和。
  - 5.6 `avg_logprob_answer`：prompt 和回答分开编码，只取回答部分的 logprob，求平均。
  - 5.7 `make_critique_prompt`、`make_refine_prompt`：批评模板和修改模板。
  - 5.8 `self_refinement_loop`：初稿 → (批评 → 修改 → 打分，不比当前差就接受) × `iterations`。
- 和官方的小差异：
  - `calc_next_token_probas` 总是返回 `(probas, joint)`，`show` 只控制打不打印（官方 `show=True` 时不返回）。
  - `avg_logprob_answer` 返回 Python float，跟官方包 0.1.21；官方 notebook 返回 0 维 bf16 tensor。
  - `heuristic_score` 第一次抽取写 `fallback=None`，跟官方 notebook；官方包 0.1.21 写的是 `"none"`，两者行为一样（已验证）。
  - 额外加的：5.3 的简短分曲线上标出两个回答的位置；5.5 的两个下溢例子；5.6 的"求和 vs 平均"、重新分词、bf16 vs float32 三个观察；5.8 用写死分数的假打分函数检查接受规则。

## 验证与结果

共同设置：Qwen3 0.6B base、bf16、KV cache、CPU（Apple M5）、PyTorch 2.15、书中例题（`3x-9` 那题，答案 83），生成都用 top-p 0.9、`max_new_tokens=2048`（批评 256）。官方 notebook 也是在 CPU 上跑的，PyTorch 版本不详。整本跑完约 4 分钟。

| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| sanity checks | 5.2–5.8 每节一组 | 全部通过；和官方函数输出一致（5.8 用写死的分数和很小的 token 预算，整个循环的返回值和官方逐项相同） | — |
| 两个思维链回答 | T 0.9，种子 0 / 3 | 1419 / 533 字符，都是 `\boxed{83}`，对 | 逐字相同 |
| 规则分 | response_1 / response_2 | 2.088 / 2.517 | 相同 |
| next-token 概率 | "The capital of Germany is {Berlin, Bridge, Hamburg}" | 前 4 个相同；P(Berlin) 0.1797 | 前 4 个相同；最后一个不同（官方 0.1689） |
| 平均 logprob | response_1 / response_2 | −0.0894 / −0.1104 | 不同（官方 −0.0898 / −0.1094），排序相同 |
| 手动走一遍自我改进 | T 0.7，种子 123 | 初稿 `\boxed{18}`；批评认可 18；修改稿还是 18，错 | 初稿相同；批评和修改稿不同（官方修成 83） |
| 自我改进循环 | logprob 打分，2 轮，T 0.7，种子 1 | 10 → 83（−0.871 → −0.227，接受）；83 → 83（−0.227 → −1.672，拒绝）；最终 83，对，51.1 s | 答案和接受/拒绝相同，分数不同（官方 −0.855 → −0.226；−0.226 → −1.320） |

结论：两次长生成和官方逐字相同；直接从 logits 算出来的分数在小数点后第 2–3 位和官方不同；5.7 的批评在某一步抽到了不同的 token，结果从"修好了"变成"没修好"。完整对比表和观察在 notebook 的"结果和官方对比"一节。

## 踩坑记录
- **数值和官方不逐位相同，但两次长生成逐字相同**：534 和 231 个 token 的采样输出和官方一模一样，可 5.4 起直接打印的概率和 logprob 在小数点后第 2–3 位就不同（P(Berlin) 0.1797 vs 0.1689）。原因推断和 Ch04 一样（PyTorch 版本等环境差异，没法直接验证）。5.6 的额外观察里，同一段文字在 bf16 和 float32 下的平均 logprob 最多差 0.0145，和这里与官方的差距同一个量级。
- **规则打分不看对错**：错误但很短的 ` \boxed{18}` 得 3.470，比两个正确的长回答（2.088、2.517）都高。
- **两个打分函数会意见相反**：规则分偏爱短的 response_2，平均 logprob 偏爱长的 response_1。
- **分数低不等于答错**：5.8 第 2 轮的修改稿也是 83，因为平均 logprob 只有 −1.672 被拒绝。这一轮的批评还说"最终答案不对，正确值是 83"，前后矛盾。
- **修改稿里可能有好几个 box**：5.8 第 1 轮的修改稿开头是 `\boxed{10}`，结尾是 `\boxed{83}`。`extract_final_candidate` 取最后一个，所以抽出 83。
- **logprob 打分是把文本重新编码，不是用生成时的 token id**：BPE 的切分不唯一，`encode(decode(ids))` 不一定等于 `ids`，`encode(prompt) + encode(answer)` 也不一定等于 `encode(prompt + answer)`。本章的例子里都检查了，结果都相等；换别的题不保证。
- **0.1.21 的温度 bug 在本章不影响结果**：本章只用 T = 0.9 和 0.7（bug 见 Ch04 笔记）。
- **执行 notebook 时内核的工作目录是 notebook 所在目录**：`find_repo_root` 往上找 `pyproject.toml`。如果把 notebook 复制到仓库外面去执行，就找不到 `checkpoints/`，会重新下载 1.5 GB 权重。

## 没看懂 / 待追问


## 练习
- [ ] 练习 5.1：把规则打分用作自洽投票的平票裁决
- [ ] 练习 5.2：在 Best-of-N 中使用规则打分
- [ ] 练习 5.3：把 logprob 打分用作自洽投票的平票裁决
- [ ] 练习 5.4：在 Best-of-N 中使用 logprob 打分
- [ ] 练习 5.5：在自我改进中使用规则打分
