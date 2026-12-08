# Ch03 笔记

## 本章要解决的问题（用自己的话）

后面的章节都在回答同一个问题：“这个方法让模型的推理变好了吗？”无论是 Ch4–5 的推理时技巧，还是 Ch6–8 的训练，都要先有一把客观、自动、可复现的尺子。书里把评估分成两类：基于 benchmark 的（选择题、verifier）和基于评判的（排行榜、LLM 裁判）。本章做的是 **verifier**：数学题有唯一的标准答案，可以自动判对错。具体做法是让模型写解答，抽出最终答案，规范化后用 sympy 判断它和标准答案是否在数学上相等，最后在 MATH-500 上算准确率。（推断：Ch6 的 RLVR 是“可验证奖励”的强化学习，这个 verifier 很可能会被拿去当奖励函数。）

**读前自测**（答案是 Claude 写的。例子用官方包里的函数实际跑过，见“核心概念”一节的表）：

1. **模型输出 `\boxed{\frac{1}{2}}`，标准答案写的是 `0.5`，怎么判对？为什么直接比较字符串不够？**
   - 同一个值有很多写法：`\frac{1}{2}`、`\dfrac{1}{2}`、`1/2`、`0.5`、`0.50`、`\frac{2}{4}`，还有 `\left(`、`\,` 这类排版命令和空格。比较字符串会把这些都判错，准确率被系统性低估。
   - 做法是按值比较：抽出 `\frac{1}{2}` → 规范化成可以解析的 `(1)/(2)` → 用 sympy 解析成 `1/2` → 标准答案 `0.5` 解析成 `0.5` → `simplify(差) == 0`，判对。
   - verifier 本身也会出错。不带花括号的 `\frac12` 没被规范化处理，被判错（假阴性）；`0.4999` 被判错，因为判的是严格相等、不做近似。所以本章报出来的准确率，同时取决于模型的能力和判分器的准确度。
2. **评估时为什么用贪心而不用采样？**
   - 贪心下每道题只有一个确定的输出，准确率就是一个确定的数，可以复现、可以比较。一次只改一个变量时，差异来自改动本身，而不是运气。采样每次跑出来的准确率都不同，要多跑几次取平均、报波动，成本成倍增加。
   - 联系 Ch02：确定性是有前提的，要求同设备、同版本、同计算路径。官方表里同样 10 道题，base 模型在 CPU 上是 30%，在 MPS 上是 20%（表注：PyTorch 2.8）；而官方 notebook 里保存的那次 MPS 运行是 30%。所以结果一定要写明设备和库版本，不同设备、不同版本的结果不能直接比。
   - 贪心只是基线，不一定是最好的解码方式。书中图 CH03_F01 里 Ch4–5 的 “Advanced text generation and voting” 就是故意采样多次再投票来提高准确率。
   - 另外，只评估 10 道题时，1 道题就是 10 个百分点，小样本上的差异要谨慎解读。
3. **如果模型没写 `\boxed{}`，直接判错，还是去正文里找一个数字？**
   - **直接判错**：规则简单，不会把错答案误判成对。但结果混合了“会不会做题”和“会不会按格式写答案”。base 模型没有专门训练过遵守格式，按格式写的比例可能不高，准确率会被低估（这是推断）。3.9 核对：前 10 题里有 8 道写了 `\boxed`；没写的 2 道走退路抽出的数也是错的，所以这次严格模式和退路的准确率相同，都是 30%。样本太少，不能推广。
   - **回退到正文里找最后一个数字**：能救回没写 boxed 但答对的情况，但可能抽错。实测 `"The answer is 14; I checked it in 2 different ways."` 抽出来的是 `2`，这是假阴性；如果中间步骤里恰好出现了标准答案，也可能误判成对，这是假阳性。
   - **官方的做法**：`extract_final_candidate` 默认 `fallback="number_then_full"`。有 boxed 就取最后一个；没有就取正文里最后一个数字；连数字都没有就用全文。
   - **无论选哪种，都要在结果里写明抽取策略**：它和 prompt 模板一样会明显改变准确率。官方 notebook 的注释提到，只换 prompt 模板，base 模型就从 20% 变成 70%。

## 知识图谱

实线是流程，虚线是影响或旁支，粗线和虚线框指向后续章节（Ch06–07 一项是推断）。图里的数字都来自 [ch03.ipynb](ch03.ipynb) 的输出，官方的数字来自官方 notebook。GitHub 和 JupyterLab（4.1 起）能直接渲染下面的 Mermaid；本地导出图片可以用 `mmdc`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TD
  %% Ch03 knowledge map: boxes are concepts, edge labels say how they relate.

  WHY["3.1 评估分两类（书中图 CH03_F01）<br/>基于 benchmark：选择题、verifier<br/>基于评判：排行榜、LLM 裁判"]
  CH2["Ch02：贪心 + KV cache 生成<br/>同设备、同版本时输出确定"]

  subgraph E["3.8–3.9 在数据集上评估"]
    direction LR
    DATA["3.8 MATH-500<br/>500 题 · 7 个科目 · 难度 1–5<br/>每题有 problem / solution / answer"]
    TMPL["render_prompt 默认模板<br/>要求最后一行写 \boxed{ANSWER}"]
    LOOP["3.9 逐题评估<br/>每题写一行 JSONL"]
    DATA --> LOOP
    TMPL --> LOOP
  end

  subgraph P["3.3–3.7 verifier 流水线（书中图 CH03_F03 第 2–6 步）"]
    direction LR
    GEN["3.3 文本进、文本出<br/>encode → (1, n_prompt)<br/>收集每步 id，最后一次性 decode"]
    EXT["3.4 抽取最后一个 \boxed{}<br/>按括号深度配对"]
    FB["退路（没有完整的 boxed）<br/>number_then_full（默认）<br/>number_only / None（严格）"]
    NORM["3.5 规范化<br/>去掉 $、\text、\left、度数等包装<br/>\dfrac{14}{3} → (14)/(3)"]
    EQ["3.6 判等<br/>先比字符串<br/>再看 simplify(gt − pred) == 0<br/>没有容差：0.3333333333 ≠ 1/3"]
    GRADE["3.7 判分<br/>(a, b) 拆成元素<br/>个数相同且逐位置相等"]
    GEN --> EXT --> NORM --> EQ --> GRADE
    EXT -.-> FB -.-> NORM
  end

  WHY -->|"本章做其中的 verifier<br/>（数学题有唯一标准答案）"| P
  CH2 -->|"复用生成函数"| P
  E -->|"每道题走一遍"| P

  ACC["base · CPU · MATH-500 前 10 题<br/>准确率 30%（3/10），1.5 min<br/>和官方表一致"]

  subgraph V["判分器的验证与盲区"]
    direction TB
    CHECK["sanity check<br/>手写用例 + 官方 check_1–16 全部通过<br/>500 个标准答案上和官方函数一致"]
    STR["46/500 个标准答案 sympy 解析不了<br/>（\pi、\cot、x=5 …）<br/>只能靠字符串完全一致得分"]
    WORD["隐式乘法把单词拆成字母相乘<br/>evelyn 和 nevely 判为相等"]
  end

  P -->|"对 / 错，累计"| ACC
  P -.->|"判分器自己也会出错"| V

  subgraph F["准确率还取决于（要和结果一起写明）"]
    direction TB
    T1["prompt 模板<br/>套模板后 7/10 题直接报答案（≤ 43 字符）<br/>书中例题不加模板能推导答对"]
    T2["抽取策略<br/>2 题没写 boxed，走退路也错<br/>这次严格和退路都是 30%"]
    T3["设备与库版本<br/>官方 MPS：表里 20%（PyTorch 2.8）<br/>notebook 存的运行是 30%"]
    T4["样本量<br/>10 题时 1 题 = 10 个百分点<br/>官方全量 500 题：base 15.6%（CUDA）"]
  end


  %% Next chapters: dashed boxes.
  CH45["Ch04–05 不训练也能提升推理（书中图 CH03_F01）<br/>采样多次再投票 · 自我改进<br/>用这套评估衡量提升"]
  CH6["Ch06–07 强化学习（推断）<br/>verifier 的对 / 错当奖励信号"]
  P ==>|"推断"| CH6
  ACC ==>|"基线"| CH45
  ACC -.->|"这个数还取决于"| F

  classDef next fill:#eef3ff,stroke:#6b7fd7,stroke-dasharray:4 3
  class CH45,CH6 next
```

## 核心概念 / 公式

### 评估流程（3.1，书中图 CH03_F03）

书里把流程画成 8 步。下表按标题把它们对应到小节：

| 图中步骤 | 小节 | 说明 |
| --- | --- | --- |
| 1 Load pre-trained LLM | 3.2 | 复习 Ch02 |
| 2 Ask LLM to generate answer | 3.3 | 包装成“文本进、文本出” |
| 3 Extract final answer box | 3.4 | 取出 `\boxed{}` 里的内容 |
| 4 Normalize extracted answer | 3.5 | 图中例子：`\frac{14}{3}` → `(14)/(3)` |
| 5 Verify equivalence | 3.6 | `(14)/(3)` 和标准答案 `14/3` 是否相等 → True |
| 6 Grade answers | 3.7 | 把 3–5 组合成判分 |
| 7 Load MATH-500 dataset | 3.8 | |
| 8 Evaluate the model | 3.9 | 图中注明：对 MATH-500 的多道题重复第 2–6 步 |

图 CH03_F02 里的术语：数据集里每道题是一个 question–answer pair。题目是 **input**，数据集给的正确答案叫 **reference answer**（图 F03 里叫 **ground truth**），从模型输出里抽出来的叫 **extracted answer**，两者比较叫 **verify**。

### 官方判分器的实测行为

用官方包 `reasoning_from_scratch.ch03` 的 `extract_final_candidate` 和 `grade_answer` 跑的结果，标准答案都是 `0.5`：

| 预测 | 判分 | 说明 |
| --- | --- | --- |
| `\frac{1}{2}`、`\dfrac{1}{2}`、`1/2`、`0.50`、`\frac{2}{4}` | 对 | 按值比较 |
| `\frac12` | 错 | 不带花括号的 `\frac` 没被规范化：假阴性 |
| `0.4999` | 错 | 严格相等，不做近似 |
| `(1, 2)` | 错 | 被拆成两部分，和标准答案的部分数不同 |

没有 boxed 时的回退：`"3 + 4 = 7, and 7 * 2 = 14. So the answer is 14."` → `14`（对）；`"The answer is 14; I checked it in 2 different ways."` → `2`（抽错）；没有数字时返回全文。


## 我的实现
- 文件：[ch03.ipynb](ch03.ipynb)。逐题日志 `ch03/math500-base-cpu-first10.jsonl` 被 git 忽略，要留档就复制到 `results/`。
- **代码是 Claude 写的**（我选了"直接帮我写"），偏离了"核心组件第一次自己写"的约定。逻辑照官方 notebook，每个函数都和官方包 `reasoning_from_scratch.ch03` 的同名函数逐项对照过。
- 各节的函数：
  - 3.3 `generate_text_stream_concat`：encode → `(1, n_prompt)` → 收集每步 id → 最后一次性 decode。
  - 3.4 `get_last_boxed`：按括号深度配对；`extract_final_candidate`：有 boxed 取最后一个，没有就按 `fallback` 退路处理。
  - 3.5 `normalize_text`：先去包装，再把 LaTeX 改写成 sympy 语法。
  - 3.6 `sympy_parser` 和 `equality_check`：先比字符串，再看 `simplify(差) == 0`。
  - 3.7 `split_into_parts` 和 `grade_answer`：元组按元素逐个比较。
  - 3.8 `load_math500_test`：存到 `data/`。
  - 3.9 `render_prompt` 和 `evaluate_math500`。

## 验证与结果

共同设置：Qwen3 0.6B base、bf16、贪心 + KV cache、PyTorch 2.15、Apple M5、CPU。官方表是 Mac Mini M4、PyTorch 2.8。

| 实验 | 设置（模型 / 样本数 / 解码参数 / 设备） | 结果 | 与书中对比 |
| --- | --- | --- | --- |
| 判分器 sanity checks | 手写用例 + 官方 check_1–16 | 全部通过，和官方函数输出一致 | — |
| 判分器全量对照 | MATH-500 全部 500 个标准答案 | 规范化结果和官方一致；500 个参考解答的最后一个 `\boxed` 全部判对；46 个标准答案 sympy 解析不了，只能靠字符串完全相同得分 | 官方 notebook 没有这项 |
| 书开头那道题，不加模板 | `max_new_tokens=2048` | 逐步推导，`\boxed{\dfrac{14}{3}}`，对，9.8 s | 和官方 notebook 的输出逐字相同 |
| 同一题，套默认模板 | 同上 | 直接输出 ` \boxed{10}`，错 | 和官方相同（官方在 MPS 上跑） |
| `mini_eval_demo` | 1/2 + 1/6，`max_new_tokens=64` | 预测 `1/3`，错 | 和官方相同（官方在 MPS 上跑） |
| MATH-500 前 10 题 | 默认模板、`max_new_tokens=2048`、`number_then_full` | **30%（3/10）**，1.5 min；对的是第 1、7、9 题 | 官方 Base / CPU：30%，0.7 min |

逐题看：10 道里 7 道模型直接报答案（整段输出不超过 43 个字符，2 秒内结束），这 7 道对了 2 道；写了解题过程的 3 道对了 1 道。拿官方函数重判，抽取结果和对错完全一致。

## 踩坑记录
- **套上模板后，base 模型多半直接报答案、不写推理**。同一道题不加模板会一步步推导并答对，套模板后直接 `\boxed{10}`。官方注释说 MPS 上不加模板准确率从 20% 升到 70%，原因可能就在这里（推断，练习 3.4 验证）。
- **规范化是不递归的正则**：嵌套的 `\frac`/`\sqrt` 只换掉里层，`\frac12` 不认，`\pi`、`\cot` 原样保留。MATH-500 里 46 个标准答案因此 sympy 解析不了，模型换一种等价写法就会被判错。
- **sympy 的隐式乘法会把单词拆成字母相乘**：`evelyn` 被解析成 `e**2*l*n*v*y`，所以 `evelyn` 和 `nevely` 会被判为相等。
- **最后一个 `\boxed` 被 `max_new_tokens` 截断时**，`get_last_boxed` 返回 None，前面完整的 boxed 也不会用，退路会取正文里最后一个数。例如 `\boxed{3} ... \boxed{\frac{1}{2}` 抽出来的是 `2`。
- 官方表（PyTorch 2.8）里 MPS 是 20%，官方 notebook 保存的 MPS 运行却是 30%：同一设备换了库版本，结果也可能不同。

## 没看懂 / 待追问


## 练习
- [ ] 练习 3.1：增加更多测试用例
- [ ] 练习 3.2：计算平均回答长度
- [ ] 练习 3.3：扩展或更换评估数据集
- [ ] 练习 3.4：尝试不同的 prompt 模板
