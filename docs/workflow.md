# 每章的工作流与代码约定

## 每章的工作流

1. **读前**：用自己的话说出本章要解决什么问题（agent 可以出 2–3 个自测问题）。
2. **边读边写**：自己实现，agent 答疑和 review。
3. **验证**：跑 sanity check 和评估。
   - 使用书中配置时，与书中结果对比，差异大要追查原因：先查数据处理、mask、解码参数，再怀疑算法。
   - 使用了不同的模型或设置时，与自己的 baseline 对比，并按 [experiments.md](experiments.md) 记录偏离。
4. **记录**：在 `chXX/notes.md` 写下要点、踩坑和结果表格。需要 agent 帮忙整理时，由 agent 起草，自己来改。
5. **做练习**：书中练习尽量自己先做，再对照附录解答；提交答案之前，agent 不直接给标准答案。
6. **收尾**：
   - **画本章的知识图谱**，写进 `chXX/notes.md` 的「知识图谱」一节（Mermaid）。节点是概念，边上写清它们的关系，用虚线框标出通往后续章节的连接。图里的数字和结论要能在 notebook 输出里找到出处，推断的内容要标明。提交前在本地渲染检查一遍布局（GitHub 和 JupyterLab 4.1 起能直接渲染；本地导出图片可以用 `mmdc`）。范例见 [ch02/notes.md](../ch02/notes.md#知识图谱)。
   - 更新 [README](../README.md) 的进度表和结果对比表。
   - 都完成后再进入下一章。

## 代码约定

- **每章一个 notebook**（`chXX/chXX.ipynb`），节奏跟官方 notebook 走，小节编号沿用书里的。讲解写在 markdown cell（中文），代码注释用英文。这样可以只加载一次模型，反复试验，并且在原地看到中间结果。
- **sanity check 写成 assert cell**，放在对应组件后面或单独一节，不再另写 pytest 文件。
- **提交 notebook 时保留输出**，这样不重跑也能看到结果。提交前检查输出里没有本机绝对路径或密钥（用 `os.path.relpath` 打印路径）。无头重跑整本：`uv run jupyter nbconvert --to notebook --execute --inplace chXX/chXX.ipynb`。
- 如果某段代码要被多个章节反复 import，到时再抽成 `.py` 模块；在此之前先留在 notebook 里。
- 实现核心组件时，写**清晰、可读**的 PyTorch 代码，优先教学性而非性能或抽象：少用花哨的封装，函数短小，变量名对应书中/论文中的符号。实验和扩展代码不受此限，可以用更现代、更高效的写法，但仍要保持可读。
- 关键张量处写 shape 注释，如 `# (batch, seq_len, vocab)`。
- 每实现一个核心组件（verifier、采样、reward、GRPO loss），尽量配一个**小而快的 sanity check**：几条样例、已知答案、数值手算对照，而不是只靠“跑通了”。
- 不要为了“好看”重构故意保持简单的教学代码；想优化时先问。

## 常见坑清单

写代码和 review 时对照：

- mask 与 padding 是否正确
- `generate` 时是否 `no_grad` / `eval()`
- dtype 精度（bf16 / fp16 / fp32）
- logprob 按 token 求和还是求平均
- reward 是否只在答案正确（且格式正确）时给
- KL 与裁剪（clip）的方向
- 评测时答案抽取与等价判断是否过严或过松
