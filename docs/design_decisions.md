# 设计决策说明

本文档记录 self_vllm 项目中的关键设计决策及其背后的权衡。

## 1. 教学优先 vs 性能优先

**决策**: 所有实现以"易懂"为第一目标，适度牺牲性能。

**理由**: 生产级优化（如 CUDA Kernel、内存池、算子融合）会掩盖核心思想。
教学项目应该让初学者快速理解"为什么这样做"，而非"如何做到极致"。

**示例**:
- PagedAttention 用纯 Python 实现，而非 CUDA Kernel
- 不使用 FlashAttention 等融合算子
- 使用简单的 Python 列表管理 Block，而非内存池

## 2. 简化版 BPE vs 使用 HuggingFace Tokenizer

**决策**: 从零实现简化版 BPE 分词器。

**理由**: HuggingFace Tokenizer 是 Rust 实现的高性能库，但其内部算法对初学者不透明。
从零实现可以帮助理解：
- BPE 算法的核心思想（贪心合并最频繁的词对）
- 词表是如何构建的
- 文本是如何被切分成 token 的

## 3. 简化版 LLaMA vs 完整模型

**决策**: 实现简化版 LLaMA，去除 GQA、Sliding Window Attention 等高级特性。

**理由**: 先掌握标准 MHA (Multi-Head Attention) 后，再学习 GQA 等变体会更容易。
每个高级特性都可以在"与真实 vLLM 的对比"部分找到说明。

## 4. 迭代级调度 vs 请求级调度

**决策**: Continuous Batching 在迭代级（每生成一个 token）进行调度。

**理由**: 这是 vLLM 的核心创新之一。通过迭代级调度，可以在每个 token 生成步骤中
灵活地加入新请求、移出已完成的请求，最大化 GPU 利用率。

## 5. 中文注释 vs 英文注释

**决策**: 代码注释和教程主要使用中文。

**理由**: 目标用户是中文初学者。降低语言门槛可以让更多人受益。
关键术语保留英文原文，方便与国际社区接轨。
