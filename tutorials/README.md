# self_vllm 教程目录

本教程系列从零开始，带你理解 LLM 推理引擎的核心原理。

**定位**: 面向 **LLM 推理方向面试准备** + 系统性学习。每篇教程都包含面试高频问题的深度解答。

## 教程列表

| 编号 | 标题 | 核心内容 | 面试覆盖 | 难度 |
|------|------|---------|---------|------|
| 01 | [LLM 推理基础](01_llm_inference_basics.md) | 推理流程、Prefill/Decode、自回归、KV Cache | 推理流程、Prefill vs Decode、TTFT/TPS | 入门 |
| 02 | [分词器原理与实现](02_tokenizer_deep_dive.md) | BPE 算法、词表设计、子词分词 | BPE 原理、词表大小权衡、OOV 处理 | 入门 |
| 03 | [KV Cache 详解](03_kv_cache_explained.md) | KV Cache 原理、内存计算、优化策略 | 为什么需要 KV Cache、内存占用计算 | 基础 |
| 04 | [PagedAttention 详解](04_paged_attention.md) | 虚拟内存思想、Block 管理、按需分页 | PagedAttention 原理、与操作系统类比 | 进阶 |
| 05 | [Continuous Batching 详解](05_continuous_batching.md) | 迭代级调度、动态批处理 | Continuous vs Static Batching、吞吐量优化 | 进阶 |
| 06 | [调度策略详解](06_scheduling_strategies.md) | FCFS、优先级、公平性 | 请求调度、抢占策略 | 进阶 |
| 07 | [从零搭建推理服务](07_build_your_own_server.md) | FastAPI、流式输出、并发处理 | 推理服务架构、性能优化 | 实战 |

## 面试导向说明

### 每篇教程的标准结构

```
1. 概念引入     —— 用直观的类比解释核心概念
2. 原理详解     —— 深入算法和数据结构，配图解
3. 性能分析     —— 时间/空间复杂度、内存计算
4. 代码实现     —— 对应 self_vllm 代码模块的解读
5. 面试 Q&A    —— 高频面试问题 + 标准回答模板
6. 对比分析     —— 与真实 vLLM 的差异对比
```

### 面试准备建议

1. **理解"为什么"**：面试官更关心你理解设计动机，而非记住实现细节
2. **能做定量分析**：例如"KV Cache 占多少内存？"、"吞吐能提升多少？"
3. **掌握权衡**：每个技术选择都有代价，能分析 trade-off 是加分项
4. **对比方案**：能对比不同方案的优劣（如 BPE vs WordPiece）
5. **结合实践**：运行 `examples/` 中的代码，理解代码与原理的对应关系

### 面试高频考点分布

```
基础概念（必问）:
  ⭐⭐⭐⭐⭐ Prefill vs Decode 的区别
  ⭐⭐⭐⭐⭐ KV Cache 是什么、为什么需要
  ⭐⭐⭐⭐⭐ Continuous Batching 的原理和优势
  ⭐⭐⭐⭐⭐ PagedAttention 的核心思想

算法细节（高频）:
  ⭐⭐⭐⭐ BPE 分词算法
  ⭐⭐⭐⭐ Attention 计算流程
  ⭐⭐⭐⭐ RoPE 位置编码

系统设计（进阶）:
  ⭐⭐⭐ 推理服务的调度策略
  ⭐⭐⭐ 内存管理和碎片化问题
  ⭐⭐⭐ 流式输出实现

性能优化（加分项）:
  ⭐⭐⭐ FlashAttention 原理
  ⭐⭐⭐ 量化（INT8/INT4）
  ⭐⭐ 投机解码 (Speculative Decoding)
```

## 学习建议

1. **按顺序学习**: 每篇教程都建立在前一篇的基础上
2. **重点看面试 Q&A**: 每篇教程末尾的 Q&A 是面试准备的核心
3. **配合代码阅读**: 边看教程边读 `self_vllm/` 对应模块的源码
4. **运行示例**: `examples/` 目录下有对应的可运行示例
5. **尝试定量计算**: 面试中能做内存/计算量的估算非常加分

## 前置知识

- Python 基础
- 深度学习基础（了解神经网络、反向传播）
- PyTorch 基础（Tensor 操作、nn.Module）

不需要提前了解 LLM 推理优化的相关知识，教程会从最基础的概念讲起。
