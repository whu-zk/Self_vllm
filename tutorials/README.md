# self_vllm 教程目录

本教程系列从零开始，带你理解 LLM 推理引擎的核心原理。

## 教程列表

| 编号 | 标题 | 核心内容 | 难度 |
|------|------|---------|------|
| 01 | [LLM 推理基础](01_llm_inference_basics.md) | 从输入到输出的完整流程，Prefill 与 Decode 阶段 | 入门 |
| 02 | [分词器原理与实现](02_tokenizer_deep_dive.md) | BPE 算法、词表构建、Token 编码 | 入门 |
| 03 | [KV Cache 详解](03_kv_cache_explained.md) | KV Cache 原理、为什么能加速推理、内存挑战 | 基础 |
| 04 | [PagedAttention 详解](04_paged_attention.md) | 虚拟内存思想、Block 管理、按需分页 | 进阶 |
| 05 | [Continuous Batching 详解](05_continuous_batching.md) | 迭代级调度、动态批处理、GPU 利用率优化 | 进阶 |
| 06 | [调度策略详解](06_scheduling_strategies.md) | FCFS、优先级调度、公平性保证 | 进阶 |
| 07 | [从零搭建推理服务](07_build_your_own_server.md) | FastAPI 服务、OpenAI 兼容接口、流式输出 | 实战 |

## 学习建议

1. **按顺序学习**: 每篇教程都建立在前一篇的基础上
2. **配合代码阅读**: 每篇教程都有对应的代码模块，边读边看效果更好
3. **运行示例**: `examples/` 目录下有对应的可运行示例
4. **动手实验**: 尝试修改参数，观察输出变化

## 前置知识

- Python 基础
- 深度学习基础（了解神经网络、反向传播）
- PyTorch 基础（Tensor 操作、nn.Module）

不需要提前了解 LLM 推理优化的相关知识，教程会从最基础的概念讲起。
