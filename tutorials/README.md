# self_vllm 教程目录

本教程系列按 **LLM 推理方向面试考察体系** 组织，每篇对应一个面试主题，
包含原理详解、定量分析、代码对照和高频面试 Q&A。

**定位**: 面试准备 + 系统性学习双目标。

## 教程列表

| 编号 | 主题 | 核心考点 | 面试频率 |
|------|------|---------|---------|
| 01 | [基础原理篇](01_fundamentals.md) | 推理流程、Prefill/Decode、自回归、采样、BPE 分词 | ⭐⭐⭐⭐⭐ |
| 02 | [Attention 与 FlashAttention 篇](02_attention_and_flashattention.md) | Attention 计算、MHA/MQA/GQA、FlashAttention、RoPE | ⭐⭐⭐⭐⭐ |
| 03 | [KV Cache 篇](03_kv_cache.md) | KV Cache 原理、内存定量计算、优化策略、Prefix Caching | ⭐⭐⭐⭐⭐ |
| 04 | [PagedAttention 篇](04_paged_attention.md) | 虚拟内存类比、Block Table、Copy-on-Write | ⭐⭐⭐⭐⭐ |
| 05 | [Continuous Batching 与调度篇](05_batching_and_scheduling.md) | 迭代级调度、状态机、抢占、Chunked Prefill | ⭐⭐⭐⭐⭐ |
| 06 | [模型量化篇](06_quantization.md) | INT8/INT4、GPTQ/AWQ、KV Cache 量化 | ⭐⭐⭐⭐ |
| 07 | [投机解码篇](07_speculative_decoding.md) | Draft Model、验证机制、无损保证、EAGLE | ⭐⭐⭐⭐ |
| 08 | [分布式推理篇](08_distributed_inference.md) | Tensor Parallel、Pipeline Parallel、部署策略 | ⭐⭐⭐⭐ |
| 09 | [高频面试题集](09_interview_question_bank.md) | 55+ 高频题速查手册 + 系统设计题框架 | ⭐⭐⭐⭐⭐ |

## 每篇教程的标准结构

```
1. 面试考点速览  —— 本篇覆盖哪些面试题，一目了然
2. 原理详解     —— 深入算法与数据结构，配 ASCII 图解
3. 定量分析     —— 时间/空间复杂度、内存与耗时计算（面试加分项）
4. 代码实现对照  —— 与 self_vllm 对应模块的代码关联
5. 面试 Q&A    —— 高频问题 + 标准回答模板
6. 本篇小结     —— 核心结论一句话记忆
```

## 面试高频考点分布

```
必问基础 (⭐⭐⭐⭐⭐):
  Prefill vs Decode | KV Cache | PagedAttention | Continuous Batching

核心机制 (⭐⭐⭐⭐⭐):
  FlashAttention | GQA | Block Table | 迭代级调度

优化技术 (⭐⭐⭐⭐):
  量化 (GPTQ/AWQ) | 投机解码 | TP/PP 分布式 | Chunked Prefill

进阶加分 (⭐⭐⭐):
  Prefix Caching | RoPE | EAGLE | MoE Expert Parallel
```

## 学习建议

1. **按顺序学习**: 01→05 是核心主线，06→08 是优化专题，09 是速查手册
2. **重点背 Q&A**: 每篇末尾的面试 Q&A 是准备的核心，遮住答案自测
3. **掌握定量计算**: KV Cache 大小、推理耗时估算，面试现场能算是大加分
4. **理解"为什么"**: 面试官看重设计动机和权衡，而非背诵实现细节
5. **配合代码**: 边看教程边读 `self_vllm/` 对应模块源码
6. **面试前过一遍 Tutorial 09**: 速查手册 + Checklist 检验准备程度

## 前置知识

- Python 基础
- 深度学习基础（神经网络、反向传播）
- PyTorch 基础（Tensor 操作、nn.Module）
- 了解 Transformer 基本结构（加分，Tutorial 01 会回顾）

不需要提前了解 LLM 推理优化知识，教程从基础概念讲起。
