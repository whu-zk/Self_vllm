<div align="center">

# self_vllm

### 从零构建 LLM 推理引擎 —— 面向初学者的教学项目

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)]()

[English](README_EN.md) | 中文

</div>

---

**self_vllm** 是一个面向初学者的 LLM（大语言模型）推理引擎教学项目。我们从零开始，用纯 PyTorch 实现 [vLLM](https://github.com/vllm-project/vllm) 的核心思想，包括 **PagedAttention**、**Continuous Batching** 等关键技术。

> **核心理念**：教学优先，代码以"易懂"为第一目标。每一行关键代码都有详细注释，每一个核心概念都有配套教程。

## 为什么需要这个项目？

vLLM 是当前最流行的高吞吐 LLM 推理引擎之一，但其代码库庞大且包含大量生产级优化，初学者很难快速理解核心思想。

self_vllm 通过以下方式降低学习门槛：

| 对比项 | vLLM (生产级) | self_vllm (教学级) |
|--------|--------------|-------------------|
| 代码量 | 10万+ 行 | ~3000 行核心代码 |
| 注释密度 | 适中 | 极高，关键步骤逐行注释 |
| 配套教程 | 无 | 7 篇渐进式教程 |
| 可运行示例 | 需要 GPU 集群 | 单 GPU 甚至 CPU 可运行 |
| 学习曲线 | 陡峭 | 渐进式，每模块独立可学 |

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    API 服务层 (FastAPI)                   │
│              /v1/chat/completions  /v1/completions       │
├─────────────────────────────────────────────────────────┤
│                    推理引擎 (Engine)                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ 调度器    │  │ 采样器    │  │ 序列管理  │              │
│  │Scheduler │  │ Sampler  │  │ Sequence │              │
│  └──────────┘  └──────────┘  └──────────┘              │
├─────────────────────────────────────────────────────────┤
│                    批处理层 (Batching)                    │
│  ┌──────────────────────────────────────────┐           │
│  │       Continuous Batcher                 │           │
│  │   (迭代级动态批处理，灵活调度请求)           │           │
│  └──────────────────────────────────────────┘           │
├─────────────────────────────────────────────────────────┤
│                    内存管理层 (Memory)                    │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐          │
│  │ KV Cache │  │ PagedAttn    │  │ Block    │          │
│  │  管理     │  │  实现        │  │ Manager  │          │
│  └──────────┘  └──────────────┘  └──────────┘          │
├─────────────────────────────────────────────────────────┤
│                    模型层 (Models)                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ LLaMA    │  │ Attention│  │  RoPE    │              │
│  │ 模型      │  │ 多头注意力 │  │ 位置编码  │              │
│  └──────────┘  └──────────┘  └──────────┘              │
├─────────────────────────────────────────────────────────┤
│                    分词器 (Tokenizer)                     │
│           BPE 分词 / 词表管理 / Token 编码                │
└─────────────────────────────────────────────────────────┘
```

## 学习路线图（面试导向）

教程按 **面试考察主题** 组织，每篇包含原理详解、定量分析和高频面试 Q&A：

```
核心主线 (必问基础):
  Tutorial 01: 基础原理篇     → 推理流程、Prefill/Decode、分词器
  Tutorial 02: Attention 篇     → MHA/GQA、FlashAttention、RoPE
  Tutorial 03: KV Cache 篇     → 内存定量计算、优化策略
  Tutorial 04: PagedAttention 篇 → 虚拟内存类比、Block Table
  Tutorial 05: 批处理调度篇    → Continuous Batching、抢占、Chunked Prefill

优化专题 (高频考点):
  Tutorial 06: 模型量化篇     → INT8/INT4、GPTQ/AWQ
  Tutorial 07: 投机解码篇     → Draft Model、无损验证
  Tutorial 08: 分布式推理篇    → Tensor/Pipeline Parallel

面试速查:
  Tutorial 09: 高频面试题集    → 55+ 题速查手册 + 系统设计题框架
```

对应代码模块：

```
self_vllm/tokenizer/  ← Tutorial 01 (分词器部分)
self_vllm/models/     ← Tutorial 02 (Attention/RoPE/LLaMA)
self_vllm/memory/     ← Tutorial 03, 04 (KV Cache/PagedAttention)
self_vllm/core/       ← Tutorial 05 (引擎/调度/采样)
self_vllm/batch/      ← Tutorial 05 (Continuous Batching)
self_vllm/server/     ← 服务部署 (API)
```

## 开发进度

> 当前版本: v0.1.0

| 阶段 | 模块 | 状态 | 说明 |
|------|------|------|------|
| 1 | 项目骨架与基础设施 | ✅ 已完成 | 目录结构、配置文件、README、架构文档 |
| 2 | 分词器 (`self_vllm/tokenizer/`) | ✅ 已完成 | BPE 分词器、词表管理、配套教程 x2、示例 x1 |
| 3 | 模型与 Attention (`self_vllm/models/`) | 🚧 待开发 | RoPE 位置编码、多头注意力、简化版 LLaMA |
| 4 | 内存管理 (`self_vllm/memory/`) | 🚧 待开发 | KV Cache、Block 管理器、PagedAttention |
| 5 | 调度与批处理 (`self_vllm/core/` + `self_vllm/batch/`) | 🚧 待开发 | 推理引擎、请求调度、Continuous Batching、采样器 |
| 6 | API 服务 (`self_vllm/server/`) | 🚧 待开发 | FastAPI 服务器、OpenAI 兼容接口、流式输出 |

### 待办清单

**教程 (面试导向)**:
- [x] Tutorial 01: 基础原理篇（推理流程 + 分词器）
- [x] Tutorial 02: Attention 与 FlashAttention 篇
- [x] Tutorial 03: KV Cache 篇
- [x] Tutorial 04: PagedAttention 篇
- [x] Tutorial 05: Continuous Batching 与调度篇
- [x] Tutorial 06: 模型量化篇
- [x] Tutorial 07: 投机解码篇
- [x] Tutorial 08: 分布式推理篇
- [x] Tutorial 09: 高频面试题集手册

**代码实现**:
- [x] 项目骨架搭建（目录结构、配置文件）
- [x] BPE 分词器实现（训练、编码、解码、保存/加载）
- [x] 词表管理（Token ↔ ID 映射、特殊 Token、持久化）
- [x] 基础推理示例 (examples/01_basic_inference.py)
- [ ] RoPE 旋转位置编码实现 (`models/rope.py`)
- [ ] 多头注意力机制实现 (`models/attention.py`)
- [ ] 简化版 LLaMA 模型 (`models/llama.py`)
- [ ] KV Cache 实现 (`memory/kv_cache.py`)
- [ ] PagedAttention 实现 (`memory/paged_attention.py`)
- [ ] Block 管理器 (`memory/block_manager.py`)
- [ ] 序列状态管理 (`core/sequence.py`)
- [ ] 请求调度器 (`core/scheduler.py`)
- [ ] Continuous Batching 实现 (`batch/continuous_batcher.py`)
- [ ] 采样策略实现 (`core/sampler.py`)
- [ ] 推理引擎主循环 (`core/engine.py`)
- [ ] FastAPI 服务器 (`server/app.py`)
- [ ] OpenAI 兼容协议 (`server/protocol.py`)
- [ ] PagedAttention 可视化示例 (examples/02)
- [ ] 批处理调度示例 (examples/03)
- [ ] API 服务示例 (examples/04)

**工程化**:
- [ ] 单元测试覆盖
- [ ] 英文 README (README_EN.md)
- [ ] CI 配置 (GitHub Actions)

## 快速开始

### 安装

```bash
# 克隆项目
git clone https://github.com/your-username/self_vllm.git
cd self_vllm

# 安装依赖
pip install -e .
```

### 最简示例

```python
from self_vllm.tokenizer import BPETokenizer

# 创建分词器
tokenizer = BPETokenizer()

# 训练一个小型词表（教学用）
corpus = ["hello world", "hello self vllm", "world of llm"]
tokenizer.train(corpus, vocab_size=100)

# 编码与解码
text = "hello world"
tokens = tokenizer.encode(text)
print(f"文本: {text}")
print(f"Tokens: {tokens}")
print(f"解码: {tokenizer.decode(tokens)}")
```

### 运行示例

```bash
# 基础推理示例
python examples/01_basic_inference.py

# PagedAttention 演示
python examples/02_paged_attention_demo.py

# 批处理调度演示
python examples/03_batch_scheduling_demo.py

# API 服务
python examples/04_server_demo.py
```

## 项目结构

```
self_vllm/
├── self_vllm/                     # 核心代码包
│   ├── tokenizer/                 # 模块1: 分词器
│   │   ├── tokenizer.py          # BPE 分词器实现
│   │   └── vocab.py              # 词表管理
│   ├── models/                    # 模块2: 模型定义
│   │   ├── llama.py              # 简化版 LLaMA 模型
│   │   ├── attention.py          # 多头注意力机制
│   │   └── rope.py               # RoPE 位置编码
│   ├── core/                      # 模块3: 核心推理引擎
│   │   ├── engine.py             # 推理引擎主循环
│   │   ├── sequence.py           # 序列状态管理
│   │   ├── scheduler.py          # 请求调度器
│   │   └── sampler.py            # 采样策略
│   ├── memory/                    # 模块4: 内存管理
│   │   ├── block_manager.py      # Block 管理器
│   │   ├── paged_attention.py    # PagedAttention
│   │   └── kv_cache.py           # KV Cache 管理
│   ├── batch/                     # 模块5: 批处理
│   │   ├── continuous_batcher.py # Continuous Batching
│   │   └── request.py            # 请求数据结构
│   └── server/                    # 模块6: API 服务
│       ├── app.py                # FastAPI 服务器
│       └── protocol.py           # OpenAI 兼容协议
├── tutorials/                     # 配套教程（7 篇）
├── examples/                      # 可运行示例
├── tests/                         # 单元测试
└── docs/                          # 架构设计文档
```

## 核心特性详解

### PagedAttention

传统的 KV Cache 需要预分配连续内存，容易造成浪费。PagedAttention 借鉴操作系统虚拟内存的思想，将 KV Cache 分成固定大小的 Block，按需分配：

```
传统方式 (连续分配，浪费严重):
  请求1: [████████████████████░░░░░]  ← 预分配过多，浪费 20%
  请求2: [████████████░░░░░░░░░░░░░]  ← 预分配过多，浪费 45%

PagedAttention (分页分配，几乎无浪费):
  Block表: [0] → [3] → [7] → [2]   ← 非连续，按需分配
  请求1: Block 0, 3                  ← 精确分配
  请求2: Block 7, 2                  ← 精确分配
```

详见 [Tutorial 04: PagedAttention 详解](tutorials/04_paged_attention.md)

### Continuous Batching

传统 Static Batching 必须等一个 batch 内所有请求都完成才能处理下一批。Continuous Batching 允许在每个迭代步骤中动态加入/移出请求：

```
Static Batching:
  时间步 1: [请求A(长)] [请求B(短)] [请求C(中)]  ← B 已完成但必须等待
  时间步 2: [请求A(长)] [请求B(短)] [请求C(中)]  ← B 的空转浪费
  时间步 3: [请求A(长)] [请求B(短)] [请求C(中)]
  ...
  时间步 N: [完成]      [空转×N-1]  [完成]       ← GPU 利用率低

Continuous Batching:
  时间步 1: [请求A] [请求B] [请求C]
  时间步 2: [请求A] [请求D] [请求C]  ← B 完成，D 立即插入！
  时间步 3: [请求A] [请求D] [请求E]  ← C 完成，E 立即插入！
  ...                                  ← GPU 始终满载
```

详见 [Tutorial 05: Continuous Batching 与调度篇](tutorials/05_batching_and_scheduling.md)

## 与真实 vLLM 的对比

| 特性 | self_vllm | vLLM |
|------|-----------|------|
| PagedAttention | 纯 Python 教学实现 | CUDA Kernel 优化 |
| Continuous Batching | 迭代级调度演示 | 与 CUDA Graph 深度集成 |
| 模型支持 | 简化版 LLaMA | LLaMA, GPT, Qwen, Mistral 等 |
| KV Cache | CPU 模拟 | GPU 原生管理 |
| 量化 | 不支持 | GPTQ, AWQ, SmoothQuant |
| 分布式 | 不支持 | Tensor Parallel, Pipeline Parallel |

> 学习 self_vllm 后，建议阅读 [vLLM 源码](https://github.com/vllm-project/vllm) 了解生产级实现。

## 贡献指南

欢迎贡献！你可以：

- 提交 Issue 报告问题或提出建议
- 提交 PR 改进代码或文档
- 分享你的学习心得

## License

本项目基于 [Apache License 2.0](LICENSE) 开源。

## 致谢

- [vLLM](https://github.com/vllm-project/vllm) - 本项目的核心思想来源
- [PyTorch](https://pytorch.org/) - 深度学习框架
- [LLaMA](https://ai.meta.com/llama/) - 模型架构参考

---

<div align="center">

**如果这个项目对你有帮助，请给一个 Star！**

[Star this repo](https://github.com/whu-zk/self_vllm) | [Read the tutorials](tutorials/) | [Run examples](examples/)

</div>
