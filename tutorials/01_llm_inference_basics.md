# Tutorial 01: LLM 推理基础 —— 从输入到输出

> **难度**: 入门  
> **配套代码**: `self_vllm/tokenizer/`, `examples/01_basic_inference.py`  
> **预计阅读**: 15 分钟

## 引言

当你向 ChatGPT 提问时，背后发生了什么？

```
你输入: "什么是机器学习？"
模型输出: "机器学习是人工智能的一个分支..."
```

这看似简单的"一问一答"，实际上经历了多个精心设计的步骤。
本教程将带你理解 LLM（大语言模型）推理的完整流程。

## 1. 推理的完整流程

LLM 推理可以分为 3 个阶段：

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   输入处理    │ →  │   模型推理    │ →  │   输出处理    │
│  (Tokenize)  │    │  (Forward)   │    │  (Detokenize)│
└──────────────┘    └──────────────┘    └──────────────┘

"什么是机器学习？"    神经网络计算       "人工智能的一个分支..."
    → 转成数字            → 预测概率           → 转回文字
```

### 1.1 输入处理：文本 → 数字

神经网络只能处理数字，不能直接处理文本。
第一步是把文本转换成一串整数（Token ID）：

```
输入文本: "hello world"

经过分词器 (Tokenizer):
  "hello" → Token ID 1523
  "world" → Token ID 2847

结果: [1523, 2847]
```

### 1.2 模型推理：数字 → 预测

模型接收 Token ID 序列，经过多层神经网络计算，
输出下一个 Token 的概率分布：

```
输入: [1523, 2847]
      ↓
  ┌──────────────────────────────────┐
  │      Transformer 模型            │
  │  ┌──────┐  ┌──────┐  ┌──────┐  │
  │  │Layer1│→ │Layer2│→ │ ...  │  │
  │  └──────┘  └──────┘  └──────┘  │
  └──────────────────────────────────┘
      ↓
输出: logits (每个候选 Token 的得分)
  Token "is"    → 0.15
  Token "!"     → 0.08
  Token "of"    → 0.12
  Token "。"    → 0.03
  ...（数万个 Token 各有得分）
```

### 1.3 采样：概率 → 选择

从概率分布中选择一个 Token 作为输出：

```
采样策略:
  - Greedy (贪心): 直接选概率最高的 → "is"
  - Top-k: 从概率最高的 k 个中随机选
  - Top-p (Nucleus): 从累计概率达到 p 的候选中随机选
  - Temperature: 控制随机性（高温=更随机，低温=更确定）

选择了 "is" → 追加到序列 → 再次推理 → 选择下一个 Token
```

### 1.4 自回归生成

LLM 生成文本的方式是**自回归** (Auto-Regressive)：
每次只生成一个 Token，然后把它追加到输入中，重复这个过程：

```
第1步: 输入 "hello world"          → 模型预测 → "is"
第2步: 输入 "hello world is"       → 模型预测 → "a"
第3步: 输入 "hello world is a"     → 模型预测 → "great"
第4步: 输入 "hello world is a great" → 模型预测 → "place"
第5步: 输入 "... place"            → 模型预测 → "<eos>" (结束)

最终输出: "hello world is a great place"
```

## 2. 推理的两个阶段：Prefill 与 Decode

在实际推理中，有两个截然不同的阶段：

```
时间轴:
  ──────────────────────────────────────────────────────→
  │←─── Prefill ───→│←──────── Decode ──────────────→│
  │                  │                                │
  │  处理所有输入     │  逐个生成输出 Token             │
  │  (一次前向传播)   │  (每个 Token 一次前向传播)       │
  │  计算密集         │  内存密集                       │
  │  可以并行         │  必须串行                       │
```

### 2.1 Prefill 阶段（预填充）

- 处理用户输入的所有 Token
- 一次前向传播，计算所有输入的 Key 和 Value
- 将 K、V 缓存起来（这就是 **KV Cache**）
- **特点**：计算密集，可以充分利用 GPU 并行能力

### 2.2 Decode 阶段（解码）

- 每次只处理一个新 Token
- 利用缓存的 KV Cache，避免重复计算
- 生成一个 Token 后，追加到序列中，继续生成下一个
- **特点**：内存密集（需要存储 KV Cache），必须逐步串行

### 2.3 为什么区分这两个阶段？

```
假设输入 100 个 Token，输出 50 个 Token：

不用 KV Cache:
  Prefill: 1 次前向传播（100 tokens）
  Decode:  50 次前向传播
           第 1 次: 101 tokens
           第 2 次: 102 tokens
           ...
           第 50 次: 150 tokens
  总计算量: 100 + 101 + 102 + ... + 150 = 大量重复计算！

使用 KV Cache:
  Prefill: 1 次前向传播（100 tokens），缓存 K、V
  Decode:  50 次前向传播
           每次只处理 1 个新 Token + 读取缓存的 KV
  总计算量: 100 + 50×1 = 150（大幅减少！）
```

> KV Cache 是 LLM 推理优化的基石。后续教程 [03_kv_cache_explained.md](03_kv_cache_explained.md) 会详细讲解。

## 3. 动手实践

让我们用 self_vllm 的分词器体验一下"文本 → Token → 文本"的过程：

```python
from self_vllm.tokenizer import BPETokenizer

# 1. 创建分词器并训练
tokenizer = BPETokenizer()
corpus = [
    "hello world",
    "hello self vllm",
    "world of llm",
    "hello llm world",
    "self vllm is great"
]
tokenizer.train(corpus, vocab_size=50)

# 2. 编码：文本 → Token ID
text = "hello world"
token_ids = tokenizer.encode(text)
print(f"文本: {text}")
print(f"Token IDs: {token_ids}")

# 3. 查看中间 Token（调试用）
tokens = tokenizer.encode_with_tokens(text)
print(f"Tokens: {tokens}")

# 4. 解码：Token ID → 文本
decoded = tokenizer.decode(token_ids)
print(f"解码: {decoded}")
```

运行 `examples/01_basic_inference.py` 可以看到完整的示例。

## 4. 核心概念总结

| 概念 | 说明 | 类比 |
|------|------|------|
| Token | 模型处理的最小文本单元 | 乐高积木的一块 |
| Tokenizer | 文本 ↔ Token 序列的转换器 | 翻译官 |
| Vocab | Token ↔ ID 的映射表 | 字典 |
| Prefill | 一次性处理所有输入 Token | 读完题目 |
| Decode | 逐个生成输出 Token | 逐步写出答案 |
| KV Cache | 缓存已计算的 Key/Value | 草稿纸（避免重复计算） |
| 自回归 | 每次生成一个 Token，追加后继续 | 接龙游戏 |
| 采样策略 | 从概率分布中选择 Token 的方法 | 掷骰子（但有偏向） |

## 5. 下一步

- [Tutorial 02: 分词器原理与实现](02_tokenizer_deep_dive.md) —— 深入理解 Tokenizer 的内部机制
- [Tutorial 03: KV Cache 详解](03_kv_cache_explained.md) —— 理解推理加速的核心技术

## 6. 与真实 vLLM 的对比

| 方面 | self_vllm | 真实 vLLM |
|------|-----------|----------|
| 分词器 | 从零实现简化版 BPE | 使用 HuggingFace Tokenizer |
| 模型 | 简化版 LLaMA | 支持多种模型架构 |
| 推理 | 教学演示用 | 高度优化的 CUDA 实现 |
| KV Cache | 概念讲解 | PagedAttention 管理 |

> 理解了这些基础概念后，你可以自信地说："我知道 LLM 推理是怎么回事了！"  
> 接下来让我们深入每个模块，看看它们是如何实现的。
