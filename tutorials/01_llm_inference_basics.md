# Tutorial 01: LLM 推理基础 —— 从输入到输出

> **难度**: 入门  
> **配套代码**: `self_vllm/tokenizer/`, `examples/01_basic_inference.py`  
> **预计阅读**: 25 分钟  
> **面试覆盖**: LLM 推理流程、Prefill/Decode、自回归生成、KV Cache 原理

---

## 引言

当你向 ChatGPT 提问时，背后发生了什么？

```
你输入: "什么是机器学习？"
模型输出: "机器学习是人工智能的一个分支..."
```

这看似简单的"一问一答"，实际上经历了多个精心设计的步骤。
本教程将带你理解 LLM（大语言模型）推理的完整流程。

---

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

**面试要点**: Token 是什么粒度？

> Token 不一定是完整的单词，可能是子词（subword）。BPE 算法会根据训练语料中
> 字符对的频率决定分词粒度。常见词会被合并为完整词，罕见词会被拆分为子词。

### 1.2 模型推理：数字 → 预测

模型接收 Token ID 序列，经过以下变换：

```
Token IDs: [1523, 2847]
    │
    ▼ Embedding 层 (查表)
Token Embeddings: [2个向量, 维度=4096]
    │
    ▼ 位置编码 (RoPE)
位置感知表示: [2个向量, 维度=4096]
    │
    ▼ Transformer Layer × N 层
    │   ├── LayerNorm
    │   ├── Multi-Head Attention
    │   ├── Residual Connection
    │   ├── LayerNorm
    │   └── FFN (Feed-Forward Network)
    │
    ▼ 最终输出
Hidden States: [2个向量, 维度=4096]
    │
    ▼ LM Head (线性层)
Logits: [2个向量, 维度=词表大小]  ← 每个位置预测下一个 Token
```

### 1.3 采样策略：Logits → Token

从 logits（概率分布）中选择一个 Token 作为输出：

```
┌───────────────────────────────────────────────────────────┐
│ 采样策略对比                                               │
├─────────────────┬─────────────────────────────────────────┤
│ Greedy          │ 直接选概率最高的 Token                    │
│                 │ 确定性，但容易重复和缺乏多样性              │
├─────────────────┼─────────────────────────────────────────┤
│ Top-k           │ 从概率最高的 k 个候选中随机选择            │
│                 │ k=1 等价于 Greedy                        │
├─────────────────┼─────────────────────────────────────────┤
│ Top-p (Nucleus) │ 从累计概率达到 p 的最小候选集中随机选择    │
│                 │ 动态调整候选数量                          │
├─────────────────┼─────────────────────────────────────────┤
│ Temperature     │ 控制分布的"尖锐度"                        │
│                 │ 低温→确定性强; 高温→随机性强               │
│                 │ temp=0 等价于 Greedy                     │
└─────────────────┴─────────────────────────────────────────┘
```

**Temperature 的数学原理**:

```
原始 logits: [2.0, 1.5, 1.0, 0.5]

应用 Temperature (T):
  新 logits = 原始 logits / T

  T=1.0 (标准): [2.0, 1.5, 1.0, 0.5]  → softmax → 较均匀
  T=0.5 (低温): [4.0, 3.0, 2.0, 1.0]  → softmax → 集中在高分项
  T=2.0 (高温): [1.0, 0.75, 0.5, 0.25] → softmax → 更分散

低温 → 输出更确定（接近 Greedy）
高温 → 输出更随机（更有创意但可能不连贯）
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

**面试要点**: 为什么 LLM 是自回归的？

> 因为语言生成本质上是条件概率的链式分解：
> P(句子) = P(x₁) × P(x₂|x₁) × P(x₃|x₁,x₂) × ...
> 每步生成依赖之前所有 Token，所以必须串行。

---

## 2. 推理的两个阶段：Prefill 与 Decode

这是面试中 **高频考点**，必须理解透彻。

### 2.1 Prefill 阶段（预填充）

```
输入: "什么是机器学习？" → [t1, t2, t3, t4, t5]  (5个Token)

Prefill 阶段一次性处理所有 5 个 Token:
  - 对每个 Token 计算 Q, K, V
  - 进行完整的 Attention 计算
  - 将 K, V 缓存到 KV Cache
  - 输出最后一个位置的 logits → 采样得到第一个生成 Token
```

**特点**:
- 计算密集（处理大量 Token）
- 可以并行（矩阵运算）
- 只做一次
- 主要瓶颈：计算量

### 2.2 Decode 阶段（解码）

```
每步只处理 1 个新 Token:
  步骤 1: 输入 [t6]，查询 KV Cache 中 [t1~t5] 的 K,V
  步骤 2: Attention 计算
  步骤 3: 缓存新的 K,V
  步骤 4: 采样得到下一个 Token
  ... 重复直到 <eos> 或 max_tokens
```

**特点**:
- 内存密集（大量读写 KV Cache）
- 必须串行（每步依赖上一步结果）
- 每次只计算 1 个 Token
- 主要瓶颈：内存带宽

### 2.3 Prefill vs Decode 对比表

| 对比项 | Prefill | Decode |
|--------|---------|--------|
| 处理 Token 数 | 所有输入 Token（一次性） | 每次 1 个新 Token |
| 计算特征 | 计算密集 (Compute-bound) | 内存带宽密集 (Memory-bound) |
| GPU 利用率 | 高（矩阵乘充分并行） | 低（每次只算一个 Token） |
| 瓶颈 | FLOPs（计算能力） | 内存带宽（KV Cache 读写） |
| Attention 复杂度 | O(n²) | O(n)（对每步而言） |
| 优化方向 | 减少计算量 | 减少内存访问 |

### 2.4 为什么区分这两个阶段？（面试高频）

**面试问题**: 为什么 LLM 推理要区分 Prefill 和 Decode？

**标准回答**:

```
核心原因: 两个阶段的性能瓶颈完全不同，需要不同的优化策略。

Prefill:
  - 一次处理 n 个 Token
  - 计算量: O(n² × d)（Attention） + O(n × d²)（FFN）
  - GPU 算力是瓶颈 → 优化方向: 算子融合、并行计算
  - 类似"读题"：一次看完所有输入

Decode:
  - 每次只处理 1 个新 Token
  - 计算量: O(n × d)（Attention，需要读取所有历史 KV）
  - 内存带宽是瓶颈 → 优化方向: KV Cache 管理、批处理
  - 类似"答题"：一步一步写

如果不区分:
  - 对 Prefill 使用 Decode 的策略 → 浪费算力
  - 对 Decode 使用 Prefill 的策略 → 显存溢出
```

### 2.5 性能计算示例

假设模型配置：
- 模型: LLaMA-7B
- 隐藏维度 d = 4096
- 层数 N = 32
- 词表大小 V = 32000
- KV 头数 = 32, KV 维度 = 128

```
Prefill 阶段（假设输入 n=512 tokens）:
  Attention 计算量 ≈ 2 × n × n × d × N
                   = 2 × 512 × 512 × 4096 × 32
                   ≈ 68.7 GFLOPs

Decode 阶段（假设已生成 m=256 tokens）:
  每步 Attention 计算量 ≈ 2 × n × d × N
                        = 2 × (512+256) × 4096 × 32
                        ≈ 201 MFLOPs
  （注意：远小于 Prefill，但需要读取大量 KV Cache）

KV Cache 内存占用（每个 Token）:
  = 2 × N_layers × n_heads × d_head × sizeof(float16)
  = 2 × 32 × 32 × 128 × 2 bytes
  = 524,288 bytes ≈ 0.5 MB

总 KV Cache（768 tokens）:
  = 768 × 0.5 MB ≈ 384 MB  ← 一个请求就需要这么多！
```

---

## 3. KV Cache 详解

### 3.1 为什么需要 KV Cache？

在 Transformer 的 Self-Attention 中：

```
Attention(Q, K, V) = softmax(Q × Kᵀ / √d) × V

自回归生成时，每步需要:
  - 新 Token 的 Query: Q_new（1 个向量）
  - 所有 Token 的 Key: K_all（n 个向量）
  - 所有 Token 的 Value: V_all（n 个向量）

如果不缓存 K,V:
  生成第 k 个 Token 时，需要重新计算前 k-1 个 Token 的 K,V
  总计算量 = O(1 + 2 + 3 + ... + n) = O(n²)

使用 KV Cache:
  前 k-1 个 Token 的 K,V 已经缓存在内存中
  每步只需计算新 Token 的 Q,K,V
  总计算量 = O(n)
```

### 3.2 KV Cache 的内存挑战

```
LLaMA-7B 的 KV Cache 大小:
  每个 Token: 2 × 32层 × 32头 × 128维 × 2字节(fp16) = 0.5 MB
  1000 个 Token: 500 MB
  4096 个 Token (常见 max_length): 2 GB ← 单个请求！

如果同时服务 32 个请求（batch_size=32）:
  KV Cache 总需求 = 32 × 2 GB = 64 GB ← 远超 GPU 显存！

这就是为什么 vLLM 的 PagedAttention 如此重要：
  通过按需分配 + 分页管理，大幅降低内存浪费。
```

---

## 4. 推理服务的核心挑战

### 4.1 内存管理

```
问题: KV Cache 需要大量显存，但不同请求的长度不同
传统方案: 预分配最大长度的内存 → 浪费严重
PagedAttention: 按需分页分配 → 接近零浪费

对比:
  传统: 请求需要 100 tokens，但预分配 2048 tokens → 浪费 95%
  PagedAttention: 请求需要 100 tokens，分配 ~100 tokens → 浪费 <4%
```

### 4.2 批处理效率

```
问题: 不同请求的生成速度不同（有的 10 tokens 就完了，有的要 500）
传统方案: Static Batching，等所有请求完成才能处理下一批
Continuous Batching: 每个 token 步骤动态调度，完成的请求立即让出位置

效率对比:
  Static Batching: GPU 利用率 ≈ 40-60%（大量空转）
  Continuous Batching: GPU 利用率 ≈ 90%+（始终满载）
```

### 4.3 延迟与吞吐的权衡

```
低延迟场景（聊天对话）:
  - 用户希望第一个 Token 尽快出现
  - Prefill 延迟（TTFT: Time To First Token）很重要
  - Decode 速度（TPS: Tokens Per Second）很重要

高吞吐场景（批量翻译）:
  - 总体处理量是重点
  - 可以接受较高延迟，换取更大 batch
  - 吞吐量（Total Tokens/Second）是目标
```

---

## 5. 面试高频问题 Q&A

### Q1: LLM 推理的完整流程是什么？

```
A: 完整流程分为以下步骤：

1. Tokenize: 将输入文本通过分词器转换为 Token ID 序列
2. Prefill: 一次性处理所有输入 Token
   - Embedding 查表获取向量
   - 加上位置编码
   - 经过 N 层 Transformer（Attention + FFN）
   - 缓存每层的 Key 和 Value 到 KV Cache
   - 获取最后一个位置的 logits
3. Decode (循环):
   - 采样得到一个 Token
   - 计算新 Token 的 Q,K,V
   - 用 Q 与缓存的所有 K 做 Attention
   - 用 Attention 结果加权 V 得到输出
   - 将新的 K,V 追加到 KV Cache
   - 重复直到生成 <eos> 或达到 max_tokens
4. Detokenize: 将生成的 Token ID 序列转回文本
```

### Q2: Prefill 和 Decode 有什么区别？

```
A: 核心区别在于处理 Token 的数量和瓶颈类型：

Prefill:
- 一次处理所有输入 Token（可能几百上千个）
- 计算密集（大量矩阵乘法）
- 可以高度并行
- 瓶颈：GPU 算力

Decode:
- 每次只处理 1 个新 Token
- 内存带宽密集（需要读取整个 KV Cache）
- 必须串行
- 瓶颈：显存带宽

优化策略也不同：
- Prefill: 用 FlashAttention 减少 HBM 读写
- Decode: 用 Continuous Batching 提高 GPU 利用率
```

### Q3: KV Cache 是什么？为什么需要？

```
A: 
是什么: KV Cache 是缓存 Transformer 每层 Attention 中所有历史 Token
的 Key 和 Value 向量。

为什么需要:
- 自回归生成时，每个新 Token 需要与所有历史 Token 做 Attention
- 如果不缓存，每次都要重新计算历史 Token 的 K,V → O(n²) 计算
- 缓存后每步只需计算新 Token 的 K,V → O(1) 计算（但需要 O(n) 内存读取）

代价:
- 内存占用大：每个 Token 的 KV Cache ≈ 0.5MB（7B 模型）
- 4096 长度的序列需要 ~2GB 显存
```

### Q4: 为什么 Decode 阶段是 Memory-bound？

```
A: 关键在于 Arithmetic Intensity（算术强度）：

算术强度 = 计算量 / 内存访问字节数

Decode 阶段:
- 每步只处理 1 个 Token
- 但需要从显存读取所有历史 Token 的 KV Cache
- 计算量: O(n) 次乘加（n 是历史 Token 数）
- 内存访问: O(n × d) 个浮点数（KV 向量）
- 算术强度很低 → GPU 大部分时间在等数据从显存传来

Prefill 阶段:
- 一次处理 n 个 Token
- 计算量: O(n²) 次乘加
- 内存访问: O(n × d) 个浮点数
- 算术强度高 → GPU 算力是瓶颈
```

### Q5: Temperature、Top-k、Top-p 分别是什么？

```
A: 它们都是控制生成多样性的采样策略：

Temperature (温度):
- 在 softmax 前将 logits 除以 T
- T < 1: 分布更尖锐，输出更确定
- T > 1: 分布更平坦，输出更随机
- T = 0: 等价于 Greedy（选最大值）

Top-k:
- 只保留概率最高的 k 个候选
- 从中按概率重新归一化后采样
- k=1 等价于 Greedy
- 问题: k 是固定的，但有时最优候选数量是变化的

Top-p (Nucleus Sampling):
- 从高到低累积概率，直到累计达到 p
- 从这些候选中采样
- 动态调整候选数量（分布集中时候选少，分散时候选多）
- 通常 p=0.9 或 0.95
```

### Q6: 什么是 TTFT 和 TPS？

```
A: 
TTFT (Time To First Token):
- 从请求发出到收到第一个生成 Token 的时间
- 反映 Prefill 阶段的速度
- 用户感知延迟的关键指标

TPS (Tokens Per Second):
- 每秒生成的 Token 数量
- 反映 Decode 阶段的速度
- 用户感知生成速度的指标

优化方向:
- 减少 TTFT: 优化 Prefill（更好的 Attention 算子、量化）
- 提高 TPS: 优化 Decode（KV Cache 管理、批处理）
```

---

## 6. 动手实践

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

---

## 7. 核心概念总结

| 概念 | 说明 | 类比 | 面试重要度 |
|------|------|------|-----------|
| Token | 模型处理的最小文本单元 | 乐高积木的一块 | ⭐⭐⭐ |
| Tokenizer | 文本 ↔ Token 序列的转换器 | 翻译官 | ⭐⭐⭐ |
| Prefill | 一次性处理所有输入 Token | 读完题目 | ⭐⭐⭐⭐⭐ |
| Decode | 逐个生成输出 Token | 逐步写出答案 | ⭐⭐⭐⭐⭐ |
| KV Cache | 缓存已计算的 Key/Value | 草稿纸 | ⭐⭐⭐⭐⭐ |
| 自回归 | 每次生成一个 Token | 接龙游戏 | ⭐⭐⭐⭐ |
| Temperature | 控制随机性的参数 | 调节"创造力" | ⭐⭐⭐⭐ |
| Top-k/Top-p | 限制采样候选范围 | 缩小选择圈 | ⭐⭐⭐⭐ |
| TTFT | 首 Token 延迟 | 开始回答的速度 | ⭐⭐⭐ |
| Memory-bound | 内存带宽是瓶颈 | 数据搬运工 | ⭐⭐⭐⭐⭐ |
| Compute-bound | 计算能力是瓶颈 | 计算器 | ⭐⭐⭐⭐ |

---

## 8. 下一步

- [Tutorial 02: 分词器原理与实现](02_tokenizer_deep_dive.md) —— 深入理解 Tokenizer 的内部机制
- [Tutorial 03: KV Cache 详解](03_kv_cache_explained.md) —— 理解推理加速的核心技术

## 9. 与真实 vLLM 的对比

| 方面 | self_vllm | 真实 vLLM |
|------|-----------|----------|
| 分词器 | 从零实现简化版 BPE | 使用 HuggingFace Tokenizer |
| 模型 | 简化版 LLaMA | 支持多种模型架构 |
| 推理 | 教学演示用 | 高度优化的 CUDA 实现 |
| KV Cache | 概念讲解 | PagedAttention 管理 |
| 批处理 | 教学演示 | CUDA Graph + Continuous Batching |
| 注意力算子 | 标准实现 | FlashAttention |

> 理解了这些基础概念后，你可以自信地说："我知道 LLM 推理是怎么回事了！"  
> 接下来让我们深入每个模块，看看它们是如何实现的。
