# Tutorial 03: KV Cache 篇 —— 推理加速的核心

> **面试主题**: KV Cache 原理、内存定量计算、优化策略  
> **配套代码**: `self_vllm/memory/kv_cache.py` (待实现)  
> **预计阅读**: 25 分钟  
> **面试频率**: ⭐⭐⭐⭐⭐（必问）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| KV Cache 是什么、为什么需要 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| KV Cache 内存定量计算 | ⭐⭐⭐⭐⭐ | 第 2 节 |
| KV Cache 带来的问题 | ⭐⭐⭐⭐ | 第 3 节 |
| 优化策略（GQA/量化/MQA） | ⭐⭐⭐⭐ | 第 4 节 |
| Prefix Caching | ⭐⭐⭐ | 第 4.3 节 |

---

## 1. KV Cache 原理

### 1.1 为什么需要 KV Cache

Attention 中，每个新 Token 需要与**所有历史 Token** 的 K,V 交互：

```
生成第 t 个 Token 时:
  Q_t × [K_1, K_2, ..., K_t]ᵀ → 相似度
  相似度 × [V_1, V_2, ..., V_t] → 输出

如果每次都重新计算所有 K,V:
  生成第 t 个 Token 要算 t 次 K,V 投影
  总计算量 = Σ_{t=1}^{n} O(t × d²) = O(n² × d²)
```

### 1.2 KV Cache 如何工作

```
KV Cache = 缓存每层 Attention 中所有历史 Token 的 K 和 V 向量

┌──────────────────────────────────────────────────────────┐
│  Layer 1                                                  │
│  K Cache: [k_1, k_2, k_3, ..., k_t]  (t × d_head)        │
│  V Cache: [v_1, v_2, v_3, ..., v_t]  (t × d_head)        │
├──────────────────────────────────────────────────────────┤
│  Layer 2                                                  │
│  K Cache: [k_1, k_2, ..., k_t]                           │
│  V Cache: [v_1, v_2, ..., v_t]                           │
├──────────────────────────────────────────────────────────┤
│  ...                                                      │
├──────────────────────────────────────────────────────────┤
│  Layer N                                                  │
│  K Cache: [k_1, k_2, ..., k_t]                           │
│  V Cache: [v_1, v_2, ..., v_t]                           │
└──────────────────────────────────────────────────────────┘

Decode 每步:
  ① 只计算新 Token 的 Q_new, K_new, V_new
  ② 将 K_new, V_new 追加到 Cache 末尾
  ③ Q_new × 整个 K Cache → Attention → × 整个 V Cache → 输出
```

### 1.3 为什么 Prefill 也要写 KV Cache？

```
Prefill 阶段处理所有输入 Token 时，每层的 K,V 已经算出来了。
把它们写入 Cache，Decode 阶段就可以直接用，不需要重算。

KV Cache 的本质: 用空间换时间。
存储成本: O(n × 层数 × 头数 × 维度)
节省计算: O(n² × d²) → O(n × d²)
```

---

## 2. 内存定量计算（面试必会）

### 2.1 计算公式

```
KV Cache 每 Token 大小 = 2 × N_layers × N_kv_heads × d_head × bytes_per_element

其中:
  2:          K 和 V 各一份
  N_layers:   Transformer 层数
  N_kv_heads: KV 头数（MHA=Q头数，GQA=更少的KV头数）
  d_head:     每个头的维度
  bytes:      fp16=2, fp32=4, int8=1
```

### 2.2 常见模型的计算示例

```
LLaMA-2-7B (MHA):
  N_layers=32, N_kv_heads=32, d_head=128, fp16
  每 Token = 2 × 32 × 32 × 128 × 2 = 524,288 B ≈ 0.5 MB
  序列 4096: 0.5MB × 4096 ≈ 2 GB

LLaMA-2-70B (GQA, g=8):
  N_layers=80, N_kv_heads=8, d_head=128, fp16
  每 Token = 2 × 80 × 8 × 128 × 2 = 327,680 B ≈ 0.33 MB
  序列 4096: 0.33MB × 4096 ≈ 1.3 GB

Qwen-7B (GQA):
  类似 LLaMA-2-7B 但 KV 头更少 → KV Cache 更小
```

### 2.3 面试定量题：一张 A100 能服务多少并发？

```
题目: A100-80GB 运行 LLaMA-2-7B (fp16), 上下文 4096，
     最多能同时服务多少请求？

解题:
  模型权重: 7B × 2B = 14 GB
  剩余给 KV Cache: 80 - 14 = 66 GB (还要留余量，按 60GB 算)
  每请求 KV Cache: 0.5MB × 4096 = 2 GB
  并发数 = 60GB / 2GB = 30 个请求

追问: 如果用 GQA (g=8)？
  每请求 = 0.33MB × 4096 ≈ 1.3 GB
  并发数 = 60 / 1.3 ≈ 46 个请求 (提升 53%)

追问: 如果用 INT8 量化 KV Cache？
  每请求再减半 → 并发数翻倍
```

### 2.4 KV Cache vs 模型权重：谁占主导？

```
关键洞察: 在长序列、大并发场景下，KV Cache 远超模型权重！

LLaMA-7B, batch=32, seq=4096:
  模型权重: 14 GB (固定)
  KV Cache: 32 × 2GB = 64 GB  ← 是权重的 4.5 倍！

这就是为什么 vLLM 把 90% 的优化精力放在 KV Cache 管理上。
```

---

## 3. KV Cache 带来的三大问题

### 3.1 问题一：内存浪费（内部碎片）

```
传统做法: 为每个请求预分配 max_seq_len 的连续内存

请求 A: 实际需要 100 tokens，预分配 4096 → 浪费 97.5%
请求 B: 实际需要 200 tokens，预分配 4096 → 浪费 95%

vLLM 论文测量: 传统系统 KV Cache 内存浪费 60%~80%
```

### 3.2 问题二：内存碎片（外部碎片）

```
不同请求长度不同，分配释放后产生碎片：

显存布局:
  [请求A ████] [空闲 ░░] [请求B ██] [空闲 ░] [请求C ██████]

空闲空间总量够，但不连续 → 无法分配给长请求
```

### 3.3 问题三：带宽瓶颈

```
Decode 每步需要从 HBM 读取整个 KV Cache:
  LLaMA-7B, seq=2048: KV Cache ≈ 1GB
  A100 带宽 2TB/s: 读取耗时 0.5ms
  这占 Decode 每步耗时的主要部分

→ KV Cache 越大，Decode 越慢（序列越长越慢）
```

---

## 4. KV Cache 优化策略

### 4.1 GQA/MQA（从源头减少）

```
减少 KV 头数 → KV Cache 按比例缩小
  MHA → GQA(g=8): KV Cache / 8
  MHA → MQA(g=1): KV Cache / 32

代价: 模型质量轻微下降（GQA 几乎无损，MQA 明显）
```

### 4.2 KV Cache 量化

```
KV Cache 用 INT8/FP8 存储:
  fp16 → int8: 大小减半
  实测质量损失通常 <1%

注意区分:
  模型权重量化 (W8A8, GPTQ, AWQ): 压缩模型本身
  KV Cache 量化: 只压缩缓存，推理时反量化计算
  两者可以叠加使用
```

### 4.3 Prefix Caching（前缀缓存）

```
场景: 多个请求共享相同的 System Prompt

不用 Prefix Caching:
  每个请求都要重新 Prefill System Prompt → 重复计算

用 Prefix Caching (vLLM Automatic Prefix Caching):
  System Prompt 的 KV Cache 只算一次，多个请求共享
  新请求命中缓存 → 跳过这部分 Prefill → TTFT 大幅降低

实现关键: 需要引用计数管理共享的 KV Cache 块
（PagedAttention 的 Block 机制天然支持，见 Tutorial 04）
```

### 4.4 Sliding Window Attention（窗口注意力）

```
只缓存最近 W 个 Token 的 KV:
  Mistral-7B: W=4096
  KV Cache 上界 = W，不随序列增长

代价: 超出窗口的信息无法直接访问（通过层间传递间接获取）
```

### 4.5 优化策略汇总表

| 策略 | 减少比例 | 质量影响 | 实现难度 |
|------|---------|---------|---------|
| GQA (g=8) | 8× | 几乎无损 | 训练时决定 |
| MQA (g=1) | 32× | 明显下降 | 训练时决定 |
| KV Cache INT8 | 2× | 轻微 | 推理时实现 |
| Prefix Caching | 取决于共享率 | 无损 | 推理时实现 |
| Sliding Window | 上界固定 | 长程信息受限 | 训练时决定 |

---

## 5. 面试高频问题 Q&A

### Q1: KV Cache 是什么？为什么需要？

```
A: KV Cache 是缓存每层 Attention 中所有历史 Token 的
Key 和 Value 向量。

需要的原因: 自回归生成时，每个新 Token 要与所有历史
Token 做 Attention。不缓存则每步重算所有 K,V，
总计算 O(n²)；缓存后每步只算新 Token 的 K,V，
总计算 O(n)。本质是空间换时间。
```

### Q2: 如何估算 KV Cache 大小？

```
A: 每 Token = 2 × 层数 × KV头数 × 头维度 × 字节数

例: LLaMA-2-7B (32层, 32 KV头, 128维, fp16):
    2 × 32 × 32 × 128 × 2 = 0.5 MB/token
    4096 长度 = 2 GB/请求

（能现场算出这个数是加分项）
```

### Q3: KV Cache 和 FlashAttention 的关系？

```
A: 两者解决不同问题，互补而非替代：

FlashAttention: 优化 Attention 计算本身，避免物化
  n×n 矩阵，主要优化 Prefill。

KV Cache: 缓存历史 K,V 避免重复计算，是 Decode
  的基础。但带来内存管理问题。

vLLM 中: Prefill 用 FlashAttention 风格 kernel，
Decode 用 PagedAttention kernel（处理分页的 KV Cache）。
```

### Q4: 为什么长序列推理越来越慢？

```
A: Decode 每步需要读取整个 KV Cache，序列越长
KV Cache 越大，内存读取时间越长。
同时 Attention 计算也是 O(n)/步。

缓解: GQA 减少 KV 头、KV 量化减少字节数、
Sliding Window 限制上界、PagedAttention 减少浪费。
```

### Q5: Prefix Caching 是怎么实现的？

```
A: 核心是识别请求间的公共前缀，共享其 KV Cache：

1. 将输入 Token 序列按 Block 大小分块
2. 用 Token 内容的哈希作为 Block 的 key
3. 新请求到来时，逐 Block 查哈希表
4. 命中 → 直接引用已有 Block（引用计数+1），跳过 Prefill
5. 未命中 → 正常计算

PagedAttention 的分块机制天然支持这种共享。
典型收益: 多轮对话、共享 System Prompt 场景 TTFT 降 50%+。
```

---

## 6. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| KV Cache 用空间换时间 | 缓存历史 K,V 避免重复计算 |
| 每 Token KV = 2×层×KV头×头维×字节 | 面试现场必会计算 |
| 长序列大并发下 KV Cache 远超模型权重 | vLLM 优化的核心动机 |
| 三大问题：浪费、碎片、带宽 | PagedAttention 逐一解决 |
| GQA 是最有效的源头优化 | KV Cache / 8，质量几乎无损 |

## 下一篇

[Tutorial 04: PagedAttention 篇](04_paged_attention.md) —— 操作系统虚拟内存思想解决 KV Cache 管理
