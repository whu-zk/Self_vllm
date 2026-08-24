# Tutorial 02: Attention 与 FlashAttention 篇

> **面试主题**: Attention 计算流程、MHA/MQA/GQA、FlashAttention 原理  
> **配套代码**: `self_vllm/models/attention.py` (待实现)  
> **预计阅读**: 30 分钟  
> **面试频率**: ⭐⭐⭐⭐⭐（必问）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| Attention 计算公式与复杂度 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| MHA vs MQA vs GQA | ⭐⭐⭐⭐⭐ | 第 2 节 |
| FlashAttention 为什么快 | ⭐⭐⭐⭐⭐ | 第 3 节 |
| GPU 存储层次 (SRAM/HBM) | ⭐⭐⭐⭐ | 第 3.1 节 |
| KV Cache 与 Attention 的关系 | ⭐⭐⭐⭐ | 第 2.4 节 |

---

## 1. Attention 计算流程

### 1.1 标准公式

```
Attention(Q, K, V) = softmax(Q × Kᵀ / √d_k) × V

逐步拆解（设序列长度 n，头维度 d_k）:
  ① Q × Kᵀ:        [n × d_k] × [d_k × n] → [n × n]  相似度矩阵
  ② / √d_k:        缩放，防止点积过大导致 softmax 梯度消失
  ③ Mask (可选):    因果掩码，让位置 i 只能看到 ≤i 的位置
  ④ softmax:        每行归一化为概率分布
  ⑤ × V:           [n × n] × [n × d_k] → [n × d_k]  加权输出
```

### 1.2 复杂度分析（面试必会定量分析）

```
计算复杂度: O(n² × d)
  - QKᵀ: O(n² × d)
  - Attention × V: O(n² × d)

内存复杂度: O(n²)
  - 中间矩阵 [n × n] 必须完整存储（标准实现的致命问题）

n=4096 时:
  中间矩阵大小 = 4096 × 4096 × 2 bytes = 32MB（单个头！）
  32 层 × 32 头 = 32GB → 完全不可行
  → 这就是 FlashAttention 要解决的问题
```

### 1.3 为什么除以 √d_k？（高频追问）

```
设 q, k 的每个分量是均值 0、方差 1 的独立随机变量，
则点积 q·k = Σ qᵢkᵢ 的方差 = d_k。

d_k 越大 → 点积值的绝对值越大 → softmax 进入饱和区
→ 梯度接近 0 → 训练不稳定。

除以 √d_k 把方差重新归一到 1，保证 softmax 梯度健康。
```

### 1.4 因果掩码 (Causal Mask)

```
Decoder-only LLM 训练时，位置 i 只能关注 ≤ i 的位置：

     t1   t2   t3   t4
t1 [  1    0    0    0 ]
t2 [  1    1    0    0 ]
t3 [  1    1    1    0 ]
t4 [  1    1    1    1 ]

推理时不需要显式 Mask（Decode 每步只有 1 个新 Query，
天然只计算它与历史 K 的相似度）。
```

---

## 2. MHA / MQA / GQA（高频对比题）

### 2.1 三种架构对比

```
MHA (Multi-Head Attention) - 原始形态:
  Q 头数 = K 头数 = V 头数 = h
  每个 Q 头有自己独立的 K,V 头
  [Q1 Q2 Q3 Q4]  每个 Q 配一个 K,V
  [K1 K2 K3 K4]
  [V1 V2 V3 V4]

MQA (Multi-Query Attention) - 极端共享:
  Q 头数 = h，K,V 头数 = 1
  所有 Q 头共享同一组 K,V
  [Q1 Q2 Q3 Q4]
  [K1]              ← 只有一份
  [V1]

GQA (Grouped-Query Attention) - 折中方案:
  Q 头数 = h，K,V 头数 = g (g < h, g 整除 h)
  每 h/g 个 Q 头共享一组 K,V
  [Q1 Q2 | Q3 Q4 | Q5 Q6 | Q7 Q8]
  [K1    | K2    | K3    | K4    ]   g=4
```

### 2.2 定量对比（LLaMA-2-70B 为例）

```
配置: h=64 个 Q 头, d_head=128, 80 层

KV Cache 每 Token 大小:
  MHA (g=64): 2 × 80 × 64 × 128 × 2B = 2.6 MB/token
  GQA (g=8):  2 × 80 × 8  × 128 × 2B = 0.33 MB/token  ← 8 倍节省！
  MQA (g=1):  2 × 80 × 1  × 128 × 2B = 0.04 MB/token

结论: GQA 是质量与效率的最佳平衡点，LLaMA-2/3、Qwen 均采用
```

### 2.3 为什么 GQA 能减少 KV Cache？（面试标准回答）

```
A: KV Cache 存储的是 K,V 头的数据。
MHA 每个 Q 头都有独立 K,V，KV Cache 与 Q 头数成正比。
GQA 让多个 Q 头共享 K,V，KV Cache 只与 KV 头数 g 成正比。

好处:
1. KV Cache 缩小 h/g 倍 → 同样显存能服务更多请求
2. Decode 时每步读取的 KV 数据减少 → 缓解 Memory-bound
3. 质量损失很小（实验表明 GQA 接近 MHA，远好于 MQA）
```

---

## 3. FlashAttention（高频考点）

### 3.1 前置知识：GPU 存储层次

```
┌─────────────────────────────────────────┐
│  HBM (显存)      80GB     带宽 2 TB/s   │ ← 慢但大
│  ┌─────────────────────────────────┐    │
│  │  SRAM (片上)  20MB   带宽 19 TB/s │ ← 快但小
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘

标准 Attention 的问题:
  中间矩阵 S = QKᵀ [n × n] 必须写回 HBM，再读出来做 softmax，
  再写回 HBM，再读出来乘 V → 大量 HBM 读写，IO 成为瓶颈
```

### 3.2 FlashAttention 的核心思想

**面试标准回答**:

```
FlashAttention 通过 "分块计算 (tiling)" + "在线 softmax"
避免将 n×n 中间矩阵写入 HBM：

1. 分块 (Tiling):
   把 Q,K,V 切成能放进 SRAM 的小块
   每次只在 SRAM 中计算一小块的 QKᵀ → softmax → ×V

2. 在线 softmax (Online Softmax):
   softmax 需要全局最大值和总和，但分块后看不到全局
   技巧: 维护运行中的 max 和 sum，每处理新块就
   用修正系数 rescale 已有结果，增量更新
   → 无需存储完整 n×n 矩阵就能得到精确 softmax 结果

3. 重计算 (Recomputation):
   反向传播不存储 n×n 矩阵，而是从 SRAM 友好的
   统计量重新计算 attention 块

效果 (A100, seq=4096):
  - 速度: 2~4 倍提升
  - 显存: O(n²) → O(n)，长序列支持大幅增强
  - 结果: 数学上精确等价（不是近似！）
```

### 3.3 FlashAttention 面试追问集

**追问 1: FlashAttention 是近似算法吗？**
```
不是。在线 softmax 是精确计算的数学技巧，
结果与标准 Attention 完全一致（浮点误差级别）。
```

**追问 2: 为什么能省显存？**
```
标准实现需要物化 n×n 的 S 和 P 矩阵（O(n²)）。
FlashAttention 只保存每行的 softmax 统计量
(max, sum, 输出)，显存 O(n)。
```

**追问 3: 对 Decode 阶段帮助大吗？**
```
有限。FlashAttention 主要优化 Prefill（n×n 计算）。
Decode 每步 Q 只有 1 行，n×n 矩阵退化为 1×n，
中间结果本来就小。vLLM 中 Decode 用的是专门的
PagedAttention kernel（见 Tutorial 04）。
```

**追问 4: FlashAttention-2/3 的改进？**
```
FA2: 更好的并行化（增加序列长度维度的并行）、
     减少非矩阵乘操作、优化 warp 分工
FA3: 利用 H100 特性（TMA、WGMMA、FP8 支持），
     异步流水线（GEMM 与 softmax 重叠）
```

---

## 4. 代码实现对照

```python
# self_vllm/models/attention.py (待实现) 的核心逻辑

def attention(query, key, value, mask=None):
    """标准 Attention 实现，教学版（非 FlashAttention）"""
    d_k = query.size(-1)
    # ① QKᵀ / √d_k
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # ② Mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    # ③ Softmax
    attn_weights = torch.softmax(scores, dim=-1)
    # ④ 加权 V
    return torch.matmul(attn_weights, value)

# 面试时能指出: 这个实现会把 n×n 的 scores 完整物化，
# 正是 FlashAttention 要避免的
```

---

## 5. 面试高频问题 Q&A

### Q1: Attention 的计算和内存复杂度分别是多少？

```
A: 计算 O(n² × d)，内存 O(n²)（标准实现需物化 n×n 矩阵）。
n 很大时（32K+ 上下文），O(n²) 内存成为主要瓶颈，
这是 FlashAttention、Sliding Window Attention 等
优化的动机。
```

### Q2: 为什么 MQA 没有 GQA 流行？

```
A: MQA 只保留 1 组 KV，压缩过于激进，模型质量
明显下降（尤其在较大模型上）。
GQA 是折中：g 通常取 8，KV Cache 缩小 8 倍的同时
质量几乎无损。工程上"够用就好"的压缩率最优。
```

### Q3: FlashAttention 解决了什么根本问题？

```
A: 标准 Attention 是 IO-bound 的：大量 HBM 读写
n×n 中间矩阵。FlashAttention 通过分块 + 在线 softmax
把所有中间结果留在 SRAM，把 Attention 变成
Compute-bound，同时显存从 O(n²) 降到 O(n)。
关键词: tiling、online softmax、recomputation、IO-aware。
```

### Q4: RoPE 和 Attention 是什么关系？（延伸）

```
A: RoPE 在计算 QKᵀ 之前对 Q,K 施加旋转位置编码，
使得 q_m · k_n 只依赖相对位置 (m-n)：
  <R(m)q, R(n)k> = f(q, k, m-n)
优点: 相对位置感知、天然支持一定程度的长度外推。
LLaMA、Qwen 系列均采用 RoPE；配合 NTK-aware、
YaRN 等技术可进一步扩展上下文长度。
```

---

## 6. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| Attention = softmax(QKᵀ/√d)V | 相似度加权求和 |
| 复杂度: 计算 O(n²d)，内存 O(n²) | 长序列的两大敌人 |
| GQA 共享 KV 头 | KV Cache 缩小 h/g 倍，质量几乎无损 |
| FlashAttention = tiling + online softmax | 把 IO-bound 变 Compute-bound |
| FlashAttention 是精确算法 | 不是近似，数学等价 |

## 下一篇

[Tutorial 03: KV Cache 篇](03_kv_cache.md) —— KV Cache 的内存定量计算与优化策略
