# Tutorial 01: 基础原理篇 —— LLM 推理流程与分词器

> **面试主题**: LLM 推理流程、Prefill/Decode、自回归生成、分词器  
> **配套代码**: `self_vllm/tokenizer/`  
> **预计阅读**: 30 分钟  
> **面试频率**: ⭐⭐⭐⭐⭐（必问基础）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| LLM 推理完整流程 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| Prefill vs Decode 区别 | ⭐⭐⭐⭐⭐ | 第 2 节 |
| 自回归生成原理 | ⭐⭐⭐⭐ | 第 1.4 节 |
| 采样策略（Temperature/Top-k/Top-p） | ⭐⭐⭐⭐ | 第 1.3 节 |
| BPE 分词算法 | ⭐⭐⭐⭐ | 第 3 节 |
| 词表大小权衡 | ⭐⭐⭐ | 第 3.4 节 |

---

## 1. LLM 推理的完整流程

### 1.1 总览

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   输入处理    │ →  │   模型推理    │ →  │   输出处理    │
│  (Tokenize)  │    │  (Forward)   │    │  (Detokenize)│
└──────────────┘    └──────────────┘    └──────────────┘
```

**面试标准回答**（推理完整流程）:

```
1. Tokenize: 输入文本 → Token ID 序列
2. Prefill: 一次性处理所有输入 Token
   - Embedding 查表 + 位置编码
   - 经过 N 层 Transformer (Attention + FFN)
   - 缓存每层的 K,V 到 KV Cache
   - 取最后位置的 logits 采样出第一个生成 Token
3. Decode (循环):
   - 计算新 Token 的 Q,K,V
   - Q 与缓存的所有 K 做 Attention，结果加权 V
   - 新 K,V 追加到 KV Cache
   - 采样下一个 Token
   - 重复直到 <eos> 或 max_tokens
4. Detokenize: Token ID 序列 → 文本
```

### 1.2 模型前向传播细节

```
Token IDs: [1523, 2847]
    │
    ▼ Embedding 查表
Token Embeddings: [2 × 4096]
    │
    ▼ RoPE 位置编码（LLaMA 系模型）
位置感知表示
    │
    ▼ Transformer Layer × N 层
    │   ├── RMSNorm（LLaMA 用 RMSNorm，GPT 用 LayerNorm）
    │   ├── Multi-Head Attention (带 KV Cache)
    │   ├── Residual Connection
    │   ├── RMSNorm
    │   └── FFN (LLaMA 用 SwiGLU)
    │
    ▼ LM Head (线性层)
Logits: [词表大小]  ← 最后一个位置的 logits 用于采样
```

**面试要点**: LLaMA 与 GPT 架构的关键差异

| 组件 | GPT-2 | LLaMA |
|------|-------|-------|
| 归一化 | LayerNorm (Post-Norm) | RMSNorm (Pre-Norm) |
| 位置编码 | 绝对位置编码 | RoPE 旋转位置编码 |
| FFN 激活 | GELU | SwiGLU |
| Attention | MHA | GQA (Grouped-Query Attention) |

### 1.3 采样策略详解

**Temperature 的数学原理**:

```
应用 Temperature (T):  logits' = logits / T

  T=1.0 (标准): [2.0, 1.5, 1.0, 0.5]     → 正常分布
  T=0.5 (低温): [4.0, 3.0, 2.0, 1.0]     → 尖锐，更确定
  T=2.0 (高温): [1.0, 0.75, 0.5, 0.25]   → 平坦，更随机

低温 → 接近 Greedy；高温 → 更有创意但可能不连贯
```

**面试标准回答**（三种采样策略）:

```
Greedy: 直接选概率最高的 Token，确定性强但易重复

Top-k: 只保留概率最高的 k 个候选，重新归一化后采样
  缺点: k 固定，但最优候选数量应随分布形状动态变化
  （分布集中时应只留 2-3 个，分散时应留更多）

Top-p (Nucleus Sampling): 从高到低累积概率直到达到阈值 p，
  从这些候选中采样。动态调整候选数量，解决了 Top-k 的缺点。
  常用 p=0.9~0.95

实际应用中常组合使用: temperature + top_p + repetition_penalty
```

### 1.4 自回归生成

```
第1步: 输入 "hello world"              → 预测 → "is"
第2步: 输入 "hello world is"           → 预测 → "a"
第3步: 输入 "hello world is a"         → 预测 → "great"
第4步: 输入 "hello world is a great"   → 预测 → "<eos>"
```

**面试要点**: 为什么 LLM 是自回归的？

> 语言生成是条件概率的链式分解：
> \(P(x_1, x_2, ..., x_n) = \prod_{i=1}^{n} P(x_i \mid x_1, ..., x_{i-1})\)
> 每步生成依赖之前所有 Token，所以 Decode 必须串行。
> 这也是为什么推理服务很难通过"并行生成"加速的根本原因。

---

## 2. Prefill 与 Decode（面试必问）

### 2.1 核心对比

| 对比项 | Prefill | Decode |
|--------|---------|--------|
| 处理 Token 数 | 所有输入（一次） | 每步 1 个新 Token |
| 计算特征 | Compute-bound | Memory-bound |
| GPU 利用率 | 高（大矩阵乘） | 低（每次仅 1 token） |
| 瓶颈 | FLOPs | 显存带宽 |
| Attention 复杂度 | O(n²) | O(n)/步 |
| 优化方向 | FlashAttention、算子融合 | KV Cache 管理、批处理 |

### 2.2 为什么 Decode 是 Memory-bound？（高频追问）

**关键概念: 算术强度 (Arithmetic Intensity)** = 计算量 / 内存访问字节数

```
Decode 每步:
  - 计算量: 一次 GEMV (矩阵×向量)，O(n × d) 次乘加
  - 内存访问: 读取整个 KV Cache O(n × d) + 模型权重 O(d²)
  - 算术强度 ≈ 1~2 FLOPs/Byte → 远低于 GPU 的计算带宽比
  - GPU 大部分时间在等数据从 HBM 搬运到 SM

A100 GPU 参考数据:
  - 算力: 312 TFLOPS (fp16)
  - 显存带宽: 2 TB/s
  - 计算/带宽比: 156 FLOPs/Byte
  - Decode 算术强度 ~2 → GPU 算力利用率仅 ~1.3%！

这就是为什么 Continuous Batching 和量化对 Decode 如此重要:
  - 批处理: 把 GEMV 变成 GEMM，提高算术强度
  - 量化: 减少需要搬运的数据量
```

### 2.3 关键性能指标

```
TTFT (Time To First Token):
  首 Token 延迟，反映 Prefill 速度，决定用户"开始响应"的体感

TPOT (Time Per Output Token) / ITL (Inter-Token Latency):
  每个输出 Token 的耗时，反映 Decode 速度

TPS (Tokens Per Second):
  生成速度 = 1 / TPOT

吞吐量 (Throughput):
  系统每秒处理的总 Token 数 = 并发数 × 单请求 TPS

权衡:
  增大 batch → 吞吐量↑，但单请求 TPOT↑（延迟变差）
  推理服务需要在延迟 SLO 约束下最大化吞吐量
```

---

## 3. 分词器（Tokenizer）

### 3.1 Token 粒度选择

| 方案 | 优点 | 缺点 |
|------|------|------|
| 单词级 | 语义清晰 | OOV 严重、词表巨大 |
| 字符级 | 无 OOV、词表小 | 序列太长、丢失语义 |
| **子词级** | **平衡词表大小与表达能力** | 实现稍复杂 |

### 3.2 BPE 算法

**核心思想**: 反复合并语料中出现频率最高的相邻 Token 对。

```
伪代码:
1. 将语料拆成字符序列，得到初始词表
2. While |词表| < 目标大小:
   a. 统计所有相邻 Token 对的频率
   b. 找到频率最高的对 (a*, b*)
   c. 合并为新 Token: c = a* + b*，加入词表
   d. 在语料中应用合并
3. 推理时按训练学到的合并顺序对新文本应用合并
```

**手动演算**:

```
语料: "low low low" (×5) + "lower lower" (×3)

初始: [l o w _] ×5,  [l o w e r _] ×3

第1轮: (l,o) 频率 8 最高 → 合并为 "lo"
       [lo w _] ×5,  [lo w e r _] ×3

第2轮: (lo,w) 频率 8 最高 → 合并为 "low"
       [low _] ×5,  [low e r _] ×3

第3轮: (low,_) 频率 5 → 合并为 "low_"
... 继续迭代 ...
```

### 3.3 BPE vs WordPiece vs Unigram（对比题）

| 算法 | 策略 | 使用模型 |
|------|------|---------|
| **BPE** | 贪心合并最高频对 | GPT-2, LLaMA, Qwen |
| **WordPiece** | 合并使语料似然增益最大的对 | BERT |
| **Unigram** | 从大词表逐步删除低概率 Token | T5 |
| **SentencePiece** | BPE/Unigram + 语言无关预处理 | LLaMA 原版 |

> BPE 流行的原因：实现简单、效果接近 WordPiece、训练快、无需概率模型。

### 3.4 词表大小权衡（高频追问）

```
词表小 (如 8K):
  ✅ Embedding/LM Head 参数少
  ❌ 序列长 → Prefill 慢、KV Cache 大、Decode 步数多

词表大 (如 150K):
  ✅ 序列短 → 推理快、KV Cache 小
  ❌ Embedding/LM Head 参数多（vocab × hidden_dim）
  ❌ 长尾 Token 训练不充分

真实数据:
  GPT-2: 50,257 | LLaMA-2: 32,000 | Qwen: 151,936

追问: 为什么中文模型词表更大？
  中文常用汉字数千个，小词表会把一个汉字拆成多个字节 Token，
  导致序列显著变长。大词表让常用汉字/词成为单个 Token。

追问: 词表大小如何影响显存？
  Embedding 参数 = vocab_size × hidden_dim
  LM Head 参数 = hidden_dim × vocab_size（常与 Embedding 共享权重）
  32K × 4096 = 131M 参数 ≈ 262MB (fp16)
```

### 3.5 字节级 BPE（进阶考点）

```
标准 BPE: 在字符级操作，需为每个 Unicode 字符建 Token
字节级 BPE (GPT-2): 先把文本转为 UTF-8 字节序列，在字节级做 BPE

优点:
  - 基础词表固定 256 个字节，能表示任意 Unicode
  - 无需维护庞大的字符表

代价:
  - 中文一个字 = 3 字节 → 可能拆成 1-3 个 Token
  - 序列比字符级 BPE 可能更长
```

---

## 4. 代码实现对照

```python
from self_vllm.tokenizer import BPETokenizer

# 训练：学习合并规则（对应 3.2 节算法）
tokenizer = BPETokenizer()
corpus = ["hello world", "hello self vllm", "world of llm"]
tokenizer.train(corpus, vocab_size=50)

# 查看学到的合并规则（按优先级排序）
for i, (a, b) in enumerate(tokenizer.get_merges()[:5]):
    print(f"{i}: '{a}' + '{b}' → '{a}{b}'")

# 编码与解码
ids = tokenizer.encode("hello world")       # [24, 29]
tokens = tokenizer.encode_with_tokens("hello world")  # ['hello_', 'world_']
text = tokenizer.decode(ids)                # "hello world"
```

代码细节见 `self_vllm/tokenizer/tokenizer.py`，关键实现：
- `train()`: 对应 BPE 训练算法（统计频率 → 合并 → 迭代）
- `_apply_bpe()`: 推理时按优先级应用合并规则
- `_pre_tokenize()`: 用 `_` 标记词边界，防止跨词合并

---

## 5. 面试高频问题 Q&A

### Q1: LLM 推理为什么分 Prefill 和 Decode 两个阶段？

```
A: 因为两个阶段的计算模式完全不同：

Prefill 处理 n 个输入 Token，是 O(n²) 的大矩阵运算，
计算密集，GPU 算力是瓶颈；

Decode 每步只处理 1 个 Token，主要是读取 KV Cache 和
模型权重，内存带宽是瓶颈。

分离这两个阶段才能针对性优化：
- Prefill: FlashAttention 减少中间结果读写
- Decode: 批处理提高算术强度、量化减少数据搬运

（详细分析见第 2.2 节）
```

### Q2: 生成 100 个 Token，不用 KV Cache 要多算多少？

```
A: 不用 KV Cache，生成第 k 个 Token 需要重新计算
前 k-1 个 Token 的 K,V。

设输入 n=512，生成 m=100:
  不用 Cache: Attention 计算 ≈ Σ(512+k) for k=1..100
            ≈ 512×100 + 5050 = 56,250 个 token 的 K,V 计算
  用 Cache:  每步只算 1 个新 Token 的 K,V → 100 次

计算量减少约 500 倍（n 越大收益越大）。
代价是 KV Cache 占用显存（定量计算见 Tutorial 03）。
```

### Q3: BPE 能解决 OOV 问题吗？

```
A: 本质上可以。BPE 词表包含所有基础字符（或字节），
任何文本最终都能被拆到字符/字节级别，不存在"完全无法
表示"的输入。

但代价是：罕见词被拆成很多小 Token → 序列变长 →
推理变慢，且模型对这些罕见组合的理解能力弱。
```

### Q4: Top-p 相比 Top-k 的优势是什么？

```
A: Top-k 的候选数量固定，不能适应分布形状：
  - 模型很确定时（分布尖锐），k=50 会引入大量低质量候选
  - 模型不确定时（分布平坦），k=50 可能漏掉合理候选

Top-p 按累计概率动态圈定候选：
  - 分布尖锐 → 候选自动变少（可能只有 2-3 个）
  - 分布平坦 → 候选自动变多
  更自适应，是目前主流 LLM 的默认采样方式。
```

### Q5: 如何估算一次推理的耗时？

```
A: 分阶段估算：

Prefill 耗时 ≈ 2 × 模型参数量 × 输入 Token 数 / GPU 算力
  例: 7B 模型, 512 tokens, A100 (312 TFLOPS fp16):
      2 × 7e9 × 512 / 312e12 ≈ 23ms（理论下界，实际有开销）

Decode 耗时/Token ≈ 模型权重字节数 / 显存带宽
  例: 7B 模型 fp16 = 14GB, A100 带宽 2TB/s:
      14GB / 2TB/s ≈ 7ms/token → 理论上限 ~140 TPS

注意: Decode 的理论上界由"搬运一遍模型权重"决定，
这就是为什么量化（减少权重字节数）能近似线性加速 Decode。
```

---

## 6. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| 推理 = Tokenize + Prefill + Decode 循环 + Detokenize | 先读题，再逐字答题 |
| Prefill 是 Compute-bound，Decode 是 Memory-bound | 一个拼算力，一个拼带宽 |
| KV Cache 用显存换计算 | 草稿纸避免重复计算 |
| 自回归必须串行 | 条件概率链式分解的必然结果 |
| BPE = 贪心合并高频字符对 | 数据压缩思想 |
| 词表大小是序列长度与参数量的权衡 | 大词表短序列，小词表省参数 |

## 下一篇

[Tutorial 02: Attention 与 FlashAttention 篇](02_attention_and_flashattention.md) —— Attention 计算细节与 FlashAttention 优化原理
