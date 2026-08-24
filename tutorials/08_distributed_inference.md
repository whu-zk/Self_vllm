# Tutorial 08: 分布式推理篇

> **面试主题**: Tensor Parallel、Pipeline Parallel、模型切分策略、多机推理  
> **预计阅读**: 35 分钟  
> **面试频率**: ⭐⭐⭐⭐（大模型部署必问）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| 为什么需要分布式推理 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| Tensor Parallel 原理 | ⭐⭐⭐⭐⭐ | 第 2 节 |
| Pipeline Parallel 原理 | ⭐⭐⭐⭐⭐ | 第 3 节 |
| TP vs PP 的选择 | ⭐⭐⭐⭐⭐ | 第 4 节 |
| 通信开销分析 | ⭐⭐⭐⭐ | 第 5 节 |

---

## 1. 为什么需要分布式推理

### 1.1 单卡放不下大模型

```
LLaMA-70B (fp16):
  模型权重: 70B × 2B = 140 GB
  A100-80GB 单卡显存: 80 GB
  → 单卡装不下，必须多卡

即使 INT4 量化 (35GB) 能装下，
还需要显存放 KV Cache 和激活值 → 仍需多卡跑大并发
```

### 1.2 两种主流并行方式

```
Tensor Parallel (TP) 张量并行:
  把单个层的权重矩阵切分到多卡
  每张卡算一部分，通信合并结果
  → 层内并行

Pipeline Parallel (PP) 流水线并行:
  把不同的层分配到不同卡
  数据像流水线一样流过各卡
  → 层间并行

实践: 通常 TP 用于卡内（高速互联），PP 用于机间
```

---

## 2. Tensor Parallel (TP) 详解

### 2.1 核心思想：切分权重矩阵

```
一个线性层: Y = X × W
  X: [batch, in_dim]
  W: [in_dim, out_dim]

按列切分 W (TP=2):
  W = [W₁ | W₂]
  GPU0 持有 W₁，计算 Y₁ = X × W₁
  GPU1 持有 W₂，计算 Y₂ = X × W₂
  
  结果: Y = [Y₁ | Y₂]，每卡得到输出的一部分
```

### 2.2 Attention 层的 TP（按头切分）

```
多头 Attention 天然适合 TP:
  32 个头, TP=4 → 每卡算 8 个头
  
  GPU0: 头 0-7 的 Q,K,V + Attention 计算
  GPU1: 头 8-15
  GPU2: 头 16-23
  GPU3: 头 24-31
  
  每卡独立计算自己那部分头，无需通信（Attention 部分）
  最后输出投影需要 AllReduce 合并
```

### 2.3 MLP 层的 TP（Megatron 切分法）

```
FFN: Y = GeLU(X × W₁) × W₂

W₁ 按列切分，W₂ 按行切分:
  GPU0: W₁ 的左半 → GeLU → W₂ 的上半
  GPU1: W₁ 的右半 → GeLU → W₂ 的下半

巧妙设计: GeLU 前后的切分方式配合，
只需要在 W₂ 输出后做一次 AllReduce
（每层 MLP 一次 AllReduce）
```

### 2.4 TP 的通信开销

```
每个 Transformer 层需要:
  Attention: 2 次 AllReduce（QKV 输入 + 输出投影）
  MLP: 2 次 AllReduce
  → 每层约 4 次 AllReduce

AllReduce 通信量与 hidden_dim 相关，
TP=8 时每层通信频繁 → 必须用高速互联 (NVLink)

这就是为什么 TP 通常在单机内（NVLink 600GB/s），
跨机（网络 ~50GB/s）用 TP 会严重拖慢
```

---

## 3. Pipeline Parallel (PP) 详解

### 3.1 核心思想：按层切分

```
80 层模型, PP=4:
  GPU0: 层 0-19
  GPU1: 层 20-39
  GPU2: 层 40-59
  GPU3: 层 60-79

数据流: 输入 → GPU0 → GPU1 → GPU2 → GPU3 → 输出
每个卡只需要存自己那部分层 → 显存 / 4
```

### 3.2 流水线气泡 (Bubble) 问题

```
朴素 PP: 一个请求串行流过所有卡

时间:  1    2    3    4    5    6    7    8
GPU0: [b1] [b2] [b3] ...
GPU1:      [b1] [b2] [b3] ...
GPU2:           [b1] [b2] ...
GPU3:                [b1] ...

问题: GPU3 在前期大量空闲（等前面的卡）
     → 流水线气泡，利用率低

缓解: micro-batch
  把一个 batch 切成多个 micro-batch 交错流动
  减少气泡，但推理场景 batch 常不大 → 气泡仍明显
```

### 3.3 PP 的通信开销

```
PP 只需在相邻卡的层边界传递激活值:
  通信量 = micro_batch × seq_len × hidden_dim
  每层边界 1 次点对点通信

比 TP 的 AllReduce 频率低得多 → 适合跨机（带宽低）
```

---

## 4. TP vs PP 如何选择（高频对比题）

| 维度 | Tensor Parallel | Pipeline Parallel |
|------|----------------|-------------------|
| 切分方式 | 层内切权重矩阵 | 层间切 |
| 通信频率 | 高（每层多次 AllReduce） | 低（层边界点对点） |
| 通信带宽要求 | 高（需 NVLink） | 低（跨机可用） |
| 延迟 | 低（无气泡） | 有流水线气泡 |
| 实现复杂度 | 高（改 kernel） | 较低 |
| 适用 | 单机内 | 跨机 |

**面试标准回答**:

```
典型部署组合（如 vLLM 跑 70B）:

单机 8 卡: TP=8
  用 NVLink 高速互联，TP 通信开销可接受，延迟最低

多机（如 2 机 16 卡）: TP=8 × PP=2
  机内 TP=8（NVLink），机间 PP=2（网络）
  避免跨机做 TP 的高频通信

原则: 高频通信放高速链路（TP 在机内），
     低频通信可跨机（PP 在机间）。
```

---

## 5. 其他并行与优化

### 5.1 Expert Parallel (EP)

```
MoE 模型（如 Mixtral）特有:
  每个 Token 只激活部分 Expert
  不同 Expert 放不同卡 → Expert Parallel
  需要 All-to-All 通信路由 Token 到对应 Expert
```

### 5.2 量化与分布式的组合

```
量化 + TP 组合:
  70B INT4 = 35GB → 单卡能装下
  但 KV Cache 仍需多卡 → 仍可能用 TP=2

分布式 + 量化 决策树:
  模型太大装不下 → 必须分布式
  模型装得下但要大并发 → 量化 or 分布式
  成本敏感 → 优先量化（省卡）
```

### 5.3 推理框架的分布式支持

```
vLLM:
  - TP: --tensor-parallel-size 8
  - PP: --pipeline-parallel-size 2
  - 基于 NCCL 通信

TensorRT-LLM、SGLang 也支持类似配置
实际部署: 先看模型大小和卡数，再定 TP/PP 组合
```

---

## 6. 面试高频问题 Q&A

### Q1: Tensor Parallel 和 Pipeline Parallel 的区别？

```
A: 
TP (张量并行): 把单层的权重矩阵切到多卡，
  每卡算一部分再通信合并。层内并行，
  通信频繁（每层多次 AllReduce），需要高速互联。

PP (流水线并行): 把不同层分到不同卡，
  数据流过各卡。层间并行，
  通信少（层边界点对点），但有流水线气泡。

选择: TP 用于机内（NVLink），PP 用于跨机（网络）。
```

### Q2: TP 为什么必须用 NVLink 这类高速互联？

```
A: TP 每个 Transformer 层需要约 4 次 AllReduce
（Attention 和 MLP 各 2 次），通信非常频繁。

AllReduce 的延迟直接叠加到每层计算上：
  跨机网络（~50GB/s）下，通信时间会远超计算时间
  → 严重拖慢推理

NVLink（~600GB/s）带宽是网络的 10 倍+，
能把 AllReduce 开销压到可接受范围。
所以 TP 度数通常不超过单机卡数（8）。
```

### Q3: 70B 模型在 2 台 8 卡机器上怎么部署？

```
A: 推荐 TP=8, PP=2:

每台机器内部: TP=8，利用 NVLink 高速通信
机器之间: PP=2，低频的层边界通信走网络

流程:
  机器A (TP=8): 层 0-39
  机器B (TP=8): 层 40-79
  请求在机器A 算完前 40 层，传给机器B 算后 40 层

避免: TP=16 跨机（高频 AllReduce 走网络，极慢）
```

### Q4: Pipeline Parallel 的气泡问题如何缓解？

```
A: 气泡来自数据串行流过各阶段，前面的卡算时
后面的卡空闲。

缓解方法:
  1. micro-batch: 把请求批切小交错注入流水线，
     让各阶段同时处理不同 micro-batch
  2. 但推理场景 batch 常受显存/延迟限制，
     micro-batch 数量不多 → 气泡仍明显

这也是为什么推理更偏好 TP（无气泡），
只在跨机不得不用 PP。
```

### Q5: KV Cache 在 TP 下怎么分布？

```
A: TP 按注意力头切分，每卡持有部分头的 KV Cache：

TP=4, 32 个 KV 头:
  GPU0: 头 0-7 的 KV Cache
  GPU1: 头 8-15
  GPU2: 头 16-23
  GPU3: 头 24-31

好处: 每卡 KV Cache 负担 / 4，
     能服务更长序列或更多并发。
PagedAttention 在每卡上独立管理自己那部分块。
```

---

## 7. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| 单卡装不下大模型 → 必须分布式 | 70B fp16=140GB > 80GB 显存 |
| TP 切层内权重，通信频繁需 NVLink | 层内并行，机内用 |
| PP 切层间，通信少但有气泡 | 层间并行，跨机用 |
| 组合策略: 机内 TP + 机间 PP | TP=8×PP=2 是 2机典型配置 |
| TP 下 KV Cache 按头分布 | 每卡负担 / TP度数 |

## 下一篇

[Tutorial 09: 高频面试题集](09_interview_question_bank.md) —— 100+ 高频题汇总与回答要点
