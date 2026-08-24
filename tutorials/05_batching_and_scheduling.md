# Tutorial 05: Continuous Batching 与调度篇

> **面试主题**: Static vs Continuous Batching、迭代级调度、请求生命周期、抢占策略  
> **配套代码**: `self_vllm/batch/continuous_batcher.py`, `self_vllm/core/scheduler.py` (待实现)  
> **预计阅读**: 35 分钟  
> **面试频率**: ⭐⭐⭐⭐⭐（必问）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| Static Batching 的问题 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| Continuous Batching 原理 | ⭐⭐⭐⭐⭐ | 第 2 节 |
| 请求生命周期状态机 | ⭐⭐⭐⭐ | 第 3 节 |
| 调度策略与抢占 | ⭐⭐⭐⭐ | 第 4 节 |
| Chunked Prefill | ⭐⭐⭐ | 第 5 节 |

---

## 1. Static Batching 的问题

### 1.1 工作方式

```
Static Batching: 凑齐一批请求，一起处理，全部完成后才能处理下一批

时间步:   1    2    3    4    5    6    7    8
请求A:   [P]  [D]  [D]  [D]  [D]  [D]  [D]  [D]   ← 8 步
请求B:   [P]  [D]  [D]  [完] [空] [空] [空] [空]   ← 3 步完成
请求C:   [P]  [D]  [D]  [D]  [D]  [完] [空] [空]   ← 5 步完成
                                        ↑
                          B 和 C 完成后 GPU 空转，
                          等待 A 完成，浪费大量算力

整批必须等最慢的请求 → 木桶效应
```

### 1.2 效率定量分析

```
上例中 GPU 有效利用率:
  总槽位 = 3 请求 × 8 步 = 24
  有效槽位 = 8 + 3 + 5 = 16
  利用率 = 16/24 = 66.7%

实际生产中长尾更严重（请求长度差异大），
Static Batching 利用率常只有 30%~50%
```

### 1.3 其他问题

```
1. 高延迟: 新请求必须等当前批结束才能加入
2. 内存浪费: 必须为每个请求预留 max_len 显存
3. 头阻塞: 一个超长请求拖慢整批
```

---

## 2. Continuous Batching 原理

### 2.1 核心思想（一句话）

```
在迭代级（每生成一个 Token）调度：
请求完成立即移出，新请求随时插入，batch 组成动态变化。
```

### 2.2 对比演示

```
Continuous Batching 下的调度:

时间步:   1    2    3    4    5    6    7    8
请求A:   [P]  [D]  [D]  [D]  [D]  [D]  [D]  [D]
请求B:   [P]  [D]  [D]  [完]
请求D:                   [P]  [D]  [D]  [D]  [完]   ← B完成后立即插入
请求C:   [P]  [D]  [D]  [D]  [D]  [完]
请求E:                              [P]  [D]  [D]    ← C完成后立即插入

GPU 利用率: 接近 100%，无空转
新请求延迟: 下一个迭代步就能开始，不用等整批
```

### 2.3 实现机制

```
每个迭代步 (iteration) 的流程:

1. 调度器 (Scheduler) 决策:
   - 检查运行中的请求: 是否有完成的？→ 移出，释放资源
   - 检查等待队列: 内存够吗？→ 移入新请求
   - 决定本步参与的请求集合 (batch)

2. 组装 batch:
   - Prefill 请求: 带上完整 prompt
   - Decode 请求: 只带上最新一个 Token

3. 模型前向传播:
   - 一次 forward 处理 batch 中所有请求

4. 采样:
   - 对每个请求的输出 logits 采样

5. 更新状态:
   - 追加新 Token，检查完成条件
   - 回到步骤 1

关键: 这个循环每一步都可以改变 batch 组成
```

### 2.4 吞吐量提升定量分析

```
相比 Static Batching:
  Orca 论文 (Continuous Batching 鼻祖): 吞吐量提升 2.3×
  vLLM 结合 PagedAttention: 综合提升 2-4× 甚至更高

提升来源:
  - 消除 GPU 空转（主要来源）
  - 新请求更快开始 → 平均延迟降低
  - 配合 PagedAttention 的内存效率 → batch 可以更大
```

---

## 3. 请求生命周期状态机

```
                ┌─────────────┐
                │   WAITING   │  请求在队列中等待调度
                └──────┬──────┘
                       │ 调度器选中（内存足够）
                       ▼
                ┌─────────────┐
                │   RUNNING   │  正在生成 Token
                └──────┬──────┘
                       │
              ┌────────┼────────┐
              ▼        ▼        ▼
        生成<eos>   达到max_len  内存不足
              │        │        │
              ▼        ▼        ▼
        ┌──────────┐      ┌─────────────┐
        │ FINISHED │      │ PREEMPTED   │ (被抢占，等待恢复)
        └──────────┘      └─────────────┘

Sequence 核心字段:
  - token_ids: 已生成的 Token 序列
  - block_table: 物理块映射
  - num_tokens: 当前长度
  - sampling_params: temperature, top_p, max_tokens 等
```

---

## 4. 调度策略与抢占

### 4.1 调度器的双重职责

```
1. 准入控制 (Admission): 等待队列 → 运行队列
   - 条件: 有足够空闲 Block 容纳新请求
   - 策略: FCFS (先来先服务) 是 vLLM 默认

2. 资源管理: 运行请求的块分配与回收
   - 运行请求需要新块时分配
   - 块不足时的应对（见抢占）
```

### 4.2 抢占 (Preemption)

```
当运行请求需要新 Block 但池已空时，调度器必须抢占：

策略 1: SWAP
  被抢占请求的 KV 块换出到 CPU 内存
  恢复时换回 GPU
  代价: PCIe 传输延迟，但保留计算结果

策略 2: RECOMPUTE
  直接丢弃被抢占请求的 KV Cache
  恢复时重新 Prefill
  代价: 重复计算，但省去传输
  适用: 已生成 Token 少时（重算成本低）

vLLM 根据已生成 Token 数选择:
  Token 少 → recompute；Token 多 → swap
```

### 4.3 调度策略对比

| 策略 | 说明 | 优点 | 缺点 |
|------|------|------|------|
| FCFS | 先来先服务 | 公平简单 | 不区分优先级 |
| 优先级 | VIP 请求优先 | 服务保障 | 低优先级可能饿死 |
| 短作业优先 | 预估长度短的优先 | 平均延迟低 | 长请求饥饿，长度难预估 |
| 公平轮转 | 每请求轮流推进 | 公平 | 吞吐量损失 |

**面试要点**: vLLM 默认 FCFS + 优先级参数可配置。

### 4.4 max_num_seqs 与 max_num_batched_tokens

```
两个关键容量参数:

max_num_seqs: 同时运行的最大请求数
  - 限制 batch 中请求数量

max_num_batched_tokens: 单步处理的最大 Token 总数
  - 限制一步的计算量
  - Prefill 大请求会占满这个预算
  - 防止单个大 Prefill 饿死 Decode

调度器每步: 在两个约束内尽量多调度请求
```

---

## 5. Chunked Prefill（进阶考点）

### 5.1 问题：大 Prefill 阻塞 Decode

```
场景: batch 中有一个 8000 Token 的 Prefill 请求

不分块:
  这一步要算 8000² 的 Attention → 耗时几百毫秒
  期间所有 Decode 请求被阻塞 → 它们的 TPOT 飙升
  → 用户感受到明显卡顿

原因: Prefill (compute-bound) 和 Decode (memory-bound)
     混在同一步，互相干扰
```

### 5.2 Chunked Prefill 解决方案

```
把大 Prefill 切成小块 (如 512 tokens/块)，分多步完成：

时间步1: Prefill 请求的前 512 tokens + 正常 Decode batch
时间步2: Prefill 请求的 512-1024 tokens + 正常 Decode batch
...
每步 Prefill 计算量被限制 → Decode 延迟保持稳定

效果:
  - Decode 请求的 TPOT 更平稳（无长尾抖动）
  - Prefill 总耗时略增（分多次），但用户体验更好
  - Prefill 和 Decode 混合调度成为可能
```

### 5.3 面试回答模板

```
Q: 什么是 Chunked Prefill？为什么需要？

A: 把长 Prefill 拆成固定大小的 chunk 分多步处理，
而不是一个迭代步内完成整个 Prefill。

动机: 大 Prefill 是 compute-bound 的大计算，
会阻塞同 batch 中的 Decode 请求，造成延迟抖动。

分块后每步的 Prefill 计算量受限，
Decode 请求能持续得到处理，TPOT 更平稳。
代价是长请求的 TTFT 略有增加，
但系统整体的尾延迟显著改善。
```

---

## 6. 代码实现对照

```python
# self_vllm/core/scheduler.py (待实现) 的核心逻辑

class Scheduler:
    def __init__(self, block_manager):
        self.waiting_queue: Deque[Request] = deque()
        self.running_queue: List[Request] = []
        self.block_manager = block_manager
    
    def schedule(self) -> List[Request]:
        """每个迭代步调用一次，返回本步的 batch"""
        # 1. 移出已完成请求，释放资源
        self._remove_finished()
        
        # 2. 尝试从等待队列准入新请求
        for req in list(self.waiting_queue):
            if self.block_manager.can_allocate(req.prompt_len):
                self.block_manager.allocate(req)
                self.running_queue.append(req)
                self.waiting_queue.remove(req)
            else:
                break  # FCFS: 前面的都进不了，后面的也别试
        
        # 3. 检查运行请求内存是否够，不够则抢占
        self._handle_preemption()
        
        return self.running_queue

# self_vllm/core/engine.py 的主循环
class Engine:
    def step(self):
        batch = self.scheduler.schedule()
        outputs = self.model.forward(batch)      # 一次 forward
        new_tokens = self.sampler.sample(outputs) # 采样
        for req, token in zip(batch, new_tokens):
            req.append(token)
            if req.is_finished():
                req.finish()  # 释放资源，移出 batch
```

---

## 7. 面试高频问题 Q&A

### Q1: Static Batching 和 Continuous Batching 的区别？

```
A: 
Static: 凑一批请求一起处理，全部完成才能处理下一批。
  短请求完成后 GPU 空转等长请求，利用率低。

Continuous: 每个迭代步（每个 Token）动态调度。
  请求完成立即移出释放资源，新请求随时插入。
  GPU 利用率接近 100%，吞吐量提升 2-4 倍。

关键差异: 调度粒度。Static 是请求级（批级），
Continuous 是迭代级（Token 级）。
```

### Q2: Continuous Batching 如何处理新请求和 Prefill？

```
A: 新请求进入等待队列。调度器在每个迭代步检查：

1. 是否有空闲 Block 容纳新请求的 Prefill
2. max_num_batched_tokens 预算是否允许这个 Prefill

允许 → 新请求加入 batch，这一步做它的 Prefill
不允许 → 继续等待

配合 Chunked Prefill，大请求分多步 Prefill，
不阻塞正在 Decode 的请求。
```

### Q3: 内存不够时调度器怎么办？

```
A: 触发抢占 (Preemption)，选择优先级最低的请求：

方式一 SWAP: 把 KV Cache 块换出到 CPU 内存，
  保留计算结果，恢复时换回。适合已生成较多 Token。

方式二 RECOMPUTE: 直接丢弃 KV Cache，
  恢复时重新 Prefill。适合刚生成几个 Token。

vLLM 根据已生成 Token 数自动选择。
有 Block 空出后，被抢占请求重新调度。
```

### Q4: 为什么 Decode 是 memory-bound 而批处理能提升吞吐？

```
A: 单请求 Decode 每步是 GEMV（矩阵×向量），
算术强度低，GPU 算力闲置，瓶颈在读权重和 KV Cache。

批处理把多个请求的 Decode 合并成 GEMM（矩阵×矩阵）：
  - 读一遍权重可以服务多个请求 → 摊销权重读取成本
  - 算术强度提升 → GPU 算力利用率提升
  - 吞吐量随 batch 增大近似线性提升（直到算力饱和）

这就是为什么 Continuous Batching 尽量维持大 batch。
```

### Q5: max_num_batched_tokens 是干什么的？

```
A: 限制单个迭代步处理的最大 Token 总数。

作用:
  1. 控制单步计算量上界，保证延迟稳定
  2. 防止大 Prefill 挤占所有资源
  3. 配合 Chunked Prefill 切分大请求

调度器在准入新请求时检查: 本步已计划的 Token 数
+ 新请求 Token 数是否超限，超限则新请求排队等待。
```

---

## 8. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| Static Batching 有木桶效应 | 等最慢的请求，GPU 空转 |
| Continuous Batching 迭代级调度 | 完成即移出，新请求随时插入 |
| 状态机: WAITING→RUNNING→FINISHED | 抢占时进入 PREEMPTED |
| 抢占: SWAP 或 RECOMPUTE | 按已生成 Token 数选择 |
| Chunked Prefill 防止大 Prefill 阻塞 Decode | 分块处理，延迟平稳 |

## 下一篇

[Tutorial 06: 模型量化篇](06_quantization.md) —— INT8/INT4、GPTQ/AWQ 与 KV Cache 量化
