# Tutorial 04: PagedAttention 篇 —— 操作系统思想管理 KV Cache

> **面试主题**: PagedAttention 原理、Block 管理、虚拟内存类比、Copy-on-Write  
> **配套代码**: `self_vllm/memory/paged_attention.py`, `self_vllm/memory/block_manager.py` (待实现)  
> **预计阅读**: 35 分钟  
> **面试频率**: ⭐⭐⭐⭐⭐（vLLM 核心，必问）

---

## 本篇面试考点速览

| 考点 | 频率 | 本篇章节 |
|------|------|---------|
| PagedAttention 解决什么问题 | ⭐⭐⭐⭐⭐ | 第 1 节 |
| 与操作系统虚拟内存的类比 | ⭐⭐⭐⭐⭐ | 第 2 节 |
| Block Table 如何工作 | ⭐⭐⭐⭐⭐ | 第 3 节 |
| Copy-on-Write 与共享 | ⭐⭐⭐⭐ | 第 4 节 |
| PagedAttention 的性能收益 | ⭐⭐⭐⭐ | 第 5 节 |

---

## 1. PagedAttention 解决什么问题

### 1.1 传统 KV Cache 管理的三大痛点（回顾）

```
痛点 1: 内部碎片（预分配浪费）
  为每个请求预分配 max_seq_len，实际用不满
  vLLM 论文实测: 浪费 60%~80%

痛点 2: 外部碎片（不连续空闲）
  请求结束后释放的空间不连续，无法给新长请求

痛点 3: 无法共享
  多个请求的公共前缀（System Prompt）各存一份
```

### 1.2 PagedAttention 的核心思想（一句话）

```
把 KV Cache 切成固定大小的 Block，像操作系统管理
虚拟内存页一样，按需分配、非连续存储、用页表映射。
```

---

## 2. 与操作系统虚拟内存的类比（面试必讲）

这是 PagedAttention 最精妙的设计，面试官最爱听这个类比：

| 操作系统概念 | PagedAttention 对应 | 说明 |
|-------------|---------------------|------|
| 物理内存 | GPU 显存中的 KV Block 池 | 实际的存储空间 |
| 虚拟内存 | 请求的逻辑 KV 空间 | 请求"以为"自己有连续空间 |
| 页 (Page) | KV Block | 固定大小的存储单元 |
| 页表 (Page Table) | Block Table | 逻辑块 → 物理块的映射 |
| 按需分页 (Demand Paging) | 按需分配 Block | 生成时才分配新块 |
| 缺页中断 | Block 不足时申请新块 | 触发新 Block 分配 |
| 写时复制 (CoW) | 共享前缀的 CoW | 并行采样/Beam Search 共享 |
| 内存碎片 | 几乎消除 | 只有最后一个块有内部碎片 |

### 2.1 为什么这个类比成立？

```
操作系统面临的问题:
  每个进程需要连续的大内存 → 物理内存碎片化 → 无法满足

解决: 虚拟内存 + 分页
  进程看到连续的虚拟地址 → 页表映射到分散的物理页

PagedAttention 面临的问题:
  每个请求需要连续增长的 KV Cache → 显存碎片化 → 浪费

解决: 逻辑 KV 空间 + 分块
  请求看到连续的逻辑 Token 位置 → Block Table 映射到分散的物理 Block
```

---

## 3. Block 与 Block Table 详解

### 3.1 Block 的结构

```
每个 Block 存储固定数量 Token 的 K,V 向量:

Block 大小 = block_size 个 Token 的 KV
  例如 block_size=16:
    K: [16 × N_kv_heads × d_head]
    V: [16 × N_kv_heads × d_head]

物理 KV Cache = 一个大张量，划分成 num_blocks 个 Block:
  shape: [2, num_blocks, block_size, N_kv_heads, d_head]
         ↑ K/V        ↑ 块编号      ↑ 块内位置
```

### 3.2 Block Table（页表）

```
每个请求维护一个 Block Table: 逻辑块号 → 物理块号

请求 A (已生成 40 个 Token, block_size=16):
  逻辑视图: Token 0~39 → 逻辑块 [0, 1, 2]  (块2只用了8个位置)
  Block Table:
    逻辑块 0 → 物理块 7
    逻辑块 1 → 物理块 2
    逻辑块 2 → 物理块 15   ← 非连续！没关系

请求 B (已生成 20 个 Token):
  逻辑块 0 → 物理块 3
  逻辑块 1 → 物理块 9

物理显存布局（Block 池）:
  [blk0][blk1][blk2=B块1][blk3=B块0][blk4]...[blk7=A块0]...
  完全分散，但通过 Block Table 正确映射
```

### 3.3 Attention 计算时如何用 Block Table

```
PagedAttention Kernel 的工作流程（Decode 阶段）:

输入: Q_new (1×d), 请求的 Block Table, 序列长度

① 遍历 Block Table 中的每个物理块
② 从物理块中读取该请求的 K,V（跳过超出序列长度的部分）
③ 计算 Q_new 与这些 K 的 Attention
④ 用 Attention 权重加权 V
⑤ 累加所有块的结果

关键: Kernel 通过 Block Table 间接寻址，
     不需要 KV 物理连续
```

### 3.4 按需分配（Demand Paging）

```
生成过程中，Token 数增长：

初始 (Prefill 后 40 tokens): 分配 3 个块 [0,1,2]
生成第 48 个 token: 块 2 满了！
  → 调度器向 Block Manager 申请新块
  → 分配物理块 22，Block Table 更新: 逻辑块3 → 物理块22
生成继续...

请求结束:
  → 释放该请求所有物理块回空闲池
  → 立即可被其他请求复用（无碎片！）
```

---

## 4. Copy-on-Write 与前缀共享

### 4.1 场景：并行采样 (Parallel Sampling)

```
用户要求生成 3 个候选回答（n=3）:
  3 个序列共享完全相同的 Prompt → Prompt 的 KV Cache 相同

不用 CoW: Prompt 的 KV 存 3 份 → 浪费
用 CoW:   Prompt 的 KV 只存 1 份，3 个序列共享引用
```

### 4.2 CoW 工作流程

```
初始: 3 个序列的 Block Table 都指向同一组物理块
      每个物理块维护引用计数 ref_count=3

  序列1 Block Table: [块7, 块2]  ─┐
  序列2 Block Table: [块7, 块2]  ─┼─→ 物理块7(ref=3), 物理块2(ref=3)
  序列3 Block Table: [块7, 块2]  ─┘

当序列1 要写入新 Token 到共享块时:
  ① 发现块 ref_count > 1
  ② 复制该块到新物理块 (Copy)
  ③ 序列1 的 Block Table 指向新块，ref_count 调整
  ④ 在新块上写入 (Write)

结果: 只有需要修改的块被复制，共享部分零开销
```

### 4.3 Beam Search 中的应用

```
Beam Search 的多个候选经常共享前缀，中途分叉：

       [共享前缀 KV]
        /     |     \
   beam1   beam2   beam3   ← 分叉后各自 CoW

PagedAttention 让 Beam Search 的内存开销从
O(beam_width × seq_len) 降到接近 O(seq_len + 分叉增量)
```

---

## 5. 性能收益定量分析

### 5.1 吞吐量提升（vLLM 论文数据）

```
相比 FasterTransformer / Orca:
  LLaMA-13B: 吞吐量提升 2~4 倍
  并行采样场景: 提升可达 22 倍（CoW 共享生效）
  Beam Search: 提升 20 倍

提升来源:
  1. 内存浪费从 60-80% 降到 <4%（只有最后一块的内部碎片）
     → 同样显存能跑更大 batch → 吞吐量↑
  2. CoW 消除冗余存储
  3. 灵活的块分配/释放 → 调度更自由
```

### 5.2 内存浪费对比

```
传统预分配:
  请求需要 100 tokens，预分配 2048 → 浪费 95%

PagedAttention (block_size=16):
  请求需要 100 tokens → 分配 7 块 = 112 slots
  浪费 = 12/112 ≈ 10.7%
  
  平均浪费 = block_size/2 个 slots / 序列长度
  序列越长，浪费比例越小（<4% 典型值）
```

---

## 6. 代码实现对照

```python
# self_vllm/memory/block_manager.py (待实现) 的核心逻辑

class BlockManager:
    """
    管理物理 Block 池，类比操作系统的物理页帧管理器
    
    核心数据结构:
      free_blocks: List[PhysicalBlock]  空闲块池
      block_tables: Dict[seq_id, List[PhysicalBlock]]  每个请求的页表
    """
    
    def allocate(self, seq_id: str, num_tokens: int):
        """为序列分配足够的 Block（按需分页）"""
        num_blocks_needed = ceil(num_tokens / block_size)
        # 从 free_blocks 取出需要的块，建立 Block Table
        
    def append_token(self, seq_id: str):
        """追加 Token，当前块满时申请新块"""
        # 检查最后一块是否有空位
        # 满了 → allocate 新块 → 更新 Block Table
        
    def free(self, seq_id: str):
        """序列结束，释放所有块回池（引用计数减1）"""
        # ref_count 减到 0 → 块回到 free_blocks
        
    def copy_on_write(self, seq_id: str, block_idx: int):
        """写入共享块前先复制"""
        # 如果 ref_count > 1: 复制块，更新引用
```

---

## 7. 面试高频问题 Q&A

### Q1: PagedAttention 的核心思想是什么？

```
A: 借鉴操作系统虚拟内存的分页思想管理 KV Cache：

1. 把 KV Cache 切成固定大小的 Block（类比内存页）
2. 每个请求用 Block Table 记录逻辑块→物理块映射（类比页表）
3. 物理块可以不连续，按需分配（类比 demand paging）
4. 共享场景用 Copy-on-Write（类比 CoW）

效果: 内存浪费从 60-80% 降到 <4%，吞吐量提升 2-4 倍，
并行采样/Beam Search 场景提升 20 倍+。
```

### Q2: Block Table 是什么？Attention 计算时怎么用？

```
A: Block Table 是每个请求的"页表"，记录逻辑块号到
物理块号的映射。

Attention 计算时，Kernel 遍历 Block Table，
按映射关系从分散的物理块中读取该请求的 K,V，
完成 Attention 计算。物理不连续对计算透明。

类比: CPU 通过页表把虚拟地址翻译成物理地址，
GPU Kernel 通过 Block Table 把逻辑 Token 位置
翻译成物理 Block 位置。
```

### Q3: block_size 怎么选？有什么权衡？

```
A: block_size 是每块存储的 Token 数（vLLM 默认 16）:

太小:
  - Block Table 更长，管理开销大
  - 元数据占比高
  - Kernel 访存模式更碎

太大:
  - 最后一块的内部碎片更大
  - 分配粒度粗，小请求浪费多

实践: 16 是经验平衡点，兼顾碎片率和管理开销。
```

### Q4: PagedAttention 有什么缺点/开销？

```
A: 
1. 间接寻址开销: Kernel 需要查 Block Table，
   比连续访存略慢（但被减少的浪费远远抵消）
2. 实现复杂: 需要自定义 CUDA Kernel
3. 小序列场景收益小: 序列很短时传统方式浪费也不多

但总体是显著正收益，尤其在高并发长序列场景。
```

### Q5: 为什么 PagedAttention 能支持 Prefix Caching？

```
A: Prefix Caching 需要多个请求共享相同前缀的 KV Cache。

PagedAttention 的 Block 机制天然支持:
  - 相同前缀 Token 计算出的 KV 存在相同内容的块中
  - 用 Token 内容哈希标识块
  - 新请求命中 → Block Table 直接引用已有块，引用计数+1
  - 需要修改时 CoW 复制

没有分块机制，共享任意长度的前缀会非常困难。
```

### Q6: 调度器如何与 Block Manager 配合？

```
A: 调度器决定哪些请求运行，但必须检查内存是否够：

调度新请求前:
  查询 Block Manager 是否有足够空闲块
  不够 → 该请求继续等待（或触发抢占）

请求运行中块不够:
  Block Manager 分配新块

内存紧张时抢占 (Preemption):
  swap: 把低优先级请求的块换出到 CPU 内存
  recompute: 直接丢弃，之后重新 Prefill

这就是 vLLM 调度"内存感知"的体现。
```

---

## 8. 本篇小结

| 核心结论 | 一句话记忆 |
|---------|-----------|
| PagedAttention = KV Cache 的虚拟内存 | 分页 + 页表 + 按需分配 |
| Block Table 映射逻辑块→物理块 | 物理不连续对计算透明 |
| 内存浪费 60-80% → <4% | 吞吐 2-4 倍提升的来源 |
| CoW 支持前缀共享 | 并行采样/Beam Search 利器 |
| block_size=16 是经验平衡 | 碎片 vs 管理开销 |

## 下一篇

[Tutorial 05: Continuous Batching 与调度篇](05_batching_and_scheduling.md) —— 迭代级调度让 GPU 不再闲置
