# Tutorial 09: 高频面试题集手册

> **定位**: LLM 推理方向面试高频题速查手册  
> **用法**: 面试前快速过一遍，检验自己能否流利回答每题  
> **建议**: 每题先遮住答案自答，再对照要点查漏补缺

---

## 使用说明

每题标注了重要度：
- ⭐⭐⭐⭐⭐ 必问，必须流利回答
- ⭐⭐⭐⭐ 高频，要掌握
- ⭐⭐⭐ 常见追问，了解即可

回答模板遵循 **"是什么 → 为什么 → 怎么做 → 定量/对比"** 四段式。

---

## 第一部分：基础原理 (Tutorial 01)

### Q1 ⭐⭐⭐⭐⭐ LLM 推理的完整流程？
```
Tokenize → Prefill → Decode 循环 → Detokenize。
Prefill 一次处理所有输入并缓存 KV；
Decode 每步生成一个 Token，读 KV Cache 做 Attention，
采样后追加，直到 <eos>。
```

### Q2 ⭐⭐⭐⭐⭐ Prefill 和 Decode 的区别？
```
Prefill: 处理所有输入 Token，计算密集 (compute-bound)，
  大矩阵乘可并行，瓶颈是算力。
Decode: 每步 1 个新 Token，内存带宽密集 (memory-bound)，
  需读整个 KV Cache 和权重，必须串行，瓶颈是带宽。
优化方向不同：Prefill 用 FlashAttention，Decode 用批处理+量化。
```

### Q3 ⭐⭐⭐⭐⭐ 为什么 Decode 是 memory-bound？
```
Decode 每步是 GEMV（矩阵×向量），算术强度约 1-2 FLOPs/Byte，
远低于 GPU 计算/带宽比（A100 约 156）。
GPU 大部分时间在等权重和 KV Cache 从 HBM 搬来，算力闲置。
→ 批处理提升算术强度、量化减少搬运量是核心优化。
```

### Q4 ⭐⭐⭐⭐ 为什么 LLM 是自回归的？
```
语言生成是条件概率链式分解 P(x1..xn)=∏P(xi|x<i)，
每步依赖之前所有 Token，所以必须串行生成。
这也是推理难并行加速的根本原因（投机解码正是针对这点）。
```

### Q5 ⭐⭐⭐⭐ Temperature/Top-k/Top-p 的区别？
```
Temperature: logits/T，低温更确定、高温更随机，T→0 即贪心。
Top-k: 只保留概率最高的 k 个候选重新采样，k 固定不自适应。
Top-p (Nucleus): 按累计概率 p 动态圈定候选，自适应分布形状，
  是主流默认。实际常组合使用。
```

### Q6 ⭐⭐⭐⭐ BPE 分词算法？
```
贪心合并语料中频率最高的相邻 Token 对，迭代直到词表达标。
推理时按训练学到的合并顺序对新文本应用合并。
本质是数据压缩，能处理 OOV（最终可拆到字符/字节级）。
```

### Q7 ⭐⭐⭐ 词表大小如何权衡？
```
大词表：序列短、推理快、KV Cache 小，但 Embedding/LM Head
参数多、长尾 Token 训练不充分。
小词表：参数少，但序列长、Prefill 慢、Decode 步数多。
中文模型通常用更大词表避免汉字被拆成多个字节 Token。
```

### Q8 ⭐⭐⭐ 如何估算推理耗时？
```
Prefill ≈ 2×参数量×输入Token数 / GPU算力。
Decode 每 Token ≈ 权重字节数 / 显存带宽（memory-bound 下界）。
例：7B fp16=14GB，A100 2TB/s → 理论 ~140 TPS 上限。
```

---

## 第二部分：Attention (Tutorial 02)

### Q9 ⭐⭐⭐⭐⭐ Attention 的计算和内存复杂度？
```
计算 O(n²d)，内存 O(n²)（标准实现要物化 n×n 矩阵）。
长序列下 O(n²) 内存是主要瓶颈，是 FlashAttention 的动机。
```

### Q10 ⭐⭐⭐⭐⭐ 为什么除以 √d_k？
```
q·k 点积的方差随维度 d_k 线性增大，过大的值会让 softmax
进入饱和区、梯度消失。除以 √d_k 把方差归一到 1。
```

### Q11 ⭐⭐⭐⭐⭐ MHA/MQA/GQA 的区别？
```
MHA: Q/K/V 头数相同，每 Q 头独立 KV。KV Cache 最大。
MQA: 所有 Q 头共享 1 组 KV。KV Cache 最小但质量下降明显。
GQA: 每 g 组 Q 头共享一组 KV（g<h）。折中方案，
  KV Cache 缩小 h/g 倍且质量几乎无损，LLaMA/Qwen 采用。
```

### Q12 ⭐⭐⭐⭐⭐ FlashAttention 为什么快？
```
标准 Attention 是 IO-bound：n×n 中间矩阵反复读写 HBM。
FlashAttention 用分块(tiling)+在线 softmax，把中间结果
留在 SRAM，避免物化 n×n 矩阵：
  - 速度提升 2-4×
  - 显存 O(n²)→O(n)
  - 数学上精确等价，不是近似。
```

### Q13 ⭐⭐⭐⭐ 在线 softmax 怎么做到不存完整矩阵？
```
softmax 需要全局 max 和 sum。在线 softmax 维护运行中的
max 和 sum，每处理新块用修正系数 rescale 已有结果增量更新，
最终得到与全局 softmax 一致的结果，无需存 n×n 矩阵。
```

### Q14 ⭐⭐⭐⭐ RoPE 位置编码的优势？
```
RoPE 对 Q,K 施加旋转，使 q_m·k_n 只依赖相对位置 (m-n)，
天然编码相对位置信息，且支持一定长度外推。
LLaMA/Qwen 采用；配合 NTK/YaRN 可扩展上下文。
```

---

## 第三部分：KV Cache (Tutorial 03)

### Q15 ⭐⭐⭐⭐⭐ KV Cache 是什么、为什么需要？
```
缓存每层 Attention 的历史 Token 的 K,V。
自回归时每个新 Token 要与所有历史 Token 做 Attention，
不缓存则每步重算所有 K,V（O(n²)），缓存后每步只算新 Token
的 K,V（O(n)）。本质是空间换时间。
```

### Q16 ⭐⭐⭐⭐⭐ 如何估算 KV Cache 大小？
```
每 Token = 2 × 层数 × KV头数 × 头维度 × 字节数。
例 LLaMA-2-7B：2×32×32×128×2B = 0.5MB/token，
4096 长度 = 2GB/请求。面试现场能算出是加分项。
```

### Q17 ⭐⭐⭐⭐⭐ 长序列大并发下谁占显存主导？
```
KV Cache 远超模型权重。例 7B batch=32 seq=4096：
权重 14GB，KV Cache 32×2GB=64GB，是权重 4.5 倍。
→ vLLM 把优化重点放在 KV Cache 管理上。
```

### Q18 ⭐⭐⭐⭐ KV Cache 的三大问题？
```
1. 内部碎片：预分配 max_len 浪费 60-80%
2. 外部碎片：释放的空间不连续
3. 带宽瓶颈：Decode 每步要读整个 KV Cache
PagedAttention 解决 1、2，量化/GQA 缓解 3。
```

### Q19 ⭐⭐⭐⭐ Prefix Caching 怎么实现？
```
识别请求间公共前缀（如 System Prompt），共享其 KV Cache：
按 Block 分块，用 Token 内容哈希作 key，
命中则引用已有块（引用计数+1）跳过 Prefill。
PagedAttention 的分块机制天然支持。多轮对话 TTFT 降 50%+。
```

### Q20 ⭐⭐⭐ 为什么长序列推理越来越慢？
```
Decode 每步要读整个 KV Cache，序列越长 Cache 越大，
内存读取越久，Attention 计算也 O(n)/步。
缓解：GQA、KV 量化、Sliding Window、PagedAttention。
```

---

## 第四部分：PagedAttention (Tutorial 04)

### Q21 ⭐⭐⭐⭐⭐ PagedAttention 核心思想？
```
借鉴 OS 虚拟内存分页管理 KV Cache：
切成固定大小 Block（页），用 Block Table（页表）映射
逻辑块→物理块，物理可不连续、按需分配，
共享用 Copy-on-Write。
内存浪费 60-80% → <4%，吞吐提升 2-4×。
```

### Q22 ⭐⭐⭐⭐⭐ 与操作系统虚拟内存的类比？
```
物理内存=显存 Block 池，虚拟内存=逻辑 KV 空间，
页=Block，页表=Block Table，按需分页=按需分配 Block，
写时复制=CoW 共享。
请求"以为"自己有连续 KV 空间，实际通过页表映射到分散物理块。
```

### Q23 ⭐⭐⭐⭐⭐ Block Table 是什么、计算时怎么用？
```
每个请求的页表，记录逻辑块号→物理块号。
Attention kernel 遍历 Block Table，按映射从分散物理块
读取该请求的 K,V 完成计算，物理不连续对计算透明。
```

### Q24 ⭐⭐⭐⭐ block_size 怎么选？
```
太小：Block Table 长、管理开销大、访存碎。
太大：最后一块内部碎片大、分配粒度粗。
vLLM 默认 16，是碎片率和管理开销的经验平衡。
```

### Q25 ⭐⭐⭐⭐ Copy-on-Write 如何支持共享？
```
并行采样/Beam Search 的多个序列共享相同前缀的 KV 块，
每块维护引用计数。写入共享块时先复制（ref_count>1），
只复制需要修改的块，共享部分零开销。
让并行采样内存开销接近 O(seq_len) 而非 O(n×seq_len)。
```

### Q26 ⭐⭐⭐ PagedAttention 有什么开销？
```
Kernel 需查 Block Table 间接寻址，比连续访存略慢；
实现需自定义 CUDA kernel。但被减少的内存浪费远远抵消，
高并发长序列场景收益显著。
```

---

## 第五部分：批处理与调度 (Tutorial 05)

### Q27 ⭐⭐⭐⭐⭐ Static vs Continuous Batching？
```
Static: 凑一批一起处理，全部完成才处理下一批，
  短请求完成后 GPU 空转等长请求（木桶效应），利用率 30-50%。
Continuous: 迭代级（每 Token）调度，完成即移出、新请求随时插入，
  GPU 利用率近 100%，吞吐提升 2-4×。
关键差异：调度粒度（批级 vs 迭代级）。
```

### Q28 ⭐⭐⭐⭐⭐ 为什么批处理能提升 Decode 吞吐？
```
单请求 Decode 是 GEMV，算术强度低，GPU 算力闲置。
批处理合并多请求成 GEMM：读一遍权重服务多个请求，
摊销权重读取成本，算术强度提升，
吞吐随 batch 近似线性增长（直到算力饱和）。
```

### Q29 ⭐⭐⭐⭐ 请求的生命周期状态？
```
WAITING（等待队列）→ RUNNING（生成中）→ FINISHED（完成）。
内存不足时 RUNNING → PREEMPTED（被抢占），
恢复后回到 RUNNING。Sequence 维护 token_ids、block_table、
sampling_params 等。
```

### Q30 ⭐⭐⭐⭐ 内存不够时调度器怎么办？
```
触发抢占，选优先级最低的请求：
SWAP：KV 块换出到 CPU，保留计算结果，恢复时换回。
RECOMPUTE：丢弃 KV Cache，恢复时重新 Prefill。
vLLM 按已生成 Token 数选择：少则 recompute，多则 swap。
```

### Q31 ⭐⭐⭐⭐ 什么是 Chunked Prefill？
```
把长 Prefill 拆成固定大小 chunk 分多步处理。
动机：大 Prefill 是 compute-bound 大计算，会阻塞同 batch
的 Decode 请求造成延迟抖动。分块后每步 Prefill 计算量受限，
Decode 的 TPOT 更平稳。代价是长请求 TTFT 略增，
但系统尾延迟显著改善。
```

### Q32 ⭐⭐⭐ max_num_batched_tokens 的作用？
```
限制单步处理的最大 Token 总数，控制单步计算量上界，
防止大 Prefill 挤占所有资源。调度器准入新请求时检查
本步已计划 Token + 新请求是否超限。
```

---

## 第六部分：量化 (Tutorial 06)

### Q33 ⭐⭐⭐⭐⭐ 量化的基本原理？
```
q = round(x/scale) + zero_point，反量化 x'=(q-zp)×scale。
scale 决定范围和精度，常按 group（如 128）共享。
量化有损，误差来自网格离散化。
```

### Q34 ⭐⭐⭐⭐⭐ 为什么 INT4 量化能加速 Decode 约 4 倍？
```
Decode 是 memory-bound，每步耗时由"读一遍权重"决定。
INT4 把权重字节压缩到 fp16 的 1/4，读取时间约减到 1/4。
weight-only (W4A16) 计算前反量化回 fp16，反量化开销小。
对 compute-bound 的 Prefill 加速有限。
```

### Q35 ⭐⭐⭐⭐⭐ GPTQ vs AWQ？
```
都是 PTQ 的 INT4 weight-only 量化：
GPTQ：逐层量化，用 Hessian 二阶信息把当前量化误差
  分摊补偿到后续未量化权重。
AWQ：统计激活找出显著权重通道（约 1%），缩放保护，
  因它们对输出影响最大。
精度相当，AWQ 更快更简洁，目前更流行。
```

### Q36 ⭐⭐⭐⭐ 为什么激活比权重难量化？
```
激活有 outlier（少数通道值极大）、分布随输入动态变化，
逐 tensor 量化会被 outlier 主导浪费表示范围。
权重分布相对均匀有界。所以主流是 weight-only (W4A16)，
SmoothQuant 等专门解决激活 outlier。
```

### Q37 ⭐⭐⭐ KV Cache 量化？
```
独立于权重量化，KV Cache fp16→INT8/FP8：
大小减半→并发翻倍，Decode 读取减半→提速。
写入时量化、读取计算时反量化。可与权重量化叠加。
```

---

## 第七部分：投机解码 (Tutorial 07)

### Q38 ⭐⭐⭐⭐⭐ 投机解码的原理？
```
自回归串行慢，但 GPU 一次 forward 处理多 Token 耗时几乎相同。
投机解码：小模型(Draft)快速猜 K 个 Token，
大模型一次 forward 并行验证，
接受大模型认可的、第一个拒绝位置重新采样。
一次 forward 平均产出多个 Token，加速 2-3×，无损。
```

### Q39 ⭐⭐⭐⭐⭐ 为什么投机解码是无损的？
```
接受/拒绝用特定采样规则：以 min(1, p/q) 概率接受
（p=大模型概率，q=小模型概率），拒绝时从 norm(max(0,p-q))
采样。可证明综合分布与直接大模型采样一致，输出质量不变。
```

### Q40 ⭐⭐⭐⭐ 什么场景适合投机解码？
```
适合：低并发、延迟敏感（单用户对话），GPU memory-bound 时。
不适合：高并发大 batch（GPU 算力已饱和，优势消失）、
显存极紧张（加载 Draft 有开销）。
关键判断：当前瓶颈是不是 memory-bound。
```

### Q41 ⭐⭐⭐ 如何提高接受率？
```
选与目标模型一致性高的 Draft（同系列、EAGLE）、
控制投机长度 K、低温/贪心采样接受率天然高、
模板化任务接受率高。EAGLE 在特征层建模接受率最高。
```

---

## 第八部分：分布式 (Tutorial 08)

### Q42 ⭐⭐⭐⭐⭐ TP 和 PP 的区别？
```
TP（张量并行）：切单层权重矩阵到多卡，层内并行，
  通信频繁（每层多次 AllReduce），需 NVLink 高速互联。
PP（流水线并行）：切不同层到不同卡，层间并行，
  通信少（层边界点对点），但有流水线气泡。
选择：TP 机内，PP 跨机。
```

### Q43 ⭐⭐⭐⭐⭐ 70B 在 2 台 8 卡机怎么部署？
```
TP=8 × PP=2：每台机内 TP=8 用 NVLink，
机间 PP=2 走网络。机器A 算层 0-39，机器B 算层 40-79。
避免 TP=16 跨机（高频 AllReduce 走网络极慢）。
```

### Q44 ⭐⭐⭐⭐ TP 为什么必须用 NVLink？
```
TP 每层约 4 次 AllReduce，通信极频繁，
延迟直接叠加到每层计算。跨机网络（~50GB/s）下
通信远超计算时间。NVLink（~600GB/s）带宽 10 倍+，
能把 AllReduce 开销压到可接受。所以 TP 度数通常≤单机卡数。
```

### Q45 ⭐⭐⭐⭐ PP 的气泡问题？
```
数据串行流过各阶段，前面卡算时后面卡空闲。
缓解：micro-batch 交错注入流水线。但推理 batch 常不大，
气泡仍明显 → 推理更偏好 TP（无气泡），只在跨机用 PP。
```

### Q46 ⭐⭐⭐ KV Cache 在 TP 下怎么分布？
```
TP 按注意力头切分，每卡持有部分头的 KV Cache。
TP=4 时每卡负担 1/4，能服务更长序列或更多并发。
PagedAttention 在每卡独立管理自己的块。
```

---

## 第九部分：系统设计题

### Q47 ⭐⭐⭐⭐⭐ 如何设计一个 LLM 推理服务？
```
分层回答框架：
1. 需求：延迟 SLO、吞吐、并发、模型大小
2. 引擎层：Continuous Batching + PagedAttention 管理显存
3. 调度层：FCFS+优先级，内存感知准入，抢占机制
4. 优化层：量化（显存/Decode 提速）、FlashAttention（Prefill）、
   Chunked Prefill（延迟平稳）、Prefix Caching（TTFT）
5. 扩展层：TP 机内 + PP 跨机，多副本负载均衡
6. 接口层：OpenAI 兼容 API、流式输出（SSE）
7. 监控：TTFT、TPOT、吞吐、显存利用率、队列长度
```

### Q48 ⭐⭐⭐⭐ 如何降低首 Token 延迟 (TTFT)？
```
- Prefix Caching：共享 System Prompt 的 KV，跳过重复 Prefill
- FlashAttention：加速 Prefill 计算
- 量化：减少权重加载/读取
- 更强的 Prefill 算力（Prefill 是 compute-bound）
- 减少排队：扩容副本、合理调度
```

### Q49 ⭐⭐⭐⭐ 如何提高系统吞吐量？
```
- Continuous Batching 维持大 batch（GPU 利用率↑）
- PagedAttention 减少显存浪费 → 更大 batch
- 量化减少显存 → 更大 batch 或更长序列
- GQA 减少 KV Cache → 更多并发
- 投机解码（低并发场景）
- 分布式扩展（TP/PP 多副本）
```

### Q50 ⭐⭐⭐⭐ 显存不够怎么办？
```
按优先级：
1. 量化（INT4/INT8）减少权重显存
2. KV Cache 量化（FP8）减少缓存显存
3. GQA 模型减少 KV Cache
4. 减小 max_seq_len 或 max_num_seqs
5. PagedAttention 减少浪费
6. 分布式（TP/PP）分摊到多卡
7. 换更大显存的卡
```

---

## 第十部分：综合与开放题

### Q51 ⭐⭐⭐⭐ vLLM 为什么快？
```
三大核心：
1. PagedAttention：KV Cache 分页管理，显存浪费 <4%，
   支持更大 batch
2. Continuous Batching：迭代级调度，GPU 利用率近 100%
3. 高效 CUDA kernel + CUDA Graph 减少 kernel launch 开销
综合吞吐比 HuggingFace Transformers 高 2-4×，
比 TGI 高 2.2×（论文数据）。
```

### Q52 ⭐⭐⭐⭐ LLM 推理的主要瓶颈和优化方向？
```
瓶颈：
- Decode 是 memory-bound（读权重+KV Cache）
- KV Cache 显存占用大
- 自回归串行生成

优化方向：
- 算法：投机解码（减少串行步数）
- 内存：PagedAttention、量化、GQA（减少搬运和占用）
- 计算：FlashAttention、算子融合（减少冗余计算）
- 调度：Continuous Batching、Chunked Prefill（提高利用率）
- 系统：分布式、Prefix Caching
```

### Q53 ⭐⭐⭐ 训练和推理的主要区别？
```
训练：前向+反向+更新，compute-bound，大 batch 并行，
  关注收敛和精度，用混合精度+梯度累积。
推理：只有前向，分 Prefill(compute)/Decode(memory)，
  自回归串行，关注延迟和吞吐，用 KV Cache+量化+批处理。
优化目标和技术栈差异大。
```

### Q54 ⭐⭐⭐ 如何处理超长上下文？
```
- FlashAttention：解决 O(n²) 显存问题
- GQA/MQA：减少 KV Cache
- Sliding Window：限制 Cache 上界
- Ring Attention：跨卡分布长序列
- KV Cache 量化：减少占用
- 位置编码外推：NTK/YaRN 扩展 RoPE
```

### Q55 ⭐⭐⭐ 推理服务如何做流式输出？
```
用 SSE (Server-Sent Events) 或 WebSocket：
Decode 每生成一个 Token 就通过流式连接推送给客户端，
客户端逐步渲染。vLLM 的 /v1/chat/completions 设置
stream=true 即启用。
好处：用户感知延迟低（不用等全部生成完）。
```

---

## 面试准备 Checklist

面试前确认能流利回答：

- [ ] Prefill vs Decode（含 compute/memory-bound 原因）
- [ ] KV Cache 定量计算（现场算 7B 模型）
- [ ] PagedAttention 与 OS 虚拟内存类比
- [ ] Continuous Batching 为什么提升吞吐
- [ ] FlashAttention 的 tiling + online softmax
- [ ] GQA 如何减少 KV Cache
- [ ] 量化为什么加速 Decode
- [ ] TP vs PP 的选择
- [ ] 投机解码的无损保证
- [ ] 系统设计题的分层回答框架

> 详细展开见各专题教程。建议配合 `examples/` 动手运行，
> 把抽象概念与代码对应起来，面试时更有底气。
