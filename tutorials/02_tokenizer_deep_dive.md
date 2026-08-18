# Tutorial 02: 分词器原理与实现

> **难度**: 入门  
> **配套代码**: `self_vllm/tokenizer/tokenizer.py`, `self_vllm/tokenizer/vocab.py`  
> **预计阅读**: 30 分钟  
> **面试覆盖**: BPE 算法、子词分词、词表设计、分词粒度权衡

---

## 引言

在 LLM 的世界里，模型不认识"文字"，只认识"数字"。

分词器（Tokenizer）就是文字和数字之间的**翻译官**。它负责：
1. 把文本拆成模型能理解的碎片（Token）
2. 给每个碎片分配一个编号（ID）

本教程将从零实现一个 BPE 分词器，彻底理解这个过程。

---

## 1. 什么是 Token？

Token 是模型处理文本的最小单元。它可能是：
- 一个完整的单词：`"hello"`
- 一个子词：`"un"` + `"believ"` + `"able"`
- 一个字符：`"你"`
- 一个标点：`"!"`

```
不同的分词方式：

单词级: "I love machine learning" → ["I", "love", "machine", "learning"]
字符级: "I love machine learning" → ["I", " ", "l", "o", "v", "e", ...]
子词级: "I love machine learning" → ["I", " love", " machine", " lear", "ning"]
                                                ↑ 子词级是 LLM 最常用的方式
```

**面试要点**: 为什么用子词分词而不是纯单词或纯字符？

| 方案 | 优点 | 缺点 |
|------|------|------|
| 单词级 | 语义清晰 | OOV 问题严重、词表巨大 |
| 字符级 | 无 OOV、词表小 | 序列太长、丢失语义 |
| **子词级** | **平衡词表大小和表达能力** | 实现稍复杂 |

---

## 2. BPE 算法详解

**BPE**（Byte Pair Encoding，字节对编码）是最流行的子词分词算法。
它的核心思想非常简单：**反复合并最频繁出现的相邻字符对**。

### 2.1 算法伪代码

```
输入: 训练语料 D, 目标词表大小 V
输出: 合并规则集合 M, 词表 Vocab

1. 将 D 中所有文本拆成字符序列，得到初始词表 Vocab₀
2. 设置合并规则集合 M = {}
3. While |Vocab| < V:
   a. 统计语料中所有相邻 Token 对 (a, b) 的出现频率
   b. 找到频率最高的对 (a*, b*)
   c. 创建新 Token: c = a* + b*
   d. 将 c 加入词表: Vocab.add(c)
   e. 记录合并规则: M.add((a*, b*))
   f. 在语料中将所有 (a*, b*) 替换为 c
4. 返回 M, Vocab
```

### 2.2 完整手动演算

```
训练语料:
  "low low low low low"    (5 次)
  "lower lower lower"      (3 次)
  "newest newest"          (2 次)
  "widest widest widest"   (3 次)

═══════════════════════════════════════════════════════════
初始状态（字符级 + 词边界标记 "_"）:
═══════════════════════════════════════════════════════════
  "l o w _"      × 5
  "l o w e r _"  × 3
  "n e w e s t _"× 2
  "w i d e s t _"× 3

当前词表: {l, o, w, _, e, r, n, s, t, i, d}  (11 个字符)

═══════════════════════════════════════════════════════════
第 1 轮: 统计相邻 Token 对频率
═══════════════════════════════════════════════════════════
  (l, o):  5+3 = 8 次  ← 最高！
  (o, w):  5+3 = 8 次  ← 并列最高
  (w, _):  5 次
  (w, e):  3 次
  (e, r):  3 次
  (r, _):  3 次
  (n, e):  2 次
  (e, s):  2+3 = 5 次
  (s, t):  2+3 = 5 次
  ...

  选择 ("l", "o") 进行合并 → 新 Token: "lo"

═══════════════════════════════════════════════════════════
第 1 轮合并后:
═══════════════════════════════════════════════════════════
  "lo w _"       × 5
  "lo w e r _"   × 3
  "n e w e s t _"× 2
  "w i d e s t _"× 3

词表新增: "lo"

═══════════════════════════════════════════════════════════
第 2 轮: 统计频率
═══════════════════════════════════════════════════════════
  (lo, w): 5+3 = 8 次  ← 最高！
  (w, _):  5 次
  (w, e):  3 次
  ...

  选择 ("lo", "w") 进行合并 → 新 Token: "low"

═══════════════════════════════════════════════════════════
第 2 轮合并后:
═══════════════════════════════════════════════════════════
  "low _"        × 5
  "low e r _"    × 3
  "n e w e s t _"× 2
  "w i d e s t _"× 3

词表新增: "low"

═══════════════════════════════════════════════════════════
第 3 轮: 统计频率
═══════════════════════════════════════════════════════════
  (low, _): 5 次
  (low, e): 3 次
  (e, s):   5 次  ← 最高！
  (s, t):   5 次  ← 并列
  ...

  选择 ("e", "s") → 新 Token: "es"

═══════════════════════════════════════════════════════════
第 3 轮合并后:
═══════════════════════════════════════════════════════════
  "low _"        × 5
  "low e r _"    × 3
  "n e w es t _" × 2
  "w i d es t _" × 3

词表新增: "es"

... 继续迭代直到达到目标词表大小 ...
```

### 2.3 BPE 的本质理解

BPE 的本质是**贪心数据压缩**：

```
原始:  l o w e r _ l o w e r _ l o w e r _
       (18 个字符)

第1轮: lo w e r _ lo w e r _ lo w e r _
       (15 个 Token)

第2轮: low e r _ low e r _ low e r _
       (12 个 Token)

第3轮: lower _ lower _ lower _
       (6 个 Token)
       
压缩比: 18 → 6 = 3倍压缩
```

出现越频繁的组合，越应该被合并成一个 Token。
这样既压缩了序列长度，又保留了有意义的子词模式。

### 2.4 BPE vs WordPiece vs Unigram（面试对比题）

| 算法 | 合并策略 | 使用模型 | 特点 |
|------|---------|---------|------|
| **BPE** | 贪心合并最高频对 | GPT-2, LLaMA, Qwen | 简单、高效、广泛使用 |
| **WordPiece** | 贪心合并使似然增益最大的对 | BERT | 考虑概率，比 BPE 更"理论" |
| **Unigram** | 从大词表开始，逐步删除低概率 Token | T5 | 基于概率模型，支持多种分词方式 |
| **SentencePiece** | BPE/Unigram + 语言无关预处理 | LLaMA (原版) | 不依赖空格分词，支持中日韩 |

**面试回答**: BPE 为什么最流行？
> 实现简单、效果接近 WordPiece、训练速度快、不需要概率模型。
> 对于 LLM 这种大规模模型，BPE 的简单性就是最大的优势。

---

## 3. 词表 (Vocabulary) 详解

### 3.1 词表数据结构

```
词表 = Token ↔ ID 的双向映射

正向映射 (Token → ID):
  "hello" → 1523
  "world" → 2847
  "<pad>" → 0

反向映射 (ID → Token):
  1523 → "hello"
  2847 → "world"
  0    → "<pad>"
```

### 3.2 特殊 Token

| Token | ID | 用途 | 面试重要度 |
|-------|-----|------|-----------|
| `<pad>` | 0 | 填充符号。不同长度序列需要对齐时补齐 | ⭐⭐⭐ |
| `<unk>` | 1 | 未知符号。训练时没见过的 Token 返回此 ID | ⭐⭐⭐ |
| `<bos>` | 2 | 序列开始。标记文本起始位置 | ⭐⭐⭐ |
| `<eos>` | 3 | 序列结束。模型生成此 Token 时停止 | ⭐⭐⭐⭐ |
| `<sep>` | - | 分隔符（BERT 用，LLaMA 不用） | ⭐⭐ |

**面试要点**: `<eos>` 为什么重要？

> 自回归生成时，模型需要一个信号来知道"何时停止生成"。
> 当模型输出的下一个 Token 是 `<eos>` 时，推理引擎就知道生成完成了。
> 如果没有 `<eos>`，模型将永远生成下去（直到 max_tokens 限制）。

### 3.3 词表大小的权衡（面试高频）

```
词表小 (如 1000):
  ✅ 模型 embedding 层小，参数少
  ✅ 每个 Token 被训练的次数多，表示质量高
  ❌ 每个 Token 信息量少，序列很长
  ❌ 推理时需要更多步骤，更慢
  ❌ 长序列 → 更多 KV Cache → 更多内存

词表大 (如 100000):
  ✅ 每个 Token 信息量大，序列短
  ✅ 推理更快（步骤少）
  ✅ 减少 KV Cache 内存
  ❌ embedding 层大，参数多
  ❌ 很多 Token 训练不充分（长尾 Token）
  ❌ 分词器本身的词表文件更大

常见选择:
  GPT-2:    50,257
  LLaMA-2:  32,000
  Qwen:     151,936 (中文模型，需要更多 Token)
  ChatGPT:  ~100,000
```

**面试问题**: 为什么中文模型需要更大的词表？

> 中文有数万个常用汉字，加上标点、数字、英文混合等，
> 如果词表太小，一个汉字可能被拆成多个 Token。
> 例如 "机器" 在 32K 词表中可能是 2 个 Token，
> 但在 150K 词表中是 1 个 Token。
> 更大的词表让中文推理更高效。

### 3.4 Embedding 层与词表的关系

```
Embedding 层本质上就是一个查表操作：

Embedding 矩阵大小: [vocab_size × hidden_dim]
  例如: [32000 × 4096] = 131,072,000 个参数 (仅 Embedding 层)

Token ID → Embedding 向量:
  Token ID 1523 → 取 Embedding 矩阵的第 1523 行 → 4096 维向量

这就是为什么词表大小直接影响模型参数量：
  vocab_size 翻倍 → Embedding 参数翻倍 → LM Head 参数也翻倍
```

---

## 4. 预分词 (Pre-tokenization)

在应用 BPE 之前，通常需要先做**预分词**：

```
原始文本: "Hello world! How are you?"

预分词方式:
  方法1 (空格分词): 按空格拆分
    → ["Hello", "world!", "How", "are", "you?"]

  方法2 (正则表达式): 更精细的拆分
    → ["Hello", " world", "!", " How", " are", " you", "?"]

  方法3 (Unicode 感知): 考虑多语言
    → ["Hello", " world", "!", " How", " are", " you", "?"]
    （对中日韩文字需要特殊处理）
```

**预分词的作用**:
1. 避免跨词合并（"ow" 不应该从 "hello" 和 "world" 中产生）
2. 标记词边界（让模型知道哪里是词的结尾）
3. 减少 BPE 的训练搜索空间

**面试要点**: GPT-2 的预分词正则表达式

```python
# GPT-2 使用的正则表达式（简化）
pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# 这个正则确保：
# 1. 英文缩写被正确拆分 (don't → don + 't)
# 2. 字母连续出现 (hello → hello)
# 3. 数字连续出现 (123 → 123)
# 4. 标点单独成 Token (! → !)
```

---

## 5. 编码与解码流程

### 5.1 编码（Encode）: 文本 → Token IDs

```
输入: "hello world"

步骤 1: 预分词
  → ["hello_", "world_"]

步骤 2: 对每个词应用 BPE 合并规则
  "hello_" → 按合并规则优先级依次合并
           → ["hello_"]  (如果 "hello_" 是词表中的 Token)
  "world_" → ["world_"]

步骤 3: 查词表得到 ID
  "hello_" → ID 24
  "world_" → ID 29

输出: [24, 29]
```

### 5.2 解码（Decode）: Token IDs → 文本

```
输入: [24, 29]

步骤 1: ID → Token
  24 → "hello_"
  29 → "world_"

步骤 2: 拼接
  "hello_" + "world_" → "hello_world_"

步骤 3: 去除词边界标记
  "hello_world_" → "hello world"

输出: "hello world"
```

### 5.3 BPE 编码的歧义性（面试进阶）

**问题**: BPE 编码是否唯一？

```
答案: 在给定合并规则的前提下，BPE 编码是确定的。
但不同的合并顺序可能产生不同的分词结果。

例如对于 "unhappiness":
  规则1先执行: "un" + "happiness" → ["un", "happiness"]
  规则2先执行: "unhappi" + "ness" → ["unhappi", "ness"]

BPE 通过固定的优先级顺序（训练时学到的顺序）消除歧义。
```

---

## 6. 代码实现解读

### 6.1 词表管理 (vocab.py)

```python
from self_vllm.tokenizer import Vocab

vocab = Vocab()

# 添加 Token
vocab.add_token("hello")   # → 4 (前 4 个 ID 是特殊 Token)
vocab.add_token("world")   # → 5

# 查询
vocab.get_id("hello")      # → 4
vocab.get_token(5)          # → "world"
vocab.get_id("unknown")    # → 1 (<unk> 的 ID)

# 词表大小
len(vocab)                  # → 6
```

### 6.2 BPE 分词器 (tokenizer.py)

```python
from self_vllm.tokenizer import BPETokenizer

tokenizer = BPETokenizer()

# 训练：从语料中学习合并规则
corpus = ["hello world", "hello self vllm", "world of llm"]
tokenizer.train(corpus, vocab_size=50)

# 编码：文本 → Token ID 列表
ids = tokenizer.encode("hello world")
# → [20, 25]  (具体 ID 取决于训练结果)

# 查看中间 Token（调试用）
tokens = tokenizer.encode_with_tokens("hello world")
# → ['hello_', 'world_']

# 解码：Token ID 列表 → 文本
text = tokenizer.decode(ids)
# → "hello world"
```

### 6.3 核心代码流程

```
encode("hello world")
    │
    ├── _pre_tokenize("hello world")
    │   → ["hello_", "world_"]
    │
    ├── _apply_bpe(["h","e","l","l","o","_"])
    │   → 按合并规则依次合并
    │   → ["hello_"]
    │
    ├── _apply_bpe(["w","o","r","l","d","_"])
    │   → ["world_"]
    │
    └── 查词表: vocab.get_id("hello_"), vocab.get_id("world_")
        → [20, 25]
```

---

## 7. 面试高频问题 Q&A

### Q1: BPE 算法的核心步骤是什么？

```
A: BPE (Byte Pair Encoding) 的核心步骤：

1. 初始化: 将训练语料拆成字符级 Token（最小粒度）
2. 统计: 统计所有相邻 Token 对的出现频率
3. 合并: 找到频率最高的 Token 对，合并为一个新 Token
4. 更新: 在语料中应用合并规则，将新 Token 加入词表
5. 重复: 重复 2-4，直到词表达到目标大小

推理时:
  对新文本，按训练时学到的合并规则顺序依次应用合并，
  直到无法继续合并为止。
```

### Q2: BPE 的训练时间复杂度是多少？

```
A: 
设语料总 Token 数为 N，目标合并次数为 M：

训练:
- 每轮需要遍历所有相邻对: O(N)
- 共 M 轮
- 总时间: O(M × N)

推理 (编码):
- 对长度为 L 的 Token 序列
- 最多应用 M 个合并规则
- 时间: O(M × L)

优化:
- 实际实现中通常缓存合并结果
- 使用优先队列加速"找最大频率对"
```

### Q3: 为什么 BPE 能处理 OOV (Out-of-Vocabulary) 问题？

```
A: BPE 从根本上消除了 OOV 问题：

传统词表方式:
  "unbelievable" 不在词表中 → 返回 <unk>，丢失信息

BPE 方式:
  "unbelievable" → 拆成 "un" + "believ" + "able"
  即使完整词没见过，子词通常在词表中

原因:
  BPE 的词表包含所有字符 + 高频子词组合
  任何文本最终都能被拆成字符级别的 Token
  所以永远不会遇到"完全无法表示"的情况

代价:
  罕见词被拆成很多小 Token → 序列更长 → 推理更慢
```

### Q4: 为什么不同模型的词表大小差异很大？

```
A: 词表大小取决于多个因素：

1. 目标语言:
   - 英文: 26 字母 + 常用词 → 32K~50K 够用
   - 中文: 数千常用字 → 需要更大词表 (100K+)
   - 多语言: 需要覆盖多种文字 → 更大

2. 模型规模:
   - 小模型(1B): 大词表的 Embedding 参数占比太高
   - 大模型(70B+): 词表大一点也无所谓

3. 训练数据:
   - 数据量大 → 大词表中的每个 Token 都能得到充分训练
   - 数据量小 → 大词表中很多 Token 训练不充分

4. 推理效率:
   - 大词表 → 更短序列 → 更快推理
   - 但大词表 → 更大 Embedding 和 LM Head → 更多计算

经验法则:
  词表大小 ≈ 训练数据中不同 Token 的数量 × 0.5~0.8
```

### Q5: Tokenizer 对推理性能有什么影响？

```
A: Tokenizer 影响推理性能的三个方面：

1. 序列长度:
   - 相同文本，词表小 → Token 多 → 序列长
   - 长序列 → 更多 Prefill 计算 + 更多 KV Cache
   - 影响: 直接影响 TTFT 和内存占用

2. 编码速度:
   - Tokenizer 本身的编码速度
   - BPE 通常很快，不是瓶颈
   - 但在极高 QPS 场景下可能成为瓶颈

3. 语义粒度:
   - Token 越接近完整词 → 模型更容易学到语义
   - Token 越接近字符 → 模型需要更多层来组合语义
   - 影响: 间接影响模型质量和生成速度
```

### Q6: 什么是字节级 BPE (Byte-level BPE)？

```
A: 
标准 BPE: 在字符级别操作
  问题: 需要为每个 Unicode 字符创建 Token
  → 中文、日文、emoji 等需要大量 Token

字节级 BPE: 先将文本转为 UTF-8 字节序列，再在字节级别做 BPE
  优点: 
  - 词表固定 256 个字节 Token 起步
  - 能处理任意 Unicode 字符
  - 对多语言更友好

  缺点:
  - 中文一个字 = 3 个字节 → 可能需要 3+ 个 Token
  - 序列可能更长

使用:
  GPT-2 使用字节级 BPE
  LLaMA 使用 SentencePiece（支持 Unicode BPE）
```

---

## 8. 动手实验

### 实验 1: 观察不同词表大小的效果

```python
from self_vllm.tokenizer import BPETokenizer

corpus = ["hello world", "hello self vllm", "world of llm",
          "self vllm is great", "llm inference is fast"]

for vocab_size in [10, 20, 50]:
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=vocab_size)
    tokens = tokenizer.encode_with_tokens("hello world")
    print(f"词表大小 {vocab_size}: {tokens}")
    # 词表越大，Token 越可能是完整单词
```

### 实验 2: 查看合并规则

```python
tokenizer = BPETokenizer()
tokenizer.train(corpus, vocab_size=30)

print("合并规则（按优先级排序）:")
for i, (a, b) in enumerate(tokenizer.get_merges()):
    print(f"  {i}: '{a}' + '{b}' → '{a}{b}'")
```

### 实验 3: OOV 处理

```python
# 训练时没见过的词
text = "completely_new_word"
tokens = tokenizer.encode_with_tokens(text)
print(f"未知词的分词结果: {tokens}")
# 会被拆成字符级或已知子词
```

---

## 9. 与真实实现的对比

| 方面 | self_vllm | 真实 LLM |
|------|-----------|----------|
| BPE 实现 | 纯 Python，教学用 | Rust/C++ 高性能实现 |
| 预分词 | 简单空格分词 | 正则表达式 + Unicode 感知 |
| 词表大小 | 几十~几百 | 32K~150K |
| 字节级 BPE | 不支持 | 支持（处理任意 Unicode） |
| 特殊 Token | 4 个基础特殊 Token | 更多（对话标记等） |
| 训练数据 | 小型语料 | TB 级文本语料 |

---

## 10. 小结

| 要点 | 说明 | 面试重要度 |
|------|------|-----------|
| Token 是模型的最小处理单元 | 可能是词、子词或字符 | ⭐⭐⭐ |
| BPE 通过合并高频字符对构建词表 | 贪心算法，简单有效 | ⭐⭐⭐⭐⭐ |
| 子词分词平衡了词表大小和表达能力 | 避免 OOV，保持合理序列长度 | ⭐⭐⭐⭐⭐ |
| 词表大小影响推理效率和模型质量 | 需要权衡多个因素 | ⭐⭐⭐⭐ |
| 字节级 BPE 处理任意 Unicode | 多语言支持的关键 | ⭐⭐⭐⭐ |
| 预分词防止跨词合并 | 保证语义边界 | ⭐⭐⭐ |

## 下一步

- [Tutorial 03: KV Cache 详解](03_kv_cache_explained.md) —— 理解推理加速的核心技术
