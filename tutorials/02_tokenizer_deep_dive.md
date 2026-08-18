# Tutorial 02: 分词器原理与实现

> **难度**: 入门  
> **配套代码**: `self_vllm/tokenizer/tokenizer.py`, `self_vllm/tokenizer/vocab.py`  
> **预计阅读**: 20 分钟

## 引言

在 LLM 的世界里，模型不认识"文字"，只认识"数字"。

分词器（Tokenizer）就是文字和数字之间的**翻译官**。它负责：
1. 把文本拆成模型能理解的碎片（Token）
2. 给每个碎片分配一个编号（ID）

本教程将带你从零实现一个 BPE 分词器，彻底理解这个过程。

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

## 2. BPE 算法详解

**BPE**（Byte Pair Encoding，字节对编码）是最流行的子词分词算法。
它的核心思想非常简单：**反复合并最频繁出现的相邻字符对**。

### 2.1 算法步骤

```
输入: 训练语料
输出: 合并规则列表 + 词表

步骤:
  1. 将语料拆成字符级别
  2. 统计所有相邻字符对的出现频率
  3. 找到频率最高的字符对，合并为新 Token
  4. 将新 Token 加入词表
  5. 在语料中应用合并规则
  6. 重复 2-5，直到词表达到目标大小
```

### 2.2 完整示例

让我们用一个具体的例子来演示：

```
训练语料:
  "low low low low low"    (出现 5 次)
  "lower lower lower"      (出现 3 次)
  "newest newest"          (出现 2 次)
  "widest widest widest"   (出现 3 次)

────────────────────────────────────────────────────────
初始状态（字符级）:
────────────────────────────────────────────────────────
  l o w _      × 5
  l o w e r _  × 3
  n e w e s t _× 2
  w i d e s t _× 3

当前词表: {l, o, w, _, e, r, n, s, t, i, d}  (11 个字符)

────────────────────────────────────────────────────────
第 1 轮: 统计相邻 Token 对频率
────────────────────────────────────────────────────────
  (l, o):  5+3 = 8 次  ← 最高！
  (o, w):  5+3 = 8 次  ← 并列最高
  (w, _):  5 次
  (w, e):  3 次
  (e, r):  3 次
  (r, _):  3 次
  ...

  选择 ("l", "o") 进行合并 → 新 Token: "lo"

────────────────────────────────────────────────────────
第 1 轮合并后:
────────────────────────────────────────────────────────
  lo w _       × 5
  lo w e r _   × 3
  n e w e s t _× 2
  w i d e s t _× 3

词表新增: "lo" (ID=11)

────────────────────────────────────────────────────────
第 2 轮: 统计频率
────────────────────────────────────────────────────────
  (lo, w): 5+3 = 8 次  ← 最高！
  (w, _):  5 次
  ...

  选择 ("lo", "w") 进行合并 → 新 Token: "low"

────────────────────────────────────────────────────────
第 2 轮合并后:
────────────────────────────────────────────────────────
  low _        × 5
  low e r _    × 3
  n e w e s t _× 2
  w i d e s t _× 3

词表新增: "low" (ID=12)

... 继续迭代，直到词表达到目标大小 ...
```

### 2.3 算法直觉

BPE 的本质是**数据压缩**：

```
原始文本: l o w e r _ l o w e r _ l o w e r _
          (用字符表示，很长)

BPE 压缩后: low e r _ low e r _ low e r _
            (用合并后的 Token 表示，更短)

最终可能:   lower_ lower_ lower_
            (继续合并，更短)
```

出现越频繁的组合，越应该被合并成一个 Token。
这样既压缩了序列长度，又保留了有意义的子词模式。

## 3. 词表 (Vocabulary)

词表是 Token 和整数 ID 之间的映射字典：

```
词表示例:
  ID 0:  <pad>    (特殊: 填充符号)
  ID 1:  <unk>    (特殊: 未知符号)
  ID 2:  <bos>    (特殊: 序列开始)
  ID 3:  <eos>    (特殊: 序列结束)
  ID 4:  a        (字符)
  ID 5:  b        (字符)
  ...
  ID 20: he       (子词)
  ID 21: ll       (子词)
  ID 22: hello    (完整词)
  ...
```

### 3.1 特殊 Token

| Token | ID | 用途 |
|-------|-----|------|
| `<pad>` | 0 | 填充符号。不同长度的序列需要对齐时，用 `<pad>` 补齐 |
| `<unk>` | 1 | 未知符号。遇到训练时没见过的 Token，返回 `<unk>` |
| `<bos>` | 2 | 序列开始。标记一段文本的起始位置 |
| `<eos>` | 3 | 序列结束。标记一段文本的终止位置 |

### 3.2 词表大小的权衡

```
词表小 (如 1000):
  ✅ 模型 embedding 层小，参数少
  ❌ 每个 Token 信息量少，序列很长
  ❌ 推理时需要更多步骤

词表大 (如 100000):
  ✅ 每个 Token 信息量大，序列短
  ✅ 推理更快（步骤少）
  ❌ embedding 层大，参数多
  ❌ 很多 Token 训练不充分

常见选择:
  GPT-2: 50,257
  LLaMA: 32,000
  ChatGPT: ~100,000
```

## 4. 代码实现解读

### 4.1 词表管理 (vocab.py)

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

### 4.2 BPE 分词器 (tokenizer.py)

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

### 4.3 核心代码流程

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

## 5. 预分词 (Pre-tokenization)

在应用 BPE 之前，通常需要先做**预分词**：

```
原始文本: "Hello world! How are you?"

预分词:
  方法1 (简单): 按空格拆分
    → ["Hello", "world!", "How", "are", "you?"]

  方法2 (带词边界): 加 "_" 标记词尾
    → ["Hello_", "world!_", "How_", "are_", "you?_"]

  方法3 (正则表达式): 按标点、数字等拆分
    → ["Hello", " world", "!", " How", " are", " you", "?"]
```

预分词的作用：
- 避免跨词合并（"ow" 不应该从 "hello" 和 "world" 中产生）
- 标记词边界（让模型知道哪里是词的结尾）

## 6. 动手实验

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

## 7. 与真实实现的对比

| 方面 | self_vllm | 真实 LLM (如 GPT-2) |
|------|-----------|---------------------|
| BPE 实现 | 纯 Python，教学用 | Rust/C++ 高性能实现 |
| 预分词 | 简单空格分词 | 正则表达式 + Unicode 感知 |
| 词表大小 | 几十~几百 | 32K~100K |
| 字节级 BPE | 不支持 | 支持（处理任意 Unicode） |
| 特殊 Token | 4 个基础特殊 Token | 更多（对话标记等） |

> **关键区别**: 真实实现使用**字节级 BPE** (Byte-level BPE)，
> 将文本先转换为 UTF-8 字节，再在字节级别做 BPE。
> 这样可以处理任意 Unicode 字符，而不需要为每个字符单独建 Token。

## 8. 小结

- 分词器是 LLM 的"眼睛"，负责将文本转换为模型可处理的数字
- BPE 通过反复合并最频繁的字符对来构建子词词表
- 词表大小需要在序列长度和模型参数之间权衡
- 预分词防止跨词合并，标记词边界

## 下一步

- [Tutorial 03: KV Cache 详解](03_kv_cache_explained.md) —— 理解推理加速的核心技术
