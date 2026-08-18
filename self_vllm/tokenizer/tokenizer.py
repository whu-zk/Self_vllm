"""
BPE 分词器 (Byte Pair Encoding Tokenizer)

本模块从零实现一个简化版的 BPE 分词器，帮助初学者理解 LLM 是如何
将文本转换为模型可处理的 Token 序列的。

BPE 算法核心思想：
    1. 从字符级别开始（把文本拆成单个字符）
    2. 统计语料中所有相邻 Token 对的出现频率
    3. 找到出现频率最高的 Token 对，将它们合并为新 Token
    4. 重复步骤 2-3，直到词表达到目标大小

    例如：
        初始: "l" "o" "w" " " "l" "o" "w" "e" "r"
        第1轮合并: "lo" 出现 2 次（最频繁）→ 合并 "l"+"o" → "lo"
        第2轮合并: "lo w" 出现 2 次 → 合并 "lo"+"w" → "low"
        结果: "low" " " "low" "e" "r"

为什么用 BPE？
    - 不需要维护庞大的完整词表（像传统词典那样）
    - 能优雅处理未登录词（OOV）：拆成子词即可
    - 在词表大小和表达能力之间取得平衡

教学说明：
    真实 vLLM 使用 HuggingFace 的 Tokenizer（Rust 实现），
    支持 Unicode 级别的 BPE、正则表达式预分词等高级功能。
    这里的实现聚焦核心算法，去除了工程细节。
"""

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from self_vllm.tokenizer.vocab import Vocab


class BPETokenizer:
    """
    BPE 分词器：将文本转换为 Token ID 序列。

    完整流程：
        文本 → 预分词(pre-tokenize) → BPE 合并 → Token 列表 → ID 列表

    使用示例：
        >>> tokenizer = BPETokenizer()
        >>> # 第一步：用训练语料构建词表
        >>> corpus = ["hello world", "hello self vllm", "world of llm"]
        >>> tokenizer.train(corpus, vocab_size=50)
        >>> # 第二步：编码（文本 → ID 列表）
        >>> ids = tokenizer.encode("hello world")
        >>> print(ids)
        [4, 5, 6, 7]
        >>> # 第三步：解码（ID 列表 → 文本）
        >>> text = tokenizer.decode(ids)
        >>> print(text)
        'hello world'
    """

    def __init__(self):
        """
        初始化分词器。

        属性说明:
            vocab: Vocab 对象，管理 Token ↔ ID 的映射
            merges: BPE 合并规则列表，按优先级排序
                    例如 [("l", "o"), ("lo", "w"), ...]
                    排在前面的规则先执行
            merge_ranks: 合并规则的优先级字典
                        例如 {("l", "o"): 0, ("lo", "w"): 1, ...}
                        数字越小优先级越高
        """
        self.vocab = Vocab()
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}

    def train(self, corpus: List[str], vocab_size: int = 1000) -> None:
        """
        在训练语料上学习 BPE 合并规则，构建词表。

        这是分词器的"训练"过程——不是训练神经网络，而是统计语料中
        字符的组合规律，决定哪些字符应该被合并成一个 Token。

        参数:
            corpus: 训练语料，字符串列表
                    例如 ["hello world", "how are you"]
            vocab_size: 目标词表大小（包含特殊 Token）
                        越大 → Token 越接近完整单词，序列越短
                        越小 → Token 越接近单个字符，序列越长

        算法步骤:
            1. 将语料拆成字符级别的 Token 序列
            2. 统计所有相邻 Token 对的出现频率
            3. 选择频率最高的 Token 对，合并为新 Token
            4. 在语料中应用这个合并规则
            5. 重复 2-4，直到词表达到目标大小

        示例:
            >>> tokenizer = BPETokenizer()
            >>> tokenizer.train(["hello", "world"], vocab_size=20)
        """
        # ============================================================
        # 步骤 1: 预分词 (Pre-tokenization)
        # 将文本拆成单词级别，用 "_" 标记词边界
        # 例如 "hello world" → ["hello_", "world_"]
        # ============================================================
        pre_tokenized = []
        for text in corpus:
            # 按空白字符分词，并在每个词末尾添加 "_" 标记词边界
            words = text.lower().strip().split()
            tokens = [word + "_" for word in words]
            pre_tokenized.extend(tokens)

        # ============================================================
        # 步骤 2: 初始化字符级词表
        # 先收集所有出现过的字符，加入词表
        # ============================================================
        # 收集所有唯一字符
        all_chars = set()
        for token in pre_tokenized:
            all_chars.update(token)

        # 将每个字符加入词表
        for char in sorted(all_chars):
            self.vocab.add_token(char)

        # ============================================================
        # 步骤 3: 将预分词结果拆成字符列表
        # 例如 "hello_" → ["h", "e", "l", "l", "o", "_"]
        # ============================================================
        # 每个"词"用字符列表表示
        word_char_lists: List[List[str]] = []
        for token in pre_tokenized:
            word_char_lists.append(list(token))

        # 记录每个"词"的出现频率（用于加权统计）
        word_freq: Dict[str, int] = Counter(pre_tokenized)

        # ============================================================
        # 步骤 4: 迭代学习合并规则
        # 每次找到频率最高的相邻 Token 对，合并它们
        # ============================================================
        num_merges = vocab_size - len(self.vocab)

        for merge_step in range(num_merges):
            # --- 4a: 统计所有相邻 Token 对的出现频率 ---
            pair_freq: Dict[Tuple[str, str], int] = defaultdict(int)

            for word_chars, freq in zip(word_char_lists, 
                                         [word_freq["".join(wc)] for wc in word_char_lists]):
                for i in range(len(word_chars) - 1):
                    pair = (word_chars[i], word_chars[i + 1])
                    pair_freq[pair] += freq

            # 如果没有可合并的 Token 对了，提前结束
            if not pair_freq:
                break

            # --- 4b: 找到频率最高的 Token 对 ---
            best_pair = max(pair_freq, key=pair_freq.get)
            best_freq = pair_freq[best_pair]

            # 如果最高频率为 0，说明没有更多可合并的了
            if best_freq <= 0:
                break

            # --- 4c: 创建新的合并 Token ---
            new_token = best_pair[0] + best_pair[1]
            self.vocab.add_token(new_token)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = merge_step

            # --- 4d: 在语料中应用这个合并规则 ---
            new_word_char_lists = []
            for word_chars in word_char_lists:
                new_chars = []
                i = 0
                while i < len(word_chars):
                    # 检查当前位置是否匹配最佳合并对
                    if (i < len(word_chars) - 1 and 
                            word_chars[i] == best_pair[0] and 
                            word_chars[i + 1] == best_pair[1]):
                        # 合并！
                        new_chars.append(new_token)
                        i += 2
                    else:
                        new_chars.append(word_chars[i])
                        i += 1
                new_word_char_lists.append(new_chars)

            word_char_lists = new_word_char_lists

    def _pre_tokenize(self, text: str) -> List[str]:
        """
        预分词：将文本拆分为单词列表，并标记词边界。

        参数:
            text: 输入文本

        返回:
            带词边界标记的单词列表

        示例:
            >>> tokenizer = BPETokenizer()
            >>> tokenizer._pre_tokenize("hello world")
            ['hello_', 'world_']
        """
        words = text.lower().strip().split()
        return [word + "_" for word in words]

    def _apply_bpe(self, word_chars: List[str]) -> List[str]:
        """
        对一个词的字符序列应用 BPE 合并规则。

        按照训练时学到的合并规则优先级，从左到右依次合并。

        参数:
            word_chars: 字符列表，例如 ["h", "e", "l", "l", "o", "_"]

        返回:
            合并后的 Token 列表，例如 ["he", "ll", "o_"]

        算法:
            1. 遍历所有相邻 Token 对
            2. 找到优先级最高（rank 最小）的可合并对
            3. 执行合并
            4. 重复，直到没有可合并的对

        示例:
            假设合并规则为: ("l", "o") rank=0, ("lo", "w") rank=1
            输入: ["l", "o", "w"]
            第1步: ("l", "o") 优先级最高 → ["lo", "w"]
            第2步: ("lo", "w") 优先级最高 → ["low"]
            输出: ["low"]
        """
        # 如果没有合并规则，直接返回字符列表
        if not self.merge_ranks:
            return word_chars

        # 不断合并，直到没有可合并的对
        while len(word_chars) >= 2:
            # 找到当前序列中优先级最高的可合并对
            best_pair_idx = -1
            best_rank = float("inf")

            for i in range(len(word_chars) - 1):
                pair = (word_chars[i], word_chars[i + 1])
                if pair in self.merge_ranks:
                    rank = self.merge_ranks[pair]
                    if rank < best_rank:
                        best_rank = rank
                        best_pair_idx = i

            # 如果没有可合并的对，结束
            if best_pair_idx == -1:
                break

            # 执行合并
            merged_token = word_chars[best_pair_idx] + word_chars[best_pair_idx + 1]
            word_chars = (
                word_chars[:best_pair_idx] 
                + [merged_token] 
                + word_chars[best_pair_idx + 2:]
            )

        return word_chars

    def encode(self, text: str) -> List[int]:
        """
        将文本编码为 Token ID 列表。

        完整流程:
            文本 → 预分词 → BPE 合并 → Token 列表 → 查词表 → ID 列表

        参数:
            text: 输入文本

        返回:
            Token ID 列表

        示例:
            >>> tokenizer = BPETokenizer()
            >>> tokenizer.train(["hello world", "hello self"], vocab_size=30)
            >>> tokenizer.encode("hello world")
            [7, 8, 9, 10]  # 具体 ID 取决于训练结果
        """
        # 步骤 1: 预分词
        words = self._pre_tokenize(text)

        # 步骤 2: 对每个词应用 BPE 合并
        all_tokens = []
        for word in words:
            word_chars = list(word)
            merged_tokens = self._apply_bpe(word_chars)
            all_tokens.extend(merged_tokens)

        # 步骤 3: 将 Token 转换为 ID
        token_ids = [self.vocab.get_id(token) for token in all_tokens]

        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """
        将 Token ID 列表解码为文本。

        流程:
            ID 列表 → Token 列表 → 拼接 → 去除词边界标记 → 文本

        参数:
            token_ids: Token ID 列表

        返回:
            解码后的文本

        示例:
            >>> tokenizer = BPETokenizer()
            >>> tokenizer.train(["hello world"], vocab_size=30)
            >>> ids = tokenizer.encode("hello world")
            >>> tokenizer.decode(ids)
            'hello world'
        """
        # 步骤 1: 将 ID 转换回 Token
        tokens = [self.vocab.get_token(tid) for tid in token_ids]

        # 步骤 2: 拼接所有 Token
        merged = "".join(tokens)

        # 步骤 3: 将词边界标记 "_" 替换为空格
        # 注意：这里用 "_" + 空格 来分隔单词
        text = merged.replace("_", " ").strip()

        return text

    def encode_with_tokens(self, text: str) -> List[str]:
        """
        编码并返回 Token 字符串列表（而非 ID）。

        用于调试和可视化，可以看到文本被拆分成了哪些 Token。

        参数:
            text: 输入文本

        返回:
            Token 字符串列表

        示例:
            >>> tokenizer = BPETokenizer()
            >>> tokenizer.train(["hello world"], vocab_size=30)
            >>> tokenizer.encode_with_tokens("hello world")
            ['he', 'll', 'o_', 'wo', 'rl', 'd_']
        """
        words = self._pre_tokenize(text)
        all_tokens = []
        for word in words:
            word_chars = list(word)
            merged_tokens = self._apply_bpe(word_chars)
            all_tokens.extend(merged_tokens)
        return all_tokens

    def get_vocab_size(self) -> int:
        """返回词表大小"""
        return len(self.vocab)

    def get_merges(self) -> List[Tuple[str, str]]:
        """返回所有 BPE 合并规则"""
        return self.merges.copy()

    def save(self, dirpath: str) -> None:
        """
        保存分词器到指定目录。

        保存内容:
            - vocab.txt: 词表文件
            - merges.txt: 合并规则文件

        参数:
            dirpath: 保存目录路径
        """
        import os
        os.makedirs(dirpath, exist_ok=True)

        # 保存词表
        self.vocab.save(os.path.join(dirpath, "vocab.txt"))

        # 保存合并规则
        with open(os.path.join(dirpath, "merges.txt"), "w", encoding="utf-8") as f:
            for pair in self.merges:
                f.write(f"{pair[0]}\t{pair[1]}\n")

    @classmethod
    def load(cls, dirpath: str) -> "BPETokenizer":
        """
        从目录加载分词器。

        参数:
            dirpath: 分词器目录路径（包含 vocab.txt 和 merges.txt）

        返回:
            加载完成的 BPETokenizer 实例
        """
        import os

        tokenizer = cls()

        # 加载词表
        vocab_path = os.path.join(dirpath, "vocab.txt")
        tokenizer.vocab = Vocab.load(vocab_path)

        # 加载合并规则
        merges_path = os.path.join(dirpath, "merges.txt")
        if os.path.exists(merges_path):
            with open(merges_path, "r", encoding="utf-8") as f:
                for rank, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) == 2:
                        pair = (parts[0], parts[1])
                        tokenizer.merges.append(pair)
                        tokenizer.merge_ranks[pair] = rank

        return tokenizer

    def __repr__(self) -> str:
        """友好的字符串表示"""
        return (
            f"BPETokenizer(vocab_size={self.get_vocab_size()}, "
            f"num_merges={len(self.merges)})"
        )
