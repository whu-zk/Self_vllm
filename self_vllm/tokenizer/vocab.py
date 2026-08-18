"""
词表管理模块 (Vocabulary Management)

本模块实现词表的核心功能：
- Token（词元）与 ID（整数编号）之间的双向映射
- 特殊 Token 的管理（<pad>, <unk>, <bos>, <eos>）
- 词表的动态扩展（添加新 Token）

为什么需要词表？
    神经网络只能处理数字，不能直接处理文本。
    词表的作用就是建立一个"文本 ↔ 数字"的字典。

    例如：
        "hello" → 1523
        "world" → 2847
        1523    → "hello"
        2847    → "world"

教学说明：
    真实 vLLM 使用 HuggingFace Tokenizer 的词表格式（JSON/protobuf）。
    这里我们用最直观的 Python 字典实现，便于理解核心概念。
"""

from typing import Dict, List, Optional


class Vocab:
    """
    词表类：管理 Token 和 ID 之间的映射关系。

    核心数据结构：
        token_to_id: Dict[str, int]   —— "hello" → 1523
        id_to_token: Dict[int, str]   —— 1523 → "hello"

    特殊 Token：
        <pad>  —— 填充符号，用于将不同长度的序列对齐到相同长度
        <unk>  —— 未知符号，遇到词表中不存在的 Token 时返回
        <bos>  —— 起始符号 (Begin of Sequence)，标记序列的开始
        <eos>  —— 结束符号 (End of Sequence)，标记序列的结束

    使用示例：
        >>> vocab = Vocab()
        >>> vocab.add_token("hello")
        4  # 返回分配的 ID（前 4 个是特殊 Token）
        >>> vocab.get_id("hello")
        4
        >>> vocab.get_token(4)
        'hello'
    """

    # ============================================================
    # 特殊 Token 定义
    # 这些 Token 不对应任何实际文本，而是承担特殊的语义功能
    # ============================================================
    PAD_TOKEN = "<pad>"   # 填充符号
    UNK_TOKEN = "<unk>"   # 未知符号
    BOS_TOKEN = "<bos>"   # 序列开始符号
    EOS_TOKEN = "<eos>"   # 序列结束符号

    # 特殊 Token 的固定 ID（总是排在最前面）
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self):
        """
        初始化词表。

        创建时会预先注册 4 个特殊 Token，它们的 ID 固定为 0~3。
        之后添加的普通 Token 从 ID=4 开始编号。
        """
        # 双向映射表
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}

        # 注册特殊 Token（必须在最前面，保证 ID 固定）
        special_tokens = [
            (self.PAD_TOKEN, self.PAD_ID),
            (self.UNK_TOKEN, self.UNK_ID),
            (self.BOS_TOKEN, self.BOS_ID),
            (self.EOS_TOKEN, self.EOS_ID),
        ]

        for token, token_id in special_tokens:
            self._token_to_id[token] = token_id
            self._id_to_token[token_id] = token

        # 记录当前可用的下一个 ID
        # 从 4 开始，因为 0~3 已经被特殊 Token 占用
        self._next_id = 4

    def add_token(self, token: str) -> int:
        """
        向词表中添加一个新 Token，并分配一个唯一的 ID。

        参数:
            token: 要添加的 Token 字符串（例如 "hello", "world"）

        返回:
            分配给该 Token 的整数 ID

        注意:
            - 如果 Token 已存在于词表中，不会重复添加，直接返回已有 ID
            - 新 Token 的 ID 是递增的（4, 5, 6, ...）

        示例:
            >>> vocab = Vocab()
            >>> vocab.add_token("hello")
            4
            >>> vocab.add_token("world")
            5
            >>> vocab.add_token("hello")  # 已存在，不重复
            4
        """
        # 如果 Token 已经存在，直接返回已有 ID（不重复添加）
        if token in self._token_to_id:
            return self._token_to_id[token]

        # 分配新 ID 并更新双向映射
        token_id = self._next_id
        self._token_to_id[token] = token_id
        self._id_to_token[token_id] = token
        self._next_id += 1

        return token_id

    def get_id(self, token: str) -> int:
        """
        根据 Token 获取对应的 ID。

        参数:
            token: Token 字符串

        返回:
            对应的整数 ID；如果 Token 不在词表中，返回 <unk> 的 ID (1)

        示例:
            >>> vocab = Vocab()
            >>> vocab.add_token("hello")
            4
            >>> vocab.get_id("hello")
            4
            >>> vocab.get_id("unknown_word")  # 未知 Token
            1  # 返回 <unk> 的 ID
        """
        return self._token_to_id.get(token, self.UNK_ID)

    def get_token(self, token_id: int) -> str:
        """
        根据 ID 获取对应的 Token。

        参数:
            token_id: 整数 ID

        返回:
            对应的 Token 字符串；如果 ID 无效，返回 <unk>

        示例:
            >>> vocab = Vocab()
            >>> vocab.add_token("hello")
            4
            >>> vocab.get_token(4)
            'hello'
            >>> vocab.get_token(999)  # 无效 ID
            '<unk>'
        """
        return self._id_to_token.get(token_id, self.UNK_TOKEN)

    def __len__(self) -> int:
        """
        返回词表大小（包含特殊 Token）。

        示例:
            >>> vocab = Vocab()
            >>> len(vocab)
            4  # 只有 4 个特殊 Token
            >>> vocab.add_token("hello")
            4
            >>> len(vocab)
            5
        """
        return len(self._token_to_id)

    def __contains__(self, token: str) -> bool:
        """
        检查 Token 是否在词表中。

        示例:
            >>> vocab = Vocab()
            >>> vocab.add_token("hello")
            4
            >>> "hello" in vocab
            True
            >>> "world" in vocab
            False
        """
        return token in self._token_to_id

    def get_all_tokens(self) -> List[str]:
        """
        返回词表中所有 Token 的列表（按 ID 排序）。

        返回:
            Token 列表，索引即为 ID

        示例:
            >>> vocab = Vocab()
            >>> vocab.add_token("hello")
            4
            >>> vocab.add_token("world")
            5
            >>> vocab.get_all_tokens()
            ['<pad>', '<unk>', '<bos>', '<eos>', 'hello', 'world']
        """
        return [self._id_to_token[i] for i in range(len(self._id_to_token))]

    def is_special_token(self, token: str) -> bool:
        """
        判断一个 Token 是否是特殊 Token。

        特殊 Token 包括: <pad>, <unk>, <bos>, <eos>
        它们不对应实际文本内容，而是承担特殊的语义功能。

        示例:
            >>> vocab = Vocab()
            >>> vocab.is_special_token("<pad>")
            True
            >>> vocab.is_special_token("hello")
            False
        """
        return token in {
            self.PAD_TOKEN, self.UNK_TOKEN,
            self.BOS_TOKEN, self.EOS_TOKEN
        }

    def save(self, filepath: str) -> None:
        """
        将词表保存到文件。

        文件格式：每行一个 "ID\\tToken" 的记录。

        参数:
            filepath: 保存路径

        示例文件内容:
            0\t<pad>
            1\t<unk>
            2\t<bos>
            3\t<eos>
            4\thello
            5\tworld
        """
        with open(filepath, "w", encoding="utf-8") as f:
            for token_id in sorted(self._id_to_token.keys()):
                token = self._id_to_token[token_id]
                f.write(f"{token_id}\t{token}\n")

    @classmethod
    def load(cls, filepath: str) -> "Vocab":
        """
        从文件加载词表。

        参数:
            filepath: 词表文件路径（格式同 save 方法）

        返回:
            加载完成的 Vocab 实例
        """
        vocab = cls()

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 格式: ID\tToken
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                token_id = int(parts[0])
                token = parts[1]

                # 跳过特殊 Token（已在 __init__ 中注册）
                if vocab.is_special_token(token):
                    continue

                # 添加普通 Token
                vocab._token_to_id[token] = token_id
                vocab._id_to_token[token_id] = token
                vocab._next_id = max(vocab._next_id, token_id + 1)

        return vocab

    def __repr__(self) -> str:
        """友好的字符串表示"""
        return f"Vocab(size={len(self)}, special_tokens=4)"
