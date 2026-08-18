"""
示例 01: 基础推理流程

本示例演示 LLM 推理的最基本流程：
    文本 → 分词器编码 → Token ID → 分词器解码 → 文本

对应教程:
    - tutorials/01_llm_inference_basics.md
    - tutorials/02_tokenizer_deep_dive.md

运行方式:
    python examples/01_basic_inference.py
"""

import os
import sys

# 将项目根目录加入 Python 路径（这样无需 pip install 也能运行）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from self_vllm.tokenizer import BPETokenizer, Vocab


def demo_vocab():
    """演示 1: 词表的基本用法"""
    print("=" * 60)
    print("演示 1: 词表 (Vocabulary)")
    print("=" * 60)

    # 创建词表
    vocab = Vocab()
    print(f"\n初始词表: {vocab}")
    print(f"  包含 4 个特殊 Token: <pad>, <unk>, <bos>, <eos>")

    # 添加 Token
    words = ["hello", "world", "self", "vllm", "llm", "is", "great"]
    print(f"\n添加 Token: {words}")
    for word in words:
        token_id = vocab.add_token(word)
        print(f"  '{word}' → ID {token_id}")

    print(f"\n最终词表: {vocab}")
    print(f"  词表大小: {len(vocab)}")

    # 查询
    print(f"\n查询测试:")
    print(f"  'hello' 的 ID: {vocab.get_id('hello')}")
    print(f"  ID 5 对应的 Token: '{vocab.get_token(5)}'")
    print(f"  'unknown' 的 ID: {vocab.get_id('unknown')}  (返回 <unk> 的 ID)")


def demo_tokenizer_train():
    """演示 2: 训练分词器"""
    print("\n" + "=" * 60)
    print("演示 2: 训练 BPE 分词器")
    print("=" * 60)

    # 准备训练语料
    corpus = [
        "hello world",
        "hello self vllm",
        "world of llm",
        "hello llm world",
        "self vllm is great",
        "llm inference is fast",
        "world hello self",
        "great llm hello",
    ]

    print(f"\n训练语料 ({len(corpus)} 条):")
    for text in corpus:
        print(f"  - \"{text}\"")

    # 训练分词器
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=40)

    print(f"\n训练完成!")
    print(f"  词表大小: {tokenizer.get_vocab_size()}")
    print(f"  合并规则数: {len(tokenizer.get_merges())}")

    # 展示学到的合并规则（前 10 条）
    print(f"\n合并规则 (前 10 条，按优先级排序):")
    for i, (a, b) in enumerate(tokenizer.get_merges()[:10]):
        print(f"  优先级 {i}: '{a}' + '{b}' → '{a}{b}'")


def demo_encode_decode():
    """演示 3: 编码与解码"""
    print("\n" + "=" * 60)
    print("演示 3: 编码与解码")
    print("=" * 60)

    # 训练分词器
    corpus = [
        "hello world",
        "hello self vllm",
        "world of llm",
        "hello llm world",
        "self vllm is great",
    ]
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=40)

    # 测试文本
    test_texts = [
        "hello world",
        "self vllm",
        "hello llm",
    ]

    for text in test_texts:
        print(f"\n输入文本: \"{text}\"")

        # 编码
        token_ids = tokenizer.encode(text)
        tokens = tokenizer.encode_with_tokens(text)

        print(f"  Token 字符串: {tokens}")
        print(f"  Token IDs:    {token_ids}")

        # 解码
        decoded = tokenizer.decode(token_ids)
        print(f"  解码结果:     \"{decoded}\"")

        # 验证
        assert decoded == text, f"解码失败! 期望 '{text}', 得到 '{decoded}'"
        print(f"  ✅ 编解码一致!")


def demo_vocab_size_effect():
    """演示 4: 词表大小对分词结果的影响"""
    print("\n" + "=" * 60)
    print("演示 4: 词表大小的影响")
    print("=" * 60)

    corpus = [
        "hello world",
        "hello self vllm",
        "world of llm",
        "hello llm world",
        "self vllm is great",
        "llm inference is fast",
    ]

    text = "hello world"
    print(f"\n测试文本: \"{text}\"")
    print(f"\n不同词表大小下的分词结果:")
    print(f"{'词表大小':>10} | {'Tokens':<30} | {'Token 数量'}")
    print("-" * 60)

    for vocab_size in [10, 15, 20, 30, 50]:
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=vocab_size)
        tokens = tokenizer.encode_with_tokens(text)
        token_count = len(tokens)
        print(f"{vocab_size:>10} | {str(tokens):<30} | {token_count}")

    print(f"\n结论: 词表越大 → Token 越完整 → 序列越短 → 推理越快")
    print(f"      但词表过大 → 模型参数增加 → 训练不充分")


if __name__ == "__main__":
    print("🚀 self_vllm 基础推理示例")
    print("=" * 60)
    print("本示例演示 LLM 推理的基础流程:")
    print("  文本 → 分词(Tokenize) → Token IDs → 解码(Detokenize) → 文本")
    print()

    demo_vocab()
    demo_tokenizer_train()
    demo_encode_decode()
    demo_vocab_size_effect()

    print("\n" + "=" * 60)
    print("✅ 所有演示完成!")
    print("=" * 60)
    print("\n下一步:")
    print("  - 阅读 tutorials/01_llm_inference_basics.md 了解推理全流程")
    print("  - 阅读 tutorials/02_tokenizer_deep_dive.md 深入理解分词器")
    print("  - 运行 examples/02_paged_attention_demo.py 了解内存管理")
