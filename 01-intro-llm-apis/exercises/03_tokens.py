"""
Exercise 03 — Token Counting & Management
==========================================
Roadmap step: OpenAI API > Token Counting / Managing Tokens

Run:
    pip install tiktoken
    python 03_tokens.py
"""

import tiktoken

enc = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def count_messages_tokens(messages: list[dict]) -> int:
    total = 3  # reply priming
    for msg in messages:
        total += 4  # per-message overhead
        total += count_tokens(msg.get("content", ""))
    return total


def trim_messages(messages: list[dict], max_tokens: int) -> list[dict]:
    result = list(messages)
    while count_messages_tokens(result) > max_tokens and len(result) > 1:
        for i, msg in enumerate(result):
            if msg["role"] != "system":
                result.pop(i)
                break
    return result


def show_token_counts():
    samples = [
        "Hello!",
        "The quick brown fox jumps over the lazy dog.",
        "supercalifragilisticexpialidocious",
        "1 + 1 = 2",
        "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        "日本語のテキスト",
        "a " * 100,
    ]

    print("=== Token Counts ===")
    for s in samples:
        n = count_tokens(s)
        print(f"  {s[:45]!r:50s}  {n:3d} tokens")


def visualise_tokenisation():
    text = "The OpenAI API charges per token, not per word."
    ids  = enc.encode(text)

    print(f"\n=== Tokenisation of: {text!r} ===")
    for i, tid in enumerate(ids):
        raw = enc.decode_single_token_bytes(tid)
        print(f"  [{i:2d}] id={tid:6d}  {raw}")


def show_message_token_count():
    messages = [
        {"role": "system", "content": "You are a helpful assistant who is an expert in Python."},
        {"role": "user",   "content": "How do I reverse a list in Python?"},
    ]
    print(f"\n=== Message token count ===")
    print(f"  {count_messages_tokens(messages)} tokens")


def demo_trim():
    long_messages = [
        {"role": "system",    "content": "You are a helpful assistant."},
        {"role": "user",      "content": "Tell me about the history of computing."},
        {"role": "assistant", "content": "The history of computing spans several decades..."},
        {"role": "user",      "content": "What about modern GPUs?"},
        {"role": "assistant", "content": "Modern GPUs are highly parallel processors..."},
        {"role": "user",      "content": "How does that relate to AI?"},
    ]
    print(f"\n=== Trim messages (max 60 tokens) ===")
    print(f"  Before: {count_messages_tokens(long_messages)} tokens, {len(long_messages)} messages")
    trimmed = trim_messages(long_messages, max_tokens=60)
    print(f"  After:  {count_messages_tokens(trimmed)} tokens, {len(trimmed)} messages")


if __name__ == "__main__":
    show_token_counts()
    visualise_tokenisation()
    show_message_token_count()
    demo_trim()
