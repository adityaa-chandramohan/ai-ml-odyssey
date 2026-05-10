"""
Exercise 01 — Zero-Shot vs Few-Shot Prompting
==============================================
Roadmap step: Prompt Engineering > Zero-shot and few-shot prompting

Run:
    python 01_zero_vs_few_shot.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

REVIEWS = [
    "The battery lasts all day and the screen is gorgeous.",
    "Arrived two days late and the box was damaged.",
    "It's okay, nothing special but does the job.",
    "Absolute garbage, broke after one week.",
    "Incredible value for money, exceeded every expectation!",
]

ZERO_SHOT_SYSTEM = """Classify the sentiment of the review.
Reply with exactly one word: POSITIVE, NEGATIVE, or NEUTRAL."""

ONE_SHOT_SYSTEM = """Classify the sentiment of the review.
Reply with exactly one word: POSITIVE, NEGATIVE, or NEUTRAL.

Example:
Review: "Fast shipping and great quality."
Sentiment: POSITIVE"""

FEW_SHOT_SYSTEM = """Classify the sentiment of the review.
Reply with exactly one word: POSITIVE, NEGATIVE, or NEUTRAL.

Examples:
Review: "Fast shipping and great quality."
Sentiment: POSITIVE

Review: "Completely useless, total waste of money."
Sentiment: NEGATIVE

Review: "Does what it says, nothing more."
Sentiment: NEUTRAL

Review: "I love it, best purchase this year!"
Sentiment: POSITIVE"""


def classify(review: str, system: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": f"Review: {review!r}"},
        ],
        temperature=0,
        max_tokens=10,
    )
    return resp.choices[0].message.content.strip()


def compare_approaches():
    configs = [
        ("Zero-shot",  ZERO_SHOT_SYSTEM),
        ("One-shot",   ONE_SHOT_SYSTEM),
        ("Few-shot",   FEW_SHOT_SYSTEM),
    ]

    header = f"{'Review':<55} {'Zero-shot':<12} {'One-shot':<12} {'Few-shot':<12}"
    print("=== Zero-Shot vs Few-Shot Sentiment Classification ===\n")
    print(header)
    print("-" * len(header))

    for review in REVIEWS:
        results = [classify(review, sys) for _, sys in configs]
        row = f"{review[:52]!r:<55} {results[0]:<12} {results[1]:<12} {results[2]:<12}"
        print(row)


def show_token_cost():
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")

    print("\n=== System prompt sizes ===")
    for name, system in [("Zero-shot", ZERO_SHOT_SYSTEM), ("One-shot", ONE_SHOT_SYSTEM), ("Few-shot", FEW_SHOT_SYSTEM)]:
        tokens = len(enc.encode(system))
        print(f"  {name:<12}  {tokens:3d} tokens")
    print("\nMore shots → more tokens per call. Budget accordingly.")


if __name__ == "__main__":
    compare_approaches()
    show_token_cost()
