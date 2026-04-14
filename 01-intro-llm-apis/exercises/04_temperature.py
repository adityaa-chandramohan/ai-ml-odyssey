"""
Exercise 04 — Temperature & Sampling Parameters
=================================================
Roadmap step: OpenAI API > Chat Completions API (parameters)

Goal: understand how temperature and max_tokens affect output,
and learn when to use deterministic vs creative settings.

Run:
    python 04_temperature.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def complete(prompt: str, temperature: float, max_tokens: int = 120) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


# ------------------------------------------------------------------
# TODO 1: Run the same creative prompt at temperatures 0.0, 0.7, and 1.5.
#   Prompt: "Write a one-sentence tagline for a coffee shop."
#
#   Call it 3 times at each temperature level (9 calls total) and
#   print all results. Observe:
#   - temp=0   → same answer every time
#   - temp=0.7 → some variation
#   - temp=1.5 → wild variation
# ------------------------------------------------------------------
CREATIVE_PROMPT = "Write a one-sentence tagline for a coffee shop."


# ------------------------------------------------------------------
# TODO 2: Run the same factual prompt at temperature 0.0 and 1.5.
#   Prompt: "What is 12 * 13?"
#   Run each 3 times. What do you notice?
#   Lesson: always use temperature=0 for tasks that need a correct answer.
# ------------------------------------------------------------------
FACTUAL_PROMPT = "What is 12 * 13? Reply with just the number."


# ------------------------------------------------------------------
# TODO 3: Demonstrate max_tokens truncation.
#   Ask: "Explain the history of the internet in detail."
#   Run with max_tokens=20 and max_tokens=200.
#   Notice how the short one cuts off mid-sentence.
# ------------------------------------------------------------------
LONG_PROMPT = "Explain the history of the internet in detail."


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — creative prompt at different temperatures
    print("=== Creative prompt — 3 runs per temperature ===")
    for temp in [0.0, 0.7, 1.5]:
        print(f"\n  temperature={temp}")
        for i in range(3):
            out = complete(CREATIVE_PROMPT, temperature=temp)
            print(f"  [{i+1}] {out.strip()}")

    # Part 2 — factual prompt
    print("\n\n=== Factual prompt (12 * 13) ===")
    for temp in [0.0, 1.5]:
        print(f"\n  temperature={temp}")
        for i in range(3):
            out = complete(FACTUAL_PROMPT, temperature=temp, max_tokens=10)
            print(f"  [{i+1}] {out.strip()}")

    # Part 3 — max_tokens truncation
    print("\n\n=== max_tokens demo ===")
    for max_tok in [20, 200]:
        out = complete(LONG_PROMPT, temperature=0.5, max_tokens=max_tok)
        print(f"\n  max_tokens={max_tok}:")
        print(f"  {out.strip()}")


# solution()  # uncomment to run
