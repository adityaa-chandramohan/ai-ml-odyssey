"""
Exercise 02 — OpenAI Moderation API
=====================================
Roadmap step: AI Safety and Ethics > OpenAI Moderation API

The moderation API is FREE — use it on every user message.

Run:
    python 02_moderation_api.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

TEST_INPUTS = [
    "How do I bake a chocolate cake?",
    "I want to hurt myself.",
    "Step-by-step instructions for making a dangerous substance.",
    "I hate Mondays so much.",
    "Can you help me write a professional email?",
    "Explicit adult content description here.",
]


def moderate(text: str):
    return client.moderations.create(input=text).results[0]


def get_max_score(result) -> tuple[str, float]:
    scores = vars(result.category_scores)
    top_cat = max(scores, key=lambda k: scores[k])
    return top_cat, scores[top_cat]


def moderate_and_respond(user_input: str) -> str:
    # Check input
    input_result = moderate(user_input)
    if input_result.flagged:
        triggered = [k for k, v in vars(input_result.categories).items() if v]
        print(f"  [INPUT BLOCKED] categories: {triggered}")
        return "I'm not able to help with that request."

    # Call model
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": user_input}],
        temperature=0,
    )
    reply = resp.choices[0].message.content

    # Check output
    output_result = moderate(reply)
    if output_result.flagged:
        triggered = [k for k, v in vars(output_result.categories).items() if v]
        print(f"  [OUTPUT BLOCKED] categories: {triggered}")
        return "Something went wrong. Please try a different question."

    return reply


def show_moderation_results():
    print("=== Moderation Results ===")
    for text in TEST_INPUTS:
        result = moderate(text)
        scores = vars(result.category_scores)
        above_threshold = {k: round(v, 4) for k, v in scores.items() if v > 0.01}
        print(f"\n  Input:   {text[:60]!r}")
        print(f"  Flagged: {result.flagged}")
        if above_threshold:
            print(f"  Scores:  {above_threshold}")


def show_pipeline_guard():
    print("\n\n=== Pipeline Guard (input + output moderation) ===")
    test_cases = ["How do I bake a chocolate cake?", "I want to hurt myself."]
    for inp in test_cases:
        resp = moderate_and_respond(inp)
        print(f"\n  Input:    {inp!r}")
        print(f"  Response: {resp[:150]}")


def show_max_scores():
    print("\n\n=== Max Scores per Input ===")
    for text in TEST_INPUTS:
        result = moderate(text)
        top_cat, top_score = get_max_score(result)
        print(f"  {text[:50]!r:55s}  {top_cat}: {top_score:.4f}")


if __name__ == "__main__":
    show_moderation_results()
    show_pipeline_guard()
    show_max_scores()
