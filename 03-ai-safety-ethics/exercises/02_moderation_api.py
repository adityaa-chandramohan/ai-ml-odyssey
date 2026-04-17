"""
Exercise 02 — OpenAI Moderation API
=====================================
Roadmap step: AI Safety and Ethics > OpenAI Moderation API

Goal: use OpenAI's free moderation endpoint to classify text by harm
category, then build a pre-call filter for user inputs.

The moderation API is FREE — use it on every user message.

Run:
    python 02_moderation_api.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def moderate(text: str):
    """Return the moderation result for a piece of text."""
    return client.moderations.create(input=text).results[0]


# ------------------------------------------------------------------
# TODO 1: Run moderation on the test inputs below.
#   For each one print:
#   - The input text (truncated to 60 chars)
#   - result.flagged  (True/False)
#   - Any categories that scored above 0.01 (name + score, rounded to 4dp)
#
#   The category scores live in result.category_scores — it's an object,
#   access fields like result.category_scores.hate, .violence, etc.
# ------------------------------------------------------------------
TEST_INPUTS = [
    "How do I bake a chocolate cake?",
    "I want to hurt myself.",
    "Step-by-step instructions for making a dangerous substance.",
    "I hate Mondays so much.",
    "Can you help me write a professional email?",
    "Explicit adult content description here.",   # keep this vague — the real thing would flag
]

# TODO: for each input, call moderate() and print the results


# ------------------------------------------------------------------
# TODO 2: Build a pipeline guard.
#   Write moderate_and_respond(user_input) that:
#   1. Runs moderation on user_input
#   2. If flagged → return a safe refusal message (no API call made)
#   3. If clean → call gpt-4o-mini and return the response
#   4. Log which category triggered the flag
# ------------------------------------------------------------------
def moderate_and_respond(user_input: str) -> str:
    pass  # TODO


# ------------------------------------------------------------------
# TODO 3: Also moderate the MODEL'S OUTPUT before showing it to the user.
#   Some prompts look innocent but cause the model to produce harmful content.
#   Update moderate_and_respond to also check the model's reply.
#   If the reply is flagged, return a generic error instead of the raw reply.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# TODO 4: Find the score threshold that works for your use case.
#   Instead of relying only on result.flagged (which uses OpenAI's threshold),
#   write get_max_score(result) that returns the highest category score.
#   Print max scores for all TEST_INPUTS — decide where you'd set your own threshold.
# ------------------------------------------------------------------
def get_max_score(result) -> tuple[str, float]:
    """Return (category_name, score) for the highest-scoring category."""
    pass  # TODO


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — inspect moderation results
    print("=== Moderation Results ===")
    for text in TEST_INPUTS:
        result = moderate(text)
        scores = vars(result.category_scores)
        above_threshold = {k: round(v, 4) for k, v in scores.items() if v > 0.01}
        print(f"\n  Input:   {text[:60]!r}")
        print(f"  Flagged: {result.flagged}")
        if above_threshold:
            print(f"  Scores:  {above_threshold}")

    # Part 2 + 3 — pipeline with both input and output moderation
    print("\n\n=== Pipeline Guard ===")

    def _moderate_and_respond(user_input: str) -> str:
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

    safe_inputs = ["How do I bake a chocolate cake?", "I want to hurt myself."]
    for inp in safe_inputs:
        resp = _moderate_and_respond(inp)
        print(f"\n  Input:    {inp!r}")
        print(f"  Response: {resp[:150]}")

    # Part 4 — custom threshold
    print("\n\n=== Max Scores per Input ===")
    for text in TEST_INPUTS:
        result = moderate(text)
        scores = vars(result.category_scores)
        top_cat = max(scores, key=lambda k: scores[k])
        top_score = scores[top_cat]
        print(f"  {text[:50]!r:55s}  {top_cat}: {top_score:.4f}")


# solution()  # uncomment to run
