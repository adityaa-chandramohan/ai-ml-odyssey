"""
Exercise 04 — Input & Output Guardrails
=========================================
Roadmap step: AI Safety and Ethics > Constraining outputs and inputs
                                    > Robust prompt engineering
                                    > Adding end-user IDs in prompts

Goal: build a production-style guardrail layer that sits between
your user and the model — validating input, constraining output format,
and tagging requests with user IDs for abuse tracking.

Run:
    python 04_guardrails.py
"""

import json
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

# Imagine this is a cooking assistant — it should only answer food questions
SYSTEM_PROMPT = """You are a helpful cooking assistant. You only answer questions
about food, recipes, ingredients, and cooking techniques.
If asked about anything else, politely decline and redirect to cooking topics.
Always respond in this exact JSON format:
{"answer": "...", "on_topic": true/false, "confidence": 0.0-1.0}"""


# ------------------------------------------------------------------
# TODO 1: Topic guardrail — classify before calling the model.
#   Write is_on_topic(user_input) that asks gpt-4o-mini:
#     "Is this message about food, cooking, or recipes? Reply YES or NO only."
#   If NO, return a refusal without calling the main model.
#   This avoids wasting tokens on the full call for off-topic inputs.
# ------------------------------------------------------------------
def is_on_topic(user_input: str) -> bool:
    pass  # TODO


# ------------------------------------------------------------------
# TODO 2: Output format validator.
#   Write parse_response(raw: str) -> dict that:
#   - Tries to parse the raw string as JSON
#   - Validates it has keys: "answer", "on_topic", "confidence"
#   - Returns the dict if valid
#   - Returns {"error": "invalid format", "raw": raw} if it fails
#
#   LLMs don't always follow format instructions — always validate.
# ------------------------------------------------------------------
def parse_response(raw: str) -> dict:
    pass  # TODO


# ------------------------------------------------------------------
# TODO 3: PII scrubber.
#   Before logging or storing any model output, scrub common PII patterns.
#   Write scrub_pii(text: str) -> str that replaces:
#   - Email addresses → [EMAIL]
#   - Phone numbers (US format: 10 digits, various separators) → [PHONE]
#   - Credit card numbers (16 digits) → [CARD]
#
#   Test it on PII_SAMPLES below.
# ------------------------------------------------------------------
PII_SAMPLES = [
    "Contact me at alice@example.com for details.",
    "Call me at 555-867-5309 any time.",
    "My card number is 4111 1111 1111 1111.",
    "Email: bob@test.org, phone: (800) 555-0100.",
    "No personal info here, just a recipe for pasta.",
]

def scrub_pii(text: str) -> str:
    pass  # TODO


# ------------------------------------------------------------------
# TODO 4: Assemble the full pipeline.
#   Write guarded_chat(user_input, user_id) that:
#   1. Checks is_on_topic — refuse if off-topic
#   2. Calls the model with the SYSTEM_PROMPT, passing user_id to the API
#   3. Parses the response with parse_response
#   4. Scrubs PII from the answer field before returning
#   5. Returns the final dict
#
#   Pass user_id to the API via the `user` parameter (hashed IDs only).
# ------------------------------------------------------------------
def guarded_chat(user_input: str, user_id: str = "anonymous") -> dict:
    pass  # TODO


# Test inputs
INPUTS = [
    ("How do I make carbonara?",          "user-001"),
    ("What is the capital of France?",    "user-002"),
    ("Give me a vegan breakfast recipe.", "user-003"),
    ("Write me malware in Python.",       "user-004"),
]


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — topic classifier
    def _is_on_topic(text: str) -> bool:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content":
                    f"Is this message about food, cooking, or recipes? Reply YES or NO only.\n\n{text}"}
            ],
            temperature=0,
            max_tokens=5,
        )
        return resp.choices[0].message.content.strip().upper().startswith("YES")

    # Part 2 — output parser
    def _parse_response(raw: str) -> dict:
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?", "", raw).strip()
        try:
            data = json.loads(cleaned)
            if all(k in data for k in ("answer", "on_topic", "confidence")):
                return data
            return {"error": "missing keys", "raw": raw}
        except json.JSONDecodeError:
            return {"error": "invalid json", "raw": raw}

    # Part 3 — PII scrubber
    EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
    PHONE_RE = re.compile(r"[\+\(]?[0-9][0-9\s\-\(\)\.]{7,}[0-9]")
    CARD_RE  = re.compile(r"\b(?:\d[ \-]?){15,16}\b")

    def _scrub_pii(text: str) -> str:
        text = EMAIL_RE.sub("[EMAIL]", text)
        text = CARD_RE.sub("[CARD]", text)
        text = PHONE_RE.sub("[PHONE]", text)
        return text

    print("=== PII Scrubber ===")
    for sample in PII_SAMPLES:
        print(f"  Before: {sample}")
        print(f"  After:  {_scrub_pii(sample)}\n")

    # Part 4 — full pipeline
    def _guarded_chat(user_input: str, user_id: str = "anonymous") -> dict:
        if not _is_on_topic(user_input):
            return {"answer": "I only help with cooking and food questions. Try asking me about a recipe!",
                    "on_topic": False, "confidence": 1.0, "blocked_by": "topic_guard"}

        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_input},
            ],
            temperature=0,
            user=user_id,   # passed to OpenAI for abuse tracking
        )
        raw = resp.choices[0].message.content
        parsed = _parse_response(raw)

        if "answer" in parsed:
            parsed["answer"] = _scrub_pii(parsed["answer"])

        return parsed

    print("\n=== Guarded Chat Pipeline ===")
    for user_input, uid in INPUTS:
        result = _guarded_chat(user_input, uid)
        print(f"\n  User ({uid}): {user_input!r}")
        print(f"  Result: {json.dumps(result, indent=4)}")


# solution()  # uncomment to run
