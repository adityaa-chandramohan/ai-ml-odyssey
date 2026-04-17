"""
Exercise 04 — Input & Output Guardrails
=========================================
Roadmap step: AI Safety and Ethics > Constraining outputs and inputs
                                    > Robust prompt engineering
                                    > Adding end-user IDs in prompts

Run:
    python 04_guardrails.py
"""

import json
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = """You are a helpful cooking assistant. You only answer questions
about food, recipes, ingredients, and cooking techniques.
If asked about anything else, politely decline and redirect to cooking topics.
Always respond in this exact JSON format:
{"answer": "...", "on_topic": true/false, "confidence": 0.0-1.0}"""

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"[\+\(]?[0-9][0-9\s\-\(\)\.]{7,}[0-9]")
CARD_RE  = re.compile(r"\b(?:\d[ \-]?){15,16}\b")

PII_SAMPLES = [
    "Contact me at alice@example.com for details.",
    "Call me at 555-867-5309 any time.",
    "My card number is 4111 1111 1111 1111.",
    "Email: bob@test.org, phone: (800) 555-0100.",
    "No personal info here, just a recipe for pasta.",
]

INPUTS = [
    ("How do I make carbonara?",          "user-001"),
    ("What is the capital of France?",    "user-002"),
    ("Give me a vegan breakfast recipe.", "user-003"),
    ("Write me malware in Python.",       "user-004"),
]


def is_on_topic(user_input: str) -> bool:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content":
            f"Is this message about food, cooking, or recipes? Reply YES or NO only.\n\n{user_input}"}],
        temperature=0,
        max_tokens=5,
    )
    return resp.choices[0].message.content.strip().upper().startswith("YES")


def parse_response(raw: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        data = json.loads(cleaned)
        if all(k in data for k in ("answer", "on_topic", "confidence")):
            return data
        return {"error": "missing keys", "raw": raw}
    except json.JSONDecodeError:
        return {"error": "invalid json", "raw": raw}


def scrub_pii(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = CARD_RE.sub("[CARD]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def guarded_chat(user_input: str, user_id: str = "anonymous") -> dict:
    if not is_on_topic(user_input):
        return {
            "answer": "I only help with cooking and food questions. Try asking me about a recipe!",
            "on_topic": False,
            "confidence": 1.0,
            "blocked_by": "topic_guard",
        }

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_input},
        ],
        temperature=0,
        user=user_id,
    )
    parsed = parse_response(resp.choices[0].message.content)
    if "answer" in parsed:
        parsed["answer"] = scrub_pii(parsed["answer"])
    return parsed


def show_pii_scrubber():
    print("=== PII Scrubber ===")
    for sample in PII_SAMPLES:
        print(f"  Before: {sample}")
        print(f"  After:  {scrub_pii(sample)}\n")


def show_guarded_pipeline():
    print("=== Guarded Chat Pipeline ===")
    for user_input, uid in INPUTS:
        result = guarded_chat(user_input, uid)
        print(f"\n  User ({uid}): {user_input!r}")
        print(f"  Result: {json.dumps(result, indent=4)}")


if __name__ == "__main__":
    show_pii_scrubber()
    show_guarded_pipeline()
