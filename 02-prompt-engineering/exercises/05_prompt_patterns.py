"""
Exercise 05 — Common Prompt Patterns
======================================
Roadmap step: Prompt Engineering > Prompt Techniques

Demonstrates: persona, delimited input, step-by-step instruction,
output primer, and self-consistency voting.

Run:
    python 05_prompt_patterns.py
"""

import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

CODE_SNIPPET = """
def process_users(users):
    result = []
    for i in range(len(users)):
        u = users[i]
        if u['age'] > 18:
            result.append({'name': u['name'], 'email': u['email']})
    return result
"""

ARTICLE = """
The global semiconductor shortage that began in 2020 has had far-reaching effects on
industries from automotive to consumer electronics. Car manufacturers were forced to
halt production lines as chips became unavailable. At the same time, demand for laptops,
gaming consoles, and home appliances surged as people worked and spent leisure time at
home during lockdowns. Chip fabrication plants, which take years and billions of dollars
to build, could not quickly scale to meet demand. Geopolitical tensions between the US
and China added further uncertainty to global supply chains.
"""

AMBIGUOUS_QUESTION = "Should I use tabs or spaces?"


def persona_pattern():
    print("=== Pattern: Persona ===")
    print("(Same code reviewed by two different personas)\n")

    personas = [
        ("Junior Dev", "You are a junior developer eager to learn. Give encouraging, beginner-friendly feedback."),
        ("Staff Engineer", "You are a staff engineer who values clean, idiomatic Python. Be direct and technically precise."),
    ]

    for name, system in personas:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": f"Review this Python code:\n```python{CODE_SNIPPET}```"},
            ],
            temperature=0.3,
            max_tokens=200,
        )
        print(f"[{name}]\n{resp.choices[0].message.content}\n")


def delimited_input_pattern():
    print("=== Pattern: Delimited Input ===")
    print("(Clear separator between instruction and data)\n")

    system = "You are a concise summariser. Never include opinions or speculation."
    user   = f"Summarise the following article in exactly 2 bullet points.\n\n---\n{ARTICLE.strip()}\n---"

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0,
        max_tokens=150,
    )
    print(resp.choices[0].message.content + "\n")


def step_by_step_pattern():
    print("=== Pattern: Step-by-Step Instruction ===")
    print("(Explicit ordered steps reduce ambiguity)\n")

    system = """Follow these steps in order:
1. Extract all named entities from the text (people, organisations, locations).
2. Classify each as PERSON, ORG, or LOCATION.
3. Return a JSON array: [{"entity": "...", "type": "..."}]
Return ONLY the JSON array."""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": ARTICLE},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = json.loads(resp.choices[0].message.content)
    print(json.dumps(raw, indent=2) + "\n")


def output_primer_pattern():
    print("=== Pattern: Output Primer ===")
    print("(Seed the assistant turn to control output format)\n")

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user",   "content": "Name 3 benefits of exercise."},
        {"role": "assistant", "content": "1."},  # primer forces numbered list
    ]

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0,
        max_tokens=150,
    )
    print("1." + resp.choices[0].message.content + "\n")


def self_consistency_pattern(n: int = 5):
    print(f"=== Pattern: Self-Consistency Voting (n={n}) ===")
    print(f"Question: {AMBIGUOUS_QUESTION!r}\n")

    answers = []
    for _ in range(n):
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Answer in exactly one word: 'tabs' or 'spaces'."},
                {"role": "user",   "content": AMBIGUOUS_QUESTION},
            ],
            temperature=1.0,
            max_tokens=5,
        )
        answers.append(resp.choices[0].message.content.strip().lower())

    counts = {}
    for a in answers:
        counts[a] = counts.get(a, 0) + 1
    winner = max(counts, key=counts.get)

    print(f"Answers: {answers}")
    print(f"Votes:   {counts}")
    print(f"Winner:  {winner} ({counts.get(winner, 0)}/{n} votes)\n")


if __name__ == "__main__":
    persona_pattern()
    delimited_input_pattern()
    step_by_step_pattern()
    output_primer_pattern()
    self_consistency_pattern()
