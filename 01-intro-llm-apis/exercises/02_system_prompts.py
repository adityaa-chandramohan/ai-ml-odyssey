"""
Exercise 02 — System Prompts & Roles
======================================
Roadmap step: OpenAI API > Writing Prompts

Goal: understand how the system prompt shapes model behaviour,
and how multi-turn conversations are built with message history.

Run:
    python 02_system_prompts.py
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

USER_QUESTION = "What's the best way to learn something new?"

# ------------------------------------------------------------------
# TODO 1: Send the same user question with THREE different system prompts.
#   - Prompt A: "You are a no-nonsense drill sergeant. Be terse and direct."
#   - Prompt B: "You are a patient kindergarten teacher. Use simple words."
#   - Prompt C: "You are a Zen monk. Answer in one sentence using a metaphor."
#
# Print each system prompt label and the model's reply.
# Observe: same question, completely different answers.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# TODO 2: Build a 3-turn conversation using message history.
#   Turn 1 — user: "My name is Alex."
#   Turn 2 — user: "What programming language should I learn first?"
#   Turn 3 — user: "What's my name?" (tests if the model retained context)
#
# For each turn, append the assistant reply to the messages list before
# sending the next message — that's how multi-turn context works.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# TODO 3: Try WITHOUT including previous messages in turn 3.
#   What happens? Does the model remember your name?
#   This demonstrates that LLMs have no persistent memory —
#   you're responsible for passing history back each call.
# ------------------------------------------------------------------


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — same question, different personas
    personas = [
        ("Drill Sergeant", "You are a no-nonsense drill sergeant. Be terse and direct."),
        ("Kindergarten Teacher", "You are a patient kindergarten teacher. Use simple words."),
        ("Zen Monk", "You are a Zen monk. Answer in one sentence using a metaphor."),
    ]

    for name, system_prompt in personas:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": USER_QUESTION},
            ],
        )
        print(f"\n=== {name} ===")
        print(resp.choices[0].message.content)

    # Part 2 — multi-turn conversation with memory
    print("\n\n=== Multi-turn conversation ===")
    messages = [{"role": "system", "content": "You are a helpful assistant."}]

    turns = [
        "My name is Alex.",
        "What programming language should I learn first?",
        "What's my name?",
    ]

    for turn in turns:
        messages.append({"role": "user", "content": turn})
        resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
        reply = resp.choices[0].message.content
        messages.append({"role": "assistant", "content": reply})
        print(f"\nUser: {turn}")
        print(f"Assistant: {reply}")

    # Part 3 — same question WITHOUT history
    print("\n\n=== Without history (stateless) ===")
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": "What's my name?"},
        ],
    )
    print(f"Assistant: {resp.choices[0].message.content}")
    print("(Model has no idea — no history was passed)")


# solution()  # uncomment to run
