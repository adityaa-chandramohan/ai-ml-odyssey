"""
Exercise 02 — System Prompts & Roles
======================================
Roadmap step: OpenAI API > Writing Prompts

Run:
    python 02_system_prompts.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

USER_QUESTION = "What's the best way to learn something new?"


def same_question_different_personas():
    personas = [
        ("Drill Sergeant",        "You are a no-nonsense drill sergeant. Be terse and direct."),
        ("Kindergarten Teacher",  "You are a patient kindergarten teacher. Use simple words."),
        ("Zen Monk",              "You are a Zen monk. Answer in one sentence using a metaphor."),
    ]

    print("=== Same question, three personas ===")
    for name, system_prompt in personas:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": USER_QUESTION},
            ],
        )
        print(f"\n[{name}]")
        print(resp.choices[0].message.content)


def multi_turn_with_memory():
    print("\n\n=== Multi-turn conversation (with history) ===")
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
        print(f"\nUser:      {turn}")
        print(f"Assistant: {reply}")


def stateless_call():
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


if __name__ == "__main__":
    same_question_different_personas()
    multi_turn_with_memory()
    stateless_call()
