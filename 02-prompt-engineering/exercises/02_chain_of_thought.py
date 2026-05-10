"""
Exercise 02 — Chain-of-Thought Prompting
=========================================
Roadmap step: Prompt Engineering > Prompt Techniques > Chain of Thought

Run:
    python 02_chain_of_thought.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

REASONING_PROBLEMS = [
    {
        "question": "A store sells apples for $0.50 each and oranges for $0.75 each. "
                    "Maria buys 6 apples and 4 oranges. She pays with a $10 bill. "
                    "How much change does she get?",
        "answer": "$4.00",
    },
    {
        "question": "There are 3 boxes. Box A has twice as many balls as Box B. "
                    "Box B has 5 more balls than Box C. Box C has 10 balls. "
                    "How many balls are there in total?",
        "answer": "55",
    },
    {
        "question": "A train leaves City A at 9:00 AM travelling at 80 km/h toward City B. "
                    "City B is 200 km away. Another train leaves City B at 10:00 AM "
                    "travelling at 100 km/h toward City A. At what time do they meet?",
        "answer": "11:00 AM",
    },
]

LOGIC_PROBLEMS = [
    {
        "question": "All mammals are warm-blooded. All whales are mammals. "
                    "Dolphins are warm-blooded. Are dolphins mammals?",
        "answer": "Cannot be determined (warm-blooded does not imply mammal)",
    },
    {
        "question": "If it rains, the ground is wet. The ground is wet. Did it rain?",
        "answer": "Cannot be determined (other causes could make the ground wet)",
    },
]


def ask(question: str, system: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": question},
        ],
        temperature=0,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def compare_cot(problems: list[dict], label: str):
    direct_system = "Answer the question directly and concisely."
    cot_system    = "Think through this step by step, then give your final answer."

    print(f"\n=== {label} ===")
    for prob in problems:
        q = prob["question"]
        expected = prob["answer"]

        direct = ask(q, direct_system)
        cot    = ask(q, cot_system)

        print(f"\nQuestion: {q}")
        print(f"Expected:   {expected}")
        print(f"Direct:     {direct[:150]}")
        print(f"CoT:        {cot[:300]}")
        print("-" * 60)


def zero_shot_cot_demo():
    q = ("Sarah is older than Tom. Tom is older than Mike. "
         "Sarah is 5 years older than Mike. If Tom is 25, "
         "what are the possible ages for Sarah and Mike?")

    print("\n=== Zero-Shot CoT ('Let's think step by step') ===")
    print(f"Question: {q}\n")

    for suffix in ["", "\n\nLet's think step by step."]:
        label = "With CoT trigger" if suffix else "Without CoT trigger"
        resp = ask(q + suffix, "Answer the question.")
        print(f"[{label}]\n{resp}\n")


if __name__ == "__main__":
    compare_cot(REASONING_PROBLEMS, "Math / Arithmetic Problems")
    compare_cot(LOGIC_PROBLEMS, "Logic Problems")
    zero_shot_cot_demo()
