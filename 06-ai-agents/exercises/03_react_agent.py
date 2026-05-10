"""
Exercise 03 — ReAct Agent (Reason + Act)
==========================================
Roadmap step: AI Agents > ReAct

Implements the ReAct pattern using structured Thought / Action / Observation
traces. The model reasons explicitly before each action.

Run:
    python 03_react_agent.py
"""

import json
import math
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MAX_STEPS = 8

REACT_SYSTEM = """You are a ReAct agent. You solve tasks by alternating between Thought and Action steps.

Format your response EXACTLY like this:
Thought: [your reasoning about what to do next]
Action: [tool_name] [JSON arguments]

OR, when you have the final answer:
Thought: [your reasoning]
Final Answer: [your complete answer]

Available tools:
- calculator: {"expression": "math expression"} — evaluate math
- search: {"query": "search terms"} — look up information
- lookup: {"key": "exact key"} — look up a fact from the knowledge base

Rules:
- Always start with a Thought
- Call exactly one tool per step (or give Final Answer)
- Use the Observation from each step to inform your next Thought"""

KNOWLEDGE_BASE = {
    "eiffel tower height":     "324 metres (including antenna)",
    "eiffel tower location":   "Champ de Mars, Paris, France",
    "speed of light":          "299,792,458 metres per second",
    "gravitational constant":  "9.81 m/s²",
    "earth radius":            "6,371 kilometres",
    "pi":                      "3.14159265358979",
    "planck constant":         "6.626 × 10⁻³⁴ J·s",
}

SEARCH_INDEX = {
    "eiffel tower":           "The Eiffel Tower is a wrought-iron lattice tower in Paris. Height: 324m including antenna. Built 1887-1889 by Gustave Eiffel.",
    "speed of light":         "The speed of light in vacuum is approximately 299,792,458 m/s (about 3×10⁸ m/s).",
    "population paris":       "Paris has a population of approximately 2.16 million in the city proper (2023).",
    "distance earth moon":    "The average distance from Earth to the Moon is 384,400 km.",
}


def calculator(expression: str) -> str:
    env = {"sqrt": math.sqrt, "log": math.log, "sin": math.sin, "cos": math.cos, "pi": math.pi}
    try:
        return str(round(eval(expression, {"__builtins__": {}}, env), 6))
    except Exception as e:
        return f"Error: {e}"


def search(query: str) -> str:
    for key, val in SEARCH_INDEX.items():
        if any(w in query.lower() for w in key.split()):
            return val
    return f"No results for: {query!r}"


def lookup(key: str) -> str:
    return KNOWLEDGE_BASE.get(key.lower().strip(), f"Not found: {key!r}")


TOOLS = {"calculator": calculator, "search": search, "lookup": lookup}


def parse_action(text: str) -> tuple[str, dict] | None:
    match = re.search(r'Action:\s*(\w+)\s+(\{.*?\})', text, re.DOTALL)
    if not match:
        return None
    tool_name = match.group(1).lower()
    try:
        args = json.loads(match.group(2))
        return tool_name, args
    except json.JSONDecodeError:
        return None


def extract_final_answer(text: str) -> str | None:
    match = re.search(r'Final Answer:\s*(.+)', text, re.DOTALL)
    return match.group(1).strip() if match else None


def react_agent(task: str) -> str:
    messages = [
        {"role": "system", "content": REACT_SYSTEM},
        {"role": "user",   "content": f"Task: {task}"},
    ]

    print(f"\n  Task: {task}")
    print(f"  {'─' * 60}")

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0,
            max_tokens=300,
        )
        agent_output = response.choices[0].message.content.strip()

        print(f"\n  [Step {step}]")
        for line in agent_output.split("\n"):
            print(f"  {line}")

        final = extract_final_answer(agent_output)
        if final:
            return final

        parsed = parse_action(agent_output)
        if not parsed:
            return f"Could not parse action from: {agent_output}"

        tool_name, args = parsed
        if tool_name not in TOOLS:
            observation = f"Unknown tool: {tool_name!r}"
        else:
            first_arg = list(args.values())[0]
            observation = TOOLS[tool_name](first_arg)

        print(f"  Observation: {observation}")

        messages.append({"role": "assistant", "content": agent_output})
        messages.append({"role": "user",      "content": f"Observation: {observation}"})

    return "Max steps reached without a final answer."


def demo():
    tasks = [
        "How many seconds does it take light to travel from the Earth to the Moon?",
        "What is the height of the Eiffel Tower in feet? (1 metre = 3.28084 feet)",
    ]

    print("=== ReAct Agent Demo ===")
    for task in tasks:
        answer = react_agent(task)
        print(f"\n  ✓ Final Answer: {answer}\n")
        print("=" * 70)


if __name__ == "__main__":
    demo()
