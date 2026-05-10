"""
Exercise 05 — Planning Agent (Plan-then-Execute)
==================================================
Roadmap step: AI Agents > Planning Agents

Separates planning from execution:
  1. Planner produces a numbered step-by-step plan (JSON)
  2. Executor runs each step with tools, collecting outputs
  3. Synthesiser produces a final answer from all results

Run:
    python 05_planning_agent.py
"""

import json
import math
import textwrap
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression. Supports +, -, *, /, **, sqrt(), log(), sin(), cos().",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_facts",
            "description": "Look up a factual value from a curated knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The fact to look up"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": "Compare two numeric values and return which is larger and by how much.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value_a": {"type": "number", "description": "First value"},
                    "label_a": {"type": "string", "description": "Label for first value"},
                    "value_b": {"type": "number", "description": "Second value"},
                    "label_b": {"type": "string", "description": "Label for second value"},
                },
                "required": ["value_a", "label_a", "value_b", "label_b"],
            },
        },
    },
]

FACTS = {
    "mount everest height":   "8,848.86 metres",
    "k2 height":              "8,611 metres",
    "burj khalifa height":    "828 metres",
    "eiffel tower height":    "330 metres (with antenna)",
    "speed of light m/s":     "299,792,458",
    "earth circumference km": "40,075",
    "earth radius km":        "6,371",
    "seconds in a year":      "31,536,000",
    "distance sun earth km":  "149,600,000",
    "distance moon earth km": "384,400",
}


def calculate(expression: str) -> str:
    env = {"sqrt": math.sqrt, "log": math.log, "sin": math.sin, "cos": math.cos, "pi": math.pi}
    try:
        result = eval(expression, {"__builtins__": {}}, env)
        return str(round(float(result), 4))
    except Exception as e:
        return f"Error: {e}"


def search_facts(query: str) -> str:
    q = query.lower()
    for key, val in FACTS.items():
        if all(w in q for w in key.split()):
            return f"{key}: {val}"
    partial = [(k, v) for k, v in FACTS.items() if any(w in q for w in k.split())]
    if partial:
        return "\n".join(f"{k}: {v}" for k, v in partial[:3])
    return f"No fact found for: {query!r}"


def compare(value_a: float, label_a: str, value_b: float, label_b: str) -> str:
    if value_a > value_b:
        pct = round((value_a - value_b) / value_b * 100, 2)
        return f"{label_a} is larger by {value_a - value_b:.2f} units ({pct}% more than {label_b})."
    elif value_b > value_a:
        pct = round((value_b - value_a) / value_a * 100, 2)
        return f"{label_b} is larger by {value_b - value_a:.2f} units ({pct}% more than {label_a})."
    else:
        return f"{label_a} and {label_b} are equal."


TOOL_REGISTRY = {
    "calculate":   lambda a: calculate(**a),
    "search_facts":lambda a: search_facts(**a),
    "compare":     lambda a: compare(**a),
}


def plan(task: str) -> list[dict]:
    system = """You are a planning agent. Given a task, produce a JSON array of steps to solve it.
Each step has: {"step": number, "description": "what to do", "tool": "tool_name", "rationale": "why this step"}.
Steps must be ordered logically. Use only these tools: calculate, search_facts, compare.
Return ONLY valid JSON array, no other text."""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": f"Task: {task}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = json.loads(resp.choices[0].message.content)
    steps = raw if isinstance(raw, list) else raw.get("steps", list(raw.values())[0] if raw else [])
    return steps


def execute_step(step: dict, context: dict) -> str:
    description = step["description"]
    tool_name   = step.get("tool", "")

    if not tool_name or tool_name not in TOOL_REGISTRY:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Answer concisely using the provided context."},
                {"role": "user",   "content": f"Context:\n{json.dumps(context, indent=2)}\n\nTask: {description}"},
            ],
            temperature=0,
            max_tokens=100,
        )
        return resp.choices[0].message.content.strip()

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": f"You are executing step: {description}. Use the {tool_name} tool. Previous context: {json.dumps(context)}"},
            {"role": "user",   "content": description},
        ],
        tools=[t for t in TOOLS if t["function"]["name"] == tool_name],
        tool_choice={"type": "function", "function": {"name": tool_name}},
        temperature=0,
    )

    tool_call = resp.choices[0].message.tool_calls[0]
    args = json.loads(tool_call.function.arguments)
    return TOOL_REGISTRY[tool_name](args)


def synthesise(task: str, context: dict) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a synthesis agent. Given the results of multiple research steps, produce a clear, concise final answer to the original task."},
            {"role": "user",   "content": f"Original task: {task}\n\nStep results:\n{json.dumps(context, indent=2)}\n\nProvide the final answer."},
        ],
        temperature=0,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def run_planning_agent(task: str) -> str:
    print(f"\n  Task: {task}")
    print("  " + "─" * 60)

    steps = plan(task)
    print(f"\n  Plan ({len(steps)} steps):")
    for s in steps:
        print(f"    Step {s.get('step', '?')}: {s.get('description', '')[:70]} [tool: {s.get('tool', 'none')}]")

    print("\n  Execution:")
    context = {}
    for s in steps:
        step_num = s.get("step", "?")
        desc     = s.get("description", "")
        result   = execute_step(s, context)
        context[f"step_{step_num}"] = {"description": desc, "result": result}
        print(f"    Step {step_num}: {result[:80]}")

    print("\n  Synthesising final answer...")
    return synthesise(task, context)


def demo():
    tasks = [
        "How much taller is Mount Everest than K2? Express in metres and percentage.",
        "How long would it take light to travel from the Earth to the Moon? Express in seconds and milliseconds.",
    ]

    print("=== Planning Agent Demo ===")
    for task in tasks:
        answer = run_planning_agent(task)
        print(f"\n  Final Answer:")
        print(textwrap.fill(answer, 70, initial_indent="  ", subsequent_indent="  "))
        print("\n" + "=" * 70)


if __name__ == "__main__":
    demo()
