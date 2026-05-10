"""
Exercise 02 — The Agent Loop
==============================
Roadmap step: AI Agents > Agent Loop

A complete agent loop: the model runs tools until it decides it's done.
Includes: iteration cap, tool dispatch, result injection, logging.

Run:
    python 02_agent_loop.py
"""

import json
import math
import textwrap
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MAX_STEPS = 10

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information on a topic. Returns a snippet of search results.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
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
            "name": "read_document",
            "description": "Read the contents of a named document from our knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string", "description": "Exact document title"}},
                "required": ["title"],
            },
        },
    },
]

FAKE_KB = {
    "annual report 2023": "Revenue: $4.2M. Expenses: $3.1M. Net profit: $1.1M. Headcount: 42. Key markets: US, UK, Germany.",
    "product pricing": "Basic plan: $9/mo. Pro plan: $29/mo. Enterprise: custom pricing. Annual discount: 20%.",
    "team structure": "Engineering: 18 people. Product: 5. Sales: 8. Marketing: 4. Operations: 7.",
}

FAKE_SEARCH = {
    "python release history": "Python 3.12 released Oct 2023, Python 3.11 released Oct 2022, Python 3.13 released Oct 2024.",
    "openai gpt-4o release": "GPT-4o was released in May 2024. It is OpenAI's flagship model combining text, vision, and audio.",
    "average software engineer salary": "Average US software engineer salary (2024): $120,000-$180,000 depending on level and location.",
}


def search_web(query: str) -> str:
    for key, result in FAKE_SEARCH.items():
        if any(word in query.lower() for word in key.split()):
            return result
    return f"No results found for: {query!r}"


def calculate(expression: str) -> str:
    env = {"sqrt": math.sqrt, "log": math.log, "sin": math.sin, "cos": math.cos, "pi": math.pi}
    try:
        result = eval(expression, {"__builtins__": {}}, env)
        return str(round(result, 6))
    except Exception as e:
        return f"Error: {e}"


def read_document(title: str) -> str:
    key = title.lower().strip()
    return FAKE_KB.get(key, f"Document not found: {title!r}")


TOOL_REGISTRY = {
    "search_web":    lambda a: search_web(**a),
    "calculate":     lambda a: calculate(**a),
    "read_document": lambda a: read_document(**a),
}


def run_agent(task: str, verbose: bool = True) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful research assistant. Use tools to gather information and compute answers. When you have enough information, provide a final complete answer."},
        {"role": "user",   "content": task},
    ]

    if verbose:
        print(f"\n  Task: {task}")
        print(f"  {'─' * 60}")

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            if verbose:
                print(f"  [Done after {step - 1} tool calls]")
            return choice.message.content

        messages.append(choice.message)

        for tool_call in choice.message.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            if verbose:
                print(f"  Step {step}: {fn_name}({json.dumps(fn_args)[:60]})")

            result = TOOL_REGISTRY[fn_name](fn_args)

            if verbose:
                print(f"         ↳ {result[:100]}")

            messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "content":      result,
            })

    return "Agent reached maximum steps without completing the task."


def demo_agent():
    tasks = [
        "What is our net profit margin from the annual report? (Net profit / Revenue * 100)",
        "How many Python major versions were released between 2022 and 2024?",
        "What is the total monthly revenue if we have 100 Basic plan users and 50 Pro plan users?",
    ]

    print("=== Agent Loop Demo ===")
    for task in tasks:
        answer = run_agent(task)
        print(f"\n  Answer: {textwrap.fill(answer, 70, subsequent_indent='          ')}")
        print()


if __name__ == "__main__":
    demo_agent()
