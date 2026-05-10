"""
Exercise 01 — Function Calling (Tool Use)
==========================================
Roadmap step: AI Agents > Function Calling

Demonstrates OpenAI's tool calling API:
  - Defining tools as JSON schemas
  - Detecting when the model wants to call a tool
  - Executing the tool and returning the result
  - Getting the final response

Run:
    python 01_function_calling.py
"""

import json
import math
import random
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Paris'"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt(), sin(), cos().",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Mathematical expression to evaluate"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def get_weather(city: str, unit: str = "celsius") -> dict:
    temp_c = random.randint(5, 35)
    conditions = random.choice(["sunny", "partly cloudy", "overcast", "rainy", "clear"])
    temp = temp_c if unit == "celsius" else int(temp_c * 9 / 5 + 32)
    return {"city": city, "temperature": temp, "unit": unit, "condition": conditions, "humidity": random.randint(30, 90)}


def calculate(expression: str) -> dict:
    safe_env = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "pi": math.pi, "e": math.e}
    try:
        result = eval(expression, {"__builtins__": {}}, safe_env)
        return {"expression": expression, "result": result}
    except Exception as exc:
        return {"expression": expression, "error": str(exc)}


def get_current_time() -> dict:
    now = datetime.now()
    return {"datetime": now.strftime("%Y-%m-%d %H:%M:%S"), "timezone": "local"}


TOOL_REGISTRY = {
    "get_weather":    lambda args: get_weather(**args),
    "calculate":      lambda args: calculate(**args),
    "get_current_time": lambda args: get_current_time(),
}


def dispatch_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json)
    result = TOOL_REGISTRY[name](args)
    return json.dumps(result)


def chat_with_tools(user_message: str, verbose: bool = True) -> str:
    messages = [{"role": "user", "content": user_message}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    choice = response.choices[0]

    if choice.finish_reason != "tool_calls":
        return choice.message.content

    tool_call = choice.message.tool_calls[0]
    fn_name   = tool_call.function.name
    fn_args   = tool_call.function.arguments

    if verbose:
        print(f"    → Tool call: {fn_name}({fn_args})")

    tool_result = dispatch_tool(fn_name, fn_args)

    if verbose:
        print(f"    ← Result: {tool_result}")

    messages.append(choice.message)
    messages.append({
        "role":         "tool",
        "tool_call_id": tool_call.id,
        "content":      tool_result,
    })

    final = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
    )
    return final.choices[0].message.content


def demo_single_tool():
    questions = [
        "What's the weather like in Tokyo right now?",
        "What is 2 to the power of 10?",
        "What time is it?",
        "What's sqrt(144) + sin(pi/2)?",
    ]

    print("=== Single Tool Calls ===\n")
    for q in questions:
        print(f"  User: {q}")
        answer = chat_with_tools(q)
        print(f"  Answer: {answer}\n")


def demo_parallel_tools():
    print("=== Parallel Tool Calls ===\n")
    q = "What is the weather in London and Paris? Also, what is 15 * 23?"
    print(f"  User: {q}\n")

    messages = [{"role": "user", "content": q}]
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    choice = response.choices[0]

    if choice.finish_reason == "tool_calls":
        messages.append(choice.message)
        print(f"  Model requested {len(choice.message.tool_calls)} tool calls:")

        for tool_call in choice.message.tool_calls:
            fn_name = tool_call.function.name
            result  = dispatch_tool(fn_name, tool_call.function.arguments)
            print(f"    → {fn_name}({tool_call.function.arguments[:60]}) = {result[:80]}")
            messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "content":      result,
            })

        final = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
        print(f"\n  Final answer: {final.choices[0].message.content}")


if __name__ == "__main__":
    demo_single_tool()
    demo_parallel_tools()
