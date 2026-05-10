"""
Exercise 04 — Multi-Tool Agent with Safety Rails
==================================================
Roadmap step: AI Agents > Multi-Tool Agents > Agent Safety

An agent with 5 tools, an iteration cap, confirmation gates for
irreversible actions, and full trace logging.

Run:
    python 04_multi_tool_agent.py
"""

import json
import math
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MAX_STEPS = 12

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string", "description": "Stock ticker e.g. AAPL, GOOG"}},
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression.",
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
            "name": "get_company_info",
            "description": "Get basic information about a publicly traded company.",
            "parameters": {
                "type": "object",
                "properties": {"company": {"type": "string", "description": "Company name or ticker"}},
                "required": ["company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_alert",
            "description": "Send an alert message. IRREVERSIBLE — requires confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "message":   {"type": "string"},
                },
                "required": ["recipient", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_report",
            "description": "Write a formatted report and save it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title":   {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"],
            },
        },
    },
]

FAKE_PRICES = {"AAPL": 195.20, "GOOG": 175.40, "MSFT": 415.80, "NVDA": 875.60, "TSLA": 245.10}
FAKE_COMPANIES = {
    "apple":  {"name": "Apple Inc.", "sector": "Technology", "employees": 164000, "founded": 1976},
    "google": {"name": "Alphabet Inc.", "sector": "Technology", "employees": 182000, "founded": 1998},
    "msft":   {"name": "Microsoft Corp.", "sector": "Technology", "employees": 221000, "founded": 1975},
    "nvda":   {"name": "NVIDIA Corp.", "sector": "Semiconductors", "employees": 29600, "founded": 1993},
    "tesla":  {"name": "Tesla Inc.", "sector": "Automotive/Energy", "employees": 127855, "founded": 2003},
}

IRREVERSIBLE_TOOLS = {"send_alert"}

@dataclass
class AgentTrace:
    steps: list[dict] = field(default_factory=list)
    tool_calls: int = 0

    def log(self, step_type: str, content: str, data: dict = None):
        self.steps.append({"type": step_type, "content": content, "data": data or {}})
        if step_type == "tool_call":
            self.tool_calls += 1

    def print_summary(self):
        print(f"\n  Trace: {self.tool_calls} tool calls, {len(self.steps)} total steps")
        for s in self.steps:
            prefix = {"tool_call": "→", "tool_result": "←", "thinking": "💭", "final": "✓"}.get(s["type"], "·")
            print(f"  {prefix} [{s['type']}] {s['content'][:80]}")


def get_stock_price(ticker: str) -> dict:
    price = FAKE_PRICES.get(ticker.upper())
    if price is None:
        return {"error": f"Unknown ticker: {ticker}"}
    return {"ticker": ticker.upper(), "price": price, "currency": "USD", "timestamp": datetime.now().isoformat()}


def calculate(expression: str) -> dict:
    env = {"sqrt": math.sqrt, "log": math.log, "abs": abs, "round": round, "pi": math.pi}
    try:
        return {"expression": expression, "result": eval(expression, {"__builtins__": {}}, env)}
    except Exception as e:
        return {"error": str(e)}


def get_company_info(company: str) -> dict:
    key = company.lower().replace(" inc.", "").replace(" corp.", "").strip()
    for k, v in FAKE_COMPANIES.items():
        if k in key or key in k:
            return v
    return {"error": f"Company not found: {company}"}


def send_alert(recipient: str, message: str) -> dict:
    print(f"\n  *** [ALERT SENT] To: {recipient} | Message: {message} ***")
    return {"status": "sent", "recipient": recipient, "timestamp": datetime.now().isoformat()}


def write_report(title: str, content: str) -> dict:
    filename = title.lower().replace(" ", "_") + ".txt"
    print(f"\n  *** [REPORT SAVED] {filename} ({len(content)} chars) ***")
    return {"status": "saved", "filename": filename, "chars": len(content)}


TOOL_REGISTRY = {
    "get_stock_price": lambda a: json.dumps(get_stock_price(**a)),
    "calculate":       lambda a: json.dumps(calculate(**a)),
    "get_company_info":lambda a: json.dumps(get_company_info(**a)),
    "send_alert":      lambda a: json.dumps(send_alert(**a)),
    "write_report":    lambda a: json.dumps(write_report(**a)),
}


def run_agent(task: str, auto_confirm: bool = False) -> tuple[str, AgentTrace]:
    trace = AgentTrace()
    messages = [
        {"role": "system", "content": "You are a financial research assistant with access to stock data and company information. Be precise and show your calculations."},
        {"role": "user", "content": task},
    ]

    print(f"\n  Task: {task}")
    print("  " + "─" * 60)

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            final = choice.message.content
            trace.log("final", final)
            return final, trace

        messages.append(choice.message)

        for tool_call in choice.message.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            trace.log("tool_call", f"{fn_name}({json.dumps(fn_args)[:50]})")
            print(f"  Step {step}: {fn_name}({json.dumps(fn_args)[:55]})")

            if fn_name in IRREVERSIBLE_TOOLS and not auto_confirm:
                print(f"  ⚠ IRREVERSIBLE action detected: {fn_name}")
                confirm = input(f"  Confirm {fn_name}? [y/N]: ").strip().lower()
                if confirm != "y":
                    result = json.dumps({"status": "cancelled", "reason": "User declined"})
                else:
                    result = TOOL_REGISTRY[fn_name](fn_args)
            else:
                result = TOOL_REGISTRY[fn_name](fn_args)

            trace.log("tool_result", result[:80])
            print(f"         ↳ {result[:90]}")

            messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "content":      result,
            })

    return "Max steps reached.", trace


def demo():
    tasks = [
        "Compare the stock prices of AAPL and NVDA. What is the percentage difference?",
        "What is the revenue per employee for Apple if revenue is $385 billion?",
    ]

    print("=== Multi-Tool Agent ===")
    for task in tasks:
        answer, trace = run_agent(task, auto_confirm=True)
        wrapped = textwrap.fill(answer, 70, initial_indent="  ", subsequent_indent="  ")
        print(f"\n  Answer:\n{wrapped}")
        trace.print_summary()
        print("\n" + "=" * 70)


if __name__ == "__main__":
    demo()
