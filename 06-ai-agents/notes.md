# Step 06 — AI Agents

Source: [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer)

---

## What Is an AI Agent?

An **AI agent** is a system where an LLM drives a loop:
1. Observe the current state / task
2. Decide what action to take
3. Execute the action (call a tool, write code, query a DB…)
4. Observe the result
5. Repeat until the task is complete

The key difference from a one-shot API call: the model controls its own next step. It's not just answering a question — it's working toward a goal.

---

## Function / Tool Calling

OpenAI's **tool calling** API lets you define functions the model can invoke. The model doesn't execute the function — it returns a structured request that your code executes.

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
            },
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
```

When `finish_reason == "tool_calls"`, extract and execute the call, then append the result back to `messages`.

---

## The Agent Loop

```python
while True:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools,
    )
    choice = response.choices[0]

    if choice.finish_reason == "stop":
        break  # model is done

    # model wants to call a tool
    tool_call = choice.message.tool_calls[0]
    result = dispatch(tool_call.function.name, tool_call.function.arguments)

    messages.append(choice.message)  # model's tool-call message
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    })
    # loop continues
```

Always cap iterations to avoid infinite loops: `for _ in range(MAX_STEPS)`.

---

## ReAct Pattern

**ReAct** (Reason + Act) is a prompting pattern that makes the agent's reasoning explicit before each action:

```
Thought: I need to know the weather in Paris to answer this question.
Action: get_weather(city="Paris")
Observation: {"temperature": 18, "condition": "partly cloudy"}
Thought: I have the weather. Now I can answer.
Final Answer: It's 18°C and partly cloudy in Paris.
```

This improves:
- **Debuggability** — you can see why the model took each step
- **Reliability** — explicit reasoning reduces hallucinated actions
- **Control** — you can parse and validate `Thought` before executing `Action`

---

## Planning Agents

For complex multi-step tasks, separate **planning** from **execution**:

1. **Plan phase:** model produces a step-by-step plan
2. **Execute phase:** execute each step, passing outputs to the next

```python
plan = ask_model_to_plan(task)
context = {}
for step in plan.steps:
    result = execute_step(step, context)
    context[step.name] = result
final = synthesise(task, context)
```

Benefits:
- Easier to validate/modify the plan before execution
- Each step is isolated (easier to retry)
- Shorter per-step context → cheaper

---

## Multi-Agent Systems

Multiple specialised agents can collaborate:

| Pattern | Description |
|---------|-------------|
| **Orchestrator → Worker** | One agent breaks the task, assigns to specialists |
| **Pipeline** | Output of one agent becomes input of the next |
| **Debate** | Two agents argue opposing positions, third adjudicates |
| **Critic** | One agent generates, another critiques, repeat |

---

## Agent Safety

Agents have more power and therefore more risk:
- **Always confirm** before irreversible actions (sending email, deleting data, making purchases)
- **Cap iteration count** — prevent runaway loops
- **Log every tool call and result** — essential for debugging
- **Sandbox tool execution** — don't give agents access to production systems in development
- **Validate tool outputs** before inserting into context — injection risk

---

## Key Takeaways

- An agent is an LLM in a loop with tools — the model decides when it's done
- Tool calling lets the model request structured actions; your code executes them
- Cap loop iterations and always have an exit condition
- ReAct makes reasoning transparent and debuggable
- Planning agents separate strategy from execution — more reliable for complex tasks
- Agents amplify both capabilities and risks — design safety checkpoints
