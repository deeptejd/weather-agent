import json
import os
import time
import random

import sentry_sdk
from google import genai
from google.genai import types
from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration
from google.genai import errors, types

VARIANT = os.environ.get("VARIANT", "baseline")

sentry_sdk.init(
    dsn=os.environ["SENTRY_DSN"],
    # debug=True,
    shutdown_timeout=10,
    traces_sample_rate=1.0,  # we are sending all traces, hence its 1.0
    # we're recording both our prompts and the model response
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    # this is sentry's hook intot he gemini api, it watched for models.generate_content calls and creates spans for them
    integrations=[GoogleGenAIIntegration()]
)
sentry_sdk.set_tag("variant", VARIANT)

# fyi: a span is like a timed record of some task, containing its name, the time it took and details like the model name
# and token counts. all these spans nest inside a parent, the entire tree is called a trace

client = genai.Client()
MODELS = ["gemini-3.6-flash", "gemini-3.8-flash"]
MAX_RETRIES = 3
dead_models = set()
MAX_STEPS = 8
AGENT_NAME = "Weather Agent"

declarations = [
    {
        "name": "get_location",
        "description": "returns the users location",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "get_weather",
        "description": "returns the weather of a given place. the place needs to be passed into the function",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "name of a city. e.g. 'Mumbai'"}
            },
            "required": ["city"]
        }
    }
]
merged_declarations = [
    {
        "name": "get_weather",
        "description": "returns the weather. pass a city name, or omit it to get the weather where the user currently is",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "optional city name, e.g. 'Mumbai'"}
            }
        }
    }
]

# we're defining some tools, these would usually be APIs or something else


def get_location():
    return {"city": "panjim"}


def get_weather(city=None):
    return {"city": city or "panjim", "temp_c": 24, "rain": True}

# we're defining a separate function since we wanna wrap each tool call in its own invoke_tool span, so it appears in sentry traces


def call_tool(tool_fn, tool_name, arguments):
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.call.arguments": json.dumps(arguments)
        }
    ) as tool_span:
        try:
            result = tool_fn(**arguments)
        except Exception as e:
            tool_span.status = "error"
            tool_span.set_attribute("error.type", type(e).__name__)
            raise
        tool_span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
        return result


def generate_with_retries(contents):
    last_exc = None
    for model in MODELS:
        if model in dead_models:
            continue
        for attempt in range(MAX_RETRIES):
            try:
                return client.models.generate_content(
                    model=model, config=config, contents=contents)
            except errors.ServerError as exc:
                last_exc = exc
                delay = 2 ** attempt + random.random()
                print(f"{model}: {exc.code}, retry {attempt + 1} in {delay:.1f}s")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(delay)
            except errors.ClientError as exc:
                if exc.code == 429:
                    last_exc = exc
                    dead_models.add(model)
                    print(f"{model}: quota exhausted, skipping it for this run")
                    break
                raise
    raise last_exc or RuntimeError("no models available")


TO_FUNCTION_NAME = {
    "get_location": get_location,
    "get_weather": get_weather
}


def build_config(variant):
    decls = declarations if variant == "baseline" else merged_declarations
    kwargs = {"tools": [types.Tool(function_declarations=decls)]}
    if variant == "capped":
        fields = types.ThinkingConfig.model_fields
        if "thinking_budget" in fields:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            print("thinking cap: thinking_budget=0")
        elif "thinking_level" in fields:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level="LOW")
            print("thinking cap: thinking_level=LOW")
        else:
            print("WARNING: no known thinking setting, running uncapped")
    return types.GenerateContentConfig(**kwargs)


config = build_config(VARIANT)

contents = [
    types.Content(role="user", parts=[
        types.Part(text="should i carry an umbrella today?")
    ])
]

totals = {"calls": 0, "in": 0, "out": 0}
models_used = set()
answer = ""
run_start = time.perf_counter()

with sentry_sdk.start_span(
    name=f"invoke_agent {AGENT_NAME}",
    attributes={
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT_NAME,
        "agent.variant": VARIANT
    }
):
    for step in range(MAX_STEPS):
        t0 = time.perf_counter()
        r = generate_with_retries(contents)

        print(f"step {step + 1} wall clock: {time.perf_counter() - t0:.1f}s")

        print(
            f"step {step + 1}, prompt tokens: {r.usage_metadata.prompt_token_count}")
        u = r.usage_metadata

        totals["calls"] += 1
        totals["in"] += u.prompt_token_count or 0
        totals["out"] += (u.candidates_token_count or 0) + \
            (u.thoughts_token_count or 0)
        models_used.add(r.model_version)

        print(step + 1, "in:", u.prompt_token_count, "out:", u.candidates_token_count,
              "thoughts:", u.thoughts_token_count, "model:", r.model_version)

        # checek if the model has any function calls. if not we end
        if not r.function_calls:
            answer = r.text or ""
            print(answer)
            break

        # appending the models request to use a tool to the history
        contents.append(r.candidates[0].content)

        user_content = types.Content(role="user", parts=[])
        for call in r.function_calls:
            result = call_tool(
                TO_FUNCTION_NAME[call.name], call.name, dict(call.args or {}))
            user_content.parts.append(types.Part.from_function_response(
                name=call.name,
                response={"result": result}
            ))
        contents.append(user_content)
    else:
        print("step limit reached!")

wall = time.perf_counter() - run_start
mentions = any(name in answer.lower() for name in ("panjim", "panaji"))
models = "|".join(sorted(str(m) for m in models_used))
row = f"{VARIANT},{totals['calls']},{totals['in']},{totals['out']},{wall:.1f},{mentions},{models}"
print("SUMMARY (variant,calls,in,out incl. thinking,wall_s,answer_mentions_panjim,models):", row)
with open("results.csv", "a") as f:
    f.write(row + "\n")
