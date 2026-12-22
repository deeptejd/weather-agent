from google import genai
from google.genai import types
import os
import sentry_sdk
from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration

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

# fyi: a span is like a timed record of some task, containing its name, the time it took and details like the model name
# and token counts. all these spans nest inside a parent, the entire tree is called a trace

client = genai.Client()
MODEL = "gemini-3.6-flash"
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

# we're defining some tools, these would usually be APIs or something else


def get_location():
    return {"city": "panjim"}


def get_weather(city):
    return {"city": city, "temp_c": 24, "rain": True}


TO_FUNCTION_NAME = {
    "get_location": get_location,
    "get_weather": get_weather
}

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=declarations)]
)

contents = [
    types.Content(role="user", parts=[
        types.Part(text="should i carry an umbrella today?")
    ])
]

with sentry_sdk.start_span(
    name=f"invoke_agent ${AGENT_NAME}",
    attributes={
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT_NAME
    }
):
    for step in range(MAX_STEPS):
        r = client.models.generate_content(
            model=MODEL,
            config=config,
            contents=contents
        )

        print(
            f"step {step + 1}, prompt tokens: {r.usage_metadata.prompt_token_count}")

        # checek if the model has any function calls. if not we end
        if not r.function_calls:
            print(r.text)
            break

        # appending the models request to use a tool to the history
        contents.append(r.candidates[0].content)

        user_content = types.Content(role="user", parts=[])
        for call in r.function_calls:
            result = TO_FUNCTION_NAME[call.name](**call.args)
            user_content.parts.append(types.Part.from_function_response(
                name=call.name,
                response={"result": result}
            ))
        contents.append(user_content)
    else:
        print("step limit reached!")
