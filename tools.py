from google import genai
from google.genai import types

client = genai.Client()

get_weather = {
    "name": "get_weather",
    "description": "fetches the weather of a given location",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string"}
        },
        "required": ["city"]
    }
}

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[get_weather])]
)

queries = ["whats the weather in goa?", "what is 2+2?"]

for query in queries:
    print(query)
    r = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=query,
        config=config
    )
    print("function calls: ", r.function_calls)
    print("text: ", r.text)
    print("prompt tokens: ", r.usage_metadata.prompt_token_count)
