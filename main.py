from google import genai

client = genai.Client()
history = []
queries = ["my name is deeptej", "what is my name?"]


for query in queries:
    history.append({"role": "user", "parts": [{"text": query}]}               )
    r=client.models.generate_content(
        model="gemini-3.8-flash",
        contents=history
    )
    history.append({"role": "model", "parts": [{"text": r.text}]})

    print(r.text)
    print(r.usage_metadata)