from google import genai

client = genai.Client()
history = []

history.append({"role": "user", "parts": [{"text": "my name is deeptej"}]}               )
r=client.models.generate_content(
    model="gemini-3.8-flash",
    contents=history
)
history.append({"role": "model", "parts": [{"text": r.text}]})

print(r.text)
print(r.usage_metadata)

history.append({"role": "user", "parts": [{"text": "what is my name?"}]})
r=client.models.generate_content(
    model="gemini-3.8-flash",
    contents=history
)
history.append({"role": "model", "parts": [{"text": r.text}]})

print(r.text)
print(r.usage_metadata)