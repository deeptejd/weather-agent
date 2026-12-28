# weather agent

A deliberately small AI agent that answers "Should I carry an umbrella today?", built to see what [Sentry Agent Tracing](https://docs.sentry.io/) shows about model calls, tool calls and token usage.

Read more **[here](https://dev.to/deeptej/hidden-thinking-tokens-are-paid-twice-tracing-a-tiny-gemini-agent-i-created-with-sentry-134m)**

![An agent in short](https://dev-to-uploads.s3.us-east-2.amazonaws.com/uploads/articles/v188ohts4jip9kpu71ja.png)

## How it works

- **Agent:** one file, `agent.py` (~150 lines), on Google's `google-genai` SDK, with no framework.
- **Model:** `gemini-3.6-flash` on the free tier, falling back to `gemini-3.8-flash`.
- **Tools:** two mock tools, `get_location` and `get_weather`.
- **Loop:** the model asks for a tool, the loop runs it and calls the model again, until it answers.
- **Resilience:** 5xx errors are retried with backoff. A 429 (daily quota) marks the model as exhausted and falls back.

![The agent loop for the weather agent](https://dev-to-uploads.s3.us-east-2.amazonaws.com/uploads/articles/4d731hxexyqrf21kmvuj.png)

## Run it

You need Python 3.12, a Gemini API key (the free tier works) and a Sentry project DSN.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export GEMINI_API_KEY="..."
export SENTRY_DSN="..."

python3 agent.py
```

### Variants

Set `VARIANT` to run the same task in a different configuration. It is sent to Sentry as a tag (`variant`) and as a span attribute (`agent.variant`, the one you can filter on).

| `VARIANT`            | What it does                                                                |
| -------------------- | --------------------------------------------------------------------------- |
| `baseline` (default) | Two tools: location, then weather (3 model calls)                           |
| `merged`             | One `get_weather` tool that defaults to the user's location (2 model calls) |
| `capped`             | `merged`, with thinking switched off (`thinking_budget=0`)                  |

```bash
VARIANT=capped python3 agent.py
```

Each run prints one line per model call and a summary, and appends a row to `results.csv`:
`variant, calls, input_tokens, output_tokens_incl_thinking, wall_seconds, answer_mentions_city, models`