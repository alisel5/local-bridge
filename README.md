# Local Bridge

Local Bridge is a small OpenAI-compatible local server for testing and debugging AI harnesses without sending every iteration directly to a paid model API.

It exposes a local `/v1/chat/completions` endpoint, writes each request to disk, waits for a reply JSON file, then returns a normal OpenAI-style response to the calling app.

It can be used manually, or it can automatically spawn a fresh Claude Code or Codex CLI session for each request.

## Why this exists

When you are building an AI harness, agent loop, tool-calling layer, or model proxy, testing gets expensive fast. You often need to inspect the exact request body, tool schemas, system prompt, streaming behavior, and final response shape before you are ready to pay for full API-based evaluations.

Local Bridge gives you a cheap local debugging loop:

```txt
Your app / AI harness
        ↓ OpenAI-compatible request
Local Bridge
        ↓ writes request files
io/pending/<request_id>.json
io/pending/<request_id>.md
        ↓ Claude Code, Codex CLI, or a human writes a reply
io/replies/<request_id>.json
        ↓ wraps the reply
Your app receives a normal OpenAI-compatible response
```

This is not meant to replace final API evaluations. It is meant for early-stage debugging, harness inspection, and fast local iteration.

## Features

- OpenAI-compatible `/v1/chat/completions` endpoint
- Minimal `/v1/models` endpoint for clients that probe available models
- Request capture to JSON and human-readable Markdown
- Manual reply mode for inspecting and answering requests yourself
- Optional auto-response mode using Claude Code or Codex CLI
- Fresh CLI session per request, so each call behaves more like an isolated API call
- Support for normal JSON responses and SSE-style streaming responses
- Tool call validation, including `function.arguments` JSON validation
- Invalid JSON quarantine and optional repair flow
- Client-disconnect orphan cleanup
- Local-only binding by default: `127.0.0.1`

## Requirements

- Python 3.10+
- `fastapi`
- `uvicorn`
- Optional: Claude Code CLI or Codex CLI for auto-response mode

Install dependencies:

```bash
python -m pip install fastapi uvicorn
```

## Quick start

Run the server:

```bash
python server.py
```

Default endpoint:

```txt
http://127.0.0.1:8766/v1
```

Point any OpenAI-compatible client to that base URL.

Example with the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8766/v1",
    api_key="local-bridge",  # any value; Local Bridge does not validate it
)

response = client.chat.completions.create(
    model="local-bridge",
    messages=[
        {"role": "user", "content": "Say hello from Local Bridge."}
    ],
)

print(response.choices[0].message.content)
```

## Manual mode

By default, Local Bridge runs in manual mode.

When a request comes in, it creates:

```txt
io/pending/<request_id>.json
io/pending/<request_id>.md
```

Open the Markdown file to inspect the request. Then create a matching reply file:

```txt
io/replies/<request_id>.json
```

Minimal reply:

```json
{
  "content": "Hello from Local Bridge."
}
```

Tool-call reply:

```json
{
  "content": null,
  "tool_calls": [
    {
      "id": "call_1",
      "type": "function",
      "function": {
        "name": "example_tool",
        "arguments": "{\"x\": 1}"
      }
    }
  ]
}
```

Simulated API error:

```json
{
  "error": "Something went wrong."
}
```

You can also write a full OpenAI-style chat completion response. Local Bridge will return it with missing top-level fields filled in where possible.

## Auto-response mode

Auto-response mode lets Local Bridge spawn a CLI model process for each request.

Enable Claude Code:

```bash
CLAUDE_BRIDGE_AUTO_RESPOND=1 \
CLAUDE_BRIDGE_AUTO_RESPOND_BACKEND=claude \
python server.py
```

Enable Codex CLI:

```bash
CLAUDE_BRIDGE_AUTO_RESPOND=1 \
CLAUDE_BRIDGE_AUTO_RESPOND_BACKEND=codex \
python server.py
```

For every incoming request, Local Bridge writes the pending files, launches a fresh CLI session, asks it to read the pending Markdown file, and waits for it to write the matching reply JSON file.

From the app's perspective, it is still just making a normal OpenAI-compatible HTTP call.

## Configuration

Local Bridge is configured with environment variables.

| Variable | Default | Description |
|---|---:|---|
| `CLAUDE_BRIDGE_PORT` | `8766` | Local HTTP port |
| `CLAUDE_BRIDGE_IO` | `./io` | Directory for pending, replies, and archive files |
| `CLAUDE_BRIDGE_TIMEOUT` | `1800` | Max time to wait for a reply file, in seconds |
| `CLAUDE_BRIDGE_POLL` | `0.25` | Poll interval for reply files |
| `CLAUDE_BRIDGE_REDACT_AUTH` | `1` | Redact auth-like headers in captured request files |
| `CLAUDE_BRIDGE_AUTO_RESPOND` | `0` | Enable CLI auto-response mode |
| `CLAUDE_BRIDGE_AUTO_RESPOND_BACKEND` | `claude` | Auto-responder backend: `claude` or `codex` |
| `CLAUDE_BRIDGE_AUTO_RESPOND_CLI` | backend default | CLI binary name/path |
| `CLAUDE_BRIDGE_AUTO_RESPOND_MODEL` | backend default | Model passed to the CLI |
| `CLAUDE_BRIDGE_AUTO_RESPOND_IDENTITY` | backend default | Identity text used in the responder prompt |
| `CLAUDE_BRIDGE_AUTO_RESPOND_EFFORT` | `medium` | Reasoning/effort setting passed to the CLI |
| `CLAUDE_BRIDGE_AUTO_RESPOND_CODEX_SANDBOX` | `workspace-write` | Codex sandbox mode |
| `CLAUDE_BRIDGE_INVALID_JSON_REPAIR` | `1` | Enable repair attempt for malformed reply JSON |
| `CLAUDE_BRIDGE_INVALID_JSON_REPAIR_ATTEMPTS` | `1` | Number of JSON repair attempts |
| `CLAUDE_BRIDGE_INVALID_JSON_REPAIR_TIMEOUT` | `120` | Timeout for repair attempt, in seconds |
| `CLAUDE_BRIDGE_INVALID_JSON_RETRIES` | `8` | Stable parse failures before a reply is considered invalid |
| `CLAUDE_BRIDGE_ORPHAN_GRACE` | `30` | Grace period for archiving late replies after client disconnect |

## Health check

```bash
curl http://127.0.0.1:8766/health
```

Example response:

```json
{
  "ok": true,
  "port": 8766,
  "io": ".../io",
  "timeout_s": 1800,
  "pending": 0,
  "archived": 3
}
```

## Streaming

If the incoming request sets `stream: true`, Local Bridge returns an SSE-style response.

The response is generated after the reply JSON file is available, then emitted as chat completion chunks. This is useful for testing OpenAI-compatible streaming parsers, but it is not true token-by-token model streaming.

## Important security notes

Local Bridge is a local development/debugging tool, not a production inference gateway.

Keep these points in mind:

- It stores request bodies on disk. Do not send production secrets, user data, or private content through it unless you are comfortable with those files being written locally.
- Auth-like headers are redacted by default, but message content and tool schemas are not redacted.
- Auto-response mode gives Claude Code or Codex CLI read/write access according to the command options used by the bridge.
- The server binds to `127.0.0.1` by default. Be careful if you change this to a public interface.
- This tool is best for early debugging, request inspection, and harness behavior testing. Use real model APIs for final evaluation.

## Recommended `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*.pyo
.venv/
venv/

# Environment / secrets
.env
.env.*

# Local Bridge runtime files
io/pending/*
io/replies/*
io/archive/*
!io/pending/.gitkeep
!io/replies/.gitkeep
!io/archive/.gitkeep

# OS / editor
.DS_Store
.vscode/
.idea/
```

## Limitations

- Not a replacement for real API evaluation
- Does not support embeddings
- Does not support vision/image inputs beyond omitting non-text parts in the Markdown rendering
- Auto-response quality depends on the CLI backend and its own system behavior
- Streaming is simulated from the completed reply, not produced token-by-token

## License

MIT
