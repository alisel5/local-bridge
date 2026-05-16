"""
claude-bridge — an OpenAI-compatible endpoint that hands every call off to a
filesystem inbox so another process (Claude Code, Codex, you with a text
editor) can write the response.

Flow:
    your app  ──POST /v1/chat/completions──▶  this server
                                                 │
                                                 ▼
                                        io/pending/<id>.json   (request envelope)
                                        io/pending/<id>.md     (human-readable)
                                                 │
                                     Claude Code / you drops a file:
                                                 │
                                                 ▼
                                        io/replies/<id>.json
                                                 │
                                                 ▼
                                     server returns the wrapped OpenAI response
                                     and moves both files to io/archive/

Reply file accepts two shapes. Use whichever is easier to type:

1. Shorthand — get wrapped into a full OpenAI response:
       {"content": "hello there"}
       {"content": null, "tool_calls": [{"id":"call_1","type":"function",
         "function":{"name":"foo","arguments":"{\\"x\\":1}"}}]}

2. Full OpenAI response — returned verbatim (still wrapped in `{...}`):
       {"choices":[{"index":0,"message":{"role":"assistant","content":"..."},
        "finish_reason":"stop"}], "usage":{...}}

Both shapes may optionally include `"error": "..."` — if present, the server
returns a 502 with that message, handy for simulating API failures.

Not supported (yet): streaming (`stream:true` → 400), images, embeddings.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn


ROOT = Path(__file__).resolve().parent
IO_DIR = Path(os.environ.get("CLAUDE_BRIDGE_IO", ROOT / "io"))
PENDING = IO_DIR / "pending"
REPLIES = IO_DIR / "replies"
ARCHIVE = IO_DIR / "archive"

PORT = int(os.environ.get("CLAUDE_BRIDGE_PORT", "8766"))
TIMEOUT_S = int(os.environ.get("CLAUDE_BRIDGE_TIMEOUT", "1800"))  # 30 min default
POLL_S = float(os.environ.get("CLAUDE_BRIDGE_POLL", "0.25"))
REDACT_AUTH = os.environ.get("CLAUDE_BRIDGE_REDACT_AUTH", "1") != "0"

# v0.4 (2026-05-13): auto-responder. When enabled, the bridge spawns a CLI
# subprocess immediately after writing pending files, with a STATIC prompt
# that says only "read the pending md, react as the selected backend/model to
# the system prompt you find there, write the reply file." No per-event
# guidance.
AUTO_RESPOND = os.environ.get("CLAUDE_BRIDGE_AUTO_RESPOND", "0") != "0"
AUTO_RESPOND_BACKEND = os.environ.get("CLAUDE_BRIDGE_AUTO_RESPOND_BACKEND", "claude").strip().lower()
AUTO_RESPOND_DEFAULTS = {
    "claude": {"cli": "claude", "model": "claude-sonnet-4-6", "identity": "Claude Sonnet 4.6"},
    "codex": {"cli": "codex", "model": "gpt-5.5", "identity": "Codex running GPT-5.5"},
}
if AUTO_RESPOND_BACKEND not in AUTO_RESPOND_DEFAULTS:
    raise ValueError(
        "CLAUDE_BRIDGE_AUTO_RESPOND_BACKEND must be either 'claude' or 'codex'"
    )
# Model/CLI defaults are backend-specific; env vars can still override them.
AUTO_RESPOND_MODEL = os.environ.get(
    "CLAUDE_BRIDGE_AUTO_RESPOND_MODEL",
    AUTO_RESPOND_DEFAULTS[AUTO_RESPOND_BACKEND]["model"],
)
AUTO_RESPOND_CLI = os.environ.get(
    "CLAUDE_BRIDGE_AUTO_RESPOND_CLI",
    AUTO_RESPOND_DEFAULTS[AUTO_RESPOND_BACKEND]["cli"],
)
AUTO_RESPOND_IDENTITY = os.environ.get(
    "CLAUDE_BRIDGE_AUTO_RESPOND_IDENTITY",
    AUTO_RESPOND_DEFAULTS[AUTO_RESPOND_BACKEND]["identity"],
)
AUTO_RESPOND_TIMEOUT_S = int(os.environ.get("CLAUDE_BRIDGE_AUTO_RESPOND_TIMEOUT", "300"))
# Effort level controls how much internal reasoning the selected CLI model
# spends per turn. Claude receives it via `--effort`; Codex receives it via
# `model_reasoning_effort`.
AUTO_RESPOND_EFFORT = os.environ.get("CLAUDE_BRIDGE_AUTO_RESPOND_EFFORT", "medium")
AUTO_RESPOND_CODEX_SANDBOX = os.environ.get(
    "CLAUDE_BRIDGE_AUTO_RESPOND_CODEX_SANDBOX",
    "workspace-write",
)
INVALID_JSON_REPAIR = os.environ.get("CLAUDE_BRIDGE_INVALID_JSON_REPAIR", "1") != "0"
INVALID_JSON_REPAIR_ATTEMPTS = int(os.environ.get("CLAUDE_BRIDGE_INVALID_JSON_REPAIR_ATTEMPTS", "1"))
INVALID_JSON_REPAIR_TIMEOUT_S = int(os.environ.get("CLAUDE_BRIDGE_INVALID_JSON_REPAIR_TIMEOUT", "120"))


app = FastAPI()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    for d in (PENDING, REPLIES, ARCHIVE):
        d.mkdir(parents=True, exist_ok=True)


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so watchers never read a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def sanitize_headers(headers: dict[str, str]) -> dict[str, str]:
    if not REDACT_AUTH:
        return headers
    out = {}
    for k, v in headers.items():
        if k.lower() in ("authorization", "x-api-key", "api-key", "cookie"):
            out[k] = "[redacted]"
        else:
            out[k] = v
    return out


def render_markdown(req_id: str, body: dict[str, Any]) -> str:
    """A human/LLM-readable rendering of the request — what the responder reads."""
    lines: list[str] = []
    lines.append(f"# claude-bridge request {req_id}")
    lines.append("")
    lines.append(f"- **model**: `{body.get('model', '?')}`")
    if "temperature" in body:    lines.append(f"- **temperature**: {body['temperature']}")
    if "max_tokens" in body:     lines.append(f"- **max_tokens**: {body['max_tokens']}")
    if "tool_choice" in body:    lines.append(f"- **tool_choice**: `{body['tool_choice']}`")
    if "response_format" in body:
        lines.append(f"- **response_format**: `{json.dumps(body['response_format'])}`")
    lines.append("")

    tools = body.get("tools") or []
    if tools:
        lines.append(f"## tools ({len(tools)})")
        for t in tools:
            fn = t.get("function", {}) if isinstance(t, dict) else {}
            lines.append(f"- `{fn.get('name', '?')}` — {fn.get('description', '').strip()[:140]}")
        lines.append("")

    messages = body.get("messages") or []
    lines.append(f"## messages ({len(messages)})")
    lines.append("")
    for i, m in enumerate(messages):
        role = m.get("role", "?")
        lines.append(f"### [{i}] {role}")
        if m.get("name"):
            lines.append(f"*name:* `{m['name']}`")
        content = m.get("content")
        if isinstance(content, str):
            lines.append("")
            lines.append("```")
            lines.append(content)
            lines.append("```")
        elif isinstance(content, list):
            for part in content:
                ptype = part.get("type", "?") if isinstance(part, dict) else "?"
                if ptype == "text":
                    lines.append("")
                    lines.append("```")
                    lines.append(part.get("text", ""))
                    lines.append("```")
                else:
                    lines.append(f"*({ptype} part omitted)*")
        if m.get("tool_calls"):
            lines.append("")
            lines.append("*tool_calls:*")
            lines.append("```json")
            lines.append(json.dumps(m["tool_calls"], indent=2))
            lines.append("```")
        if m.get("tool_call_id"):
            lines.append(f"*tool_call_id:* `{m['tool_call_id']}`")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(f"## how to reply")
    lines.append("")
    lines.append(
        f"Write `io/replies/{req_id}.json` with either:\n"
        f"- `{{\"content\": \"...\"}}`\n"
        f"- `{{\"content\": null, \"tool_calls\": [...]}}`\n"
        f"- a full OpenAI response object\n"
        f"- `{{\"error\": \"message\"}}` to simulate an API failure (502)"
    )
    return "\n".join(lines)


def wrap_shorthand(reply: dict[str, Any], model: str) -> dict[str, Any]:
    """Turn a shorthand reply into a full OpenAI chat-completion response."""
    if "choices" in reply:
        # Already full-shape — return as-is, filling any missing top-level fields.
        out = dict(reply)
        out.setdefault("id", f"chatcmpl-{uuid.uuid4().hex[:24]}")
        out.setdefault("object", "chat.completion")
        out.setdefault("created", int(time.time()))
        out.setdefault("model", model)
        out.setdefault(
            "usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        )
        return out

    message: dict[str, Any] = {"role": "assistant"}
    if "content" in reply:
        message["content"] = reply["content"]
    else:
        message["content"] = None
    if "tool_calls" in reply:
        message["tool_calls"] = reply["tool_calls"]
        finish_reason = "tool_calls"
    else:
        finish_reason = reply.get("finish_reason", "stop")
    if "refusal" in reply:
        message["refusal"] = reply["refusal"]

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
        "usage": reply.get(
            "usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        ),
    }


def archive(req_id: str, request_envelope: dict[str, Any],
            md: str, reply_raw: dict[str, Any], wrapped: dict[str, Any]) -> None:
    """Move processed artefacts into archive/<timestamp>-<id>/."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ARCHIVE / f"{ts}-{req_id}"
    dest.mkdir(parents=True, exist_ok=True)
    atomic_write_json(dest / "request.json", request_envelope)
    atomic_write_text(dest / "request.md", md)
    atomic_write_json(dest / "reply_raw.json", reply_raw)
    atomic_write_json(dest / "response.json", wrapped)
    for stale in (
        PENDING / f"{req_id}.json",
        PENDING / f"{req_id}.md",
        REPLIES / f"{req_id}.json",
    ):
        if stale.exists():
            stale.unlink()


def extract_reply_tool_calls(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """Return tool calls from either shorthand or full OpenAI reply shapes."""
    if not isinstance(reply, dict):
        raise ValueError("reply root must be a JSON object")

    if "choices" in reply:
        choices = reply.get("choices")
        if not isinstance(choices, list) or not choices:
            return []
        first = choices[0]
        if not isinstance(first, dict):
            return []
        message = first.get("message") or {}
        if not isinstance(message, dict):
            return []
        tool_calls = message.get("tool_calls") or []
    else:
        tool_calls = reply.get("tool_calls") or []

    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be an array")
    return tool_calls


def validate_reply_payload(reply: dict[str, Any]) -> None:
    """Validate bridge reply details that downstream parsers depend on.

    `json.loads` only proves the outer file is valid JSON. PressArk and
    midsentence also expect every tool_call function.arguments value to be a
    JSON-encoded string, so catch that here before the response leaves the
    bridge.
    """
    tool_calls = extract_reply_tool_calls(reply)
    for i, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            raise ValueError(f"tool_calls[{i}] must be an object")
        fn = tc.get("function")
        if not isinstance(fn, dict):
            raise ValueError(f"tool_calls[{i}].function must be an object")
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            raise ValueError(
                f"tool_calls[{i}].function.arguments must be a JSON-encoded string"
            )
        if args.strip():
            try:
                json.loads(args)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"tool_calls[{i}].function.arguments failed json.loads: {exc}"
                ) from exc


# ---------------------------------------------------------------------------
# Auto-responder (v0.4)
# ---------------------------------------------------------------------------

AUTO_RESPOND_PROMPT_TEMPLATE = """Read {pending_md} and write your reply to \
{reply_path}. Touch nothing else.

You are {responder_identity}. The pending md contains the system prompt, tools, \
and conversation — respond to it exactly as the real model would to that same \
input via the API. No meta-awareness of this rig.

Reply file is one of:
  {{"content": "..."}}
  {{"content": null, "tool_calls": [{{"id":"call_1","type":"function","function":{{"name":"<tool>","arguments":"<json-string>"}}}}]}}
  {{"error": "..."}}

`arguments` must be a JSON-encoded string. ASCII punctuation only. Valid JSON \
in one atomic write.
"""


def build_auto_respond_prompt(req_id: str) -> str:
    pending_md = (PENDING / f"{req_id}.md").resolve()
    reply_path = (REPLIES / f"{req_id}.json").resolve()
    return AUTO_RESPOND_PROMPT_TEMPLATE.format(
        pending_md=pending_md,
        reply_path=reply_path,
        responder_identity=AUTO_RESPOND_IDENTITY,
    )


INVALID_JSON_REPAIR_PROMPT_TEMPLATE = """You are repairing one malformed \
claude-bridge reply file.

The original request is here:
  {pending_md}

The malformed reply is here:
  {bad_reply_path}

The bridge rejected it with:
  {parse_error}

Write exactly one file:
  {reply_path}

Repair rules:
- Preserve the assistant intent from the malformed reply.
- Fix JSON syntax only: missing commas, wrong closing braces/brackets, invalid
  punctuation, bad string escaping, or invalid tool_call argument escaping.
- Do not invent a different answer, change target IDs, change tool names, or
  add/remove tool calls unless the malformed file is truncated and cannot be
  repaired otherwise.
- The full reply file must be valid JSON and must be one accepted shape:
  {{"content": "..."}}
  {{"content": null, "tool_calls": [...]}}
  {{"error": "..."}}
  or a full OpenAI chat completion object.
- Every tool_call function.arguments value must be a JSON-encoded string whose
  contents also pass json.loads.
- If you cannot confidently repair the malformed reply, write valid JSON in
  this exact shape: {{"error": "invalid_json_repair_failed: <brief reason>"}}
- Edit nothing else and create no helper files.

Before writing, mentally run Python json.loads on the exact bytes of the reply
file and on every tool_call function.arguments string.
"""


def build_invalid_json_repair_prompt(
    req_id: str,
    bad_reply_path: Path,
    parse_error: str,
) -> str:
    pending_md = (PENDING / f"{req_id}.md").resolve()
    reply_path = (REPLIES / f"{req_id}.json").resolve()
    return INVALID_JSON_REPAIR_PROMPT_TEMPLATE.format(
        pending_md=pending_md,
        bad_reply_path=bad_reply_path.resolve(),
        parse_error=parse_error,
        reply_path=reply_path,
    )


def build_auto_responder_command(prompt: str) -> list[str]:
    if AUTO_RESPOND_BACKEND == "claude":
        return [
            AUTO_RESPOND_CLI,
            "-p", prompt,
            "--model", AUTO_RESPOND_MODEL,
            "--effort", AUTO_RESPOND_EFFORT,
            "--no-session-persistence",
            "--permission-mode", "bypassPermissions",
            "--tools", "Read,Write,Glob,Grep",
            "--output-format", "text",
        ]

    if AUTO_RESPOND_BACKEND == "codex":
        return [
            AUTO_RESPOND_CLI,
            "exec",
            "--model", AUTO_RESPOND_MODEL,
            "-c", f'model_reasoning_effort="{AUTO_RESPOND_EFFORT}"',
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox", AUTO_RESPOND_CODEX_SANDBOX,
            "--cd", str(ROOT),
            "--color", "never",
            prompt,
        ]

    raise ValueError(f"unsupported auto-responder backend: {AUTO_RESPOND_BACKEND}")


def format_command_for_log(cmd: list[str], prompt: str) -> str:
    safe: list[str] = []
    for arg in cmd:
        display = "<static-prompt>" if arg == prompt else arg
        safe.append(repr(display) if any(ch.isspace() for ch in display) else display)
    return " ".join(safe)


def spawn_auto_responder(req_id: str) -> subprocess.Popen | None:
    """Fire the selected CLI backend as a detached subprocess.

    Each spawn is a fresh, non-interactive agent. Claude uses `claude -p`
    with file-tool restrictions; Codex uses `codex exec` with the selected
    model and `model_reasoning_effort` override.

    Returns the Popen handle for logging or None on launch failure. Failures
    log but never raise — the bridge silently falls back to manual reply if
    the subprocess can't start, so the test rig stays operable.
    """
    prompt = build_auto_respond_prompt(req_id)
    cmd = build_auto_responder_command(prompt)
    log_path = ARCHIVE / f"auto-respond-{req_id}.log"
    try:
        log_fh = open(log_path, "wb")
        # Tag the log with the spawn command so forensics are easy.
        log_fh.write(f"# claude-bridge auto-responder spawn\n".encode("utf-8"))
        log_fh.write(f"# req_id: {req_id}\n".encode("utf-8"))
        log_fh.write(f"# backend: {AUTO_RESPOND_BACKEND}\n".encode("utf-8"))
        log_fh.write(f"# cmd: {format_command_for_log(cmd, prompt)}\n".encode("utf-8"))
        log_fh.write(f"# (static prompt body suppressed — same per call; see AUTO_RESPOND_PROMPT_TEMPLATE)\n".encode("utf-8"))
        log_fh.write(b"# ---\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(ROOT),
        )
        print(f"[claude-bridge] auto-responder spawned for {req_id} "
              f"(pid={proc.pid}, backend={AUTO_RESPOND_BACKEND}, "
              f"model={AUTO_RESPOND_MODEL}, log={log_path.name})",
              flush=True)
        return proc
    except (OSError, FileNotFoundError) as exc:
        print(f"[claude-bridge] auto-responder FAILED to spawn for {req_id}: {exc}",
              flush=True)
        return None


def quarantine_invalid_reply(req_id: str, exc: "InvalidReplyError", attempt: int) -> Path:
    """Move the rejected reply out of io/replies before repair starts."""
    repair_dir = ARCHIVE / f"invalid-json-repair-{req_id}"
    repair_dir.mkdir(parents=True, exist_ok=True)
    bad_path = repair_dir / f"attempt-{attempt}.bad.json"
    meta_path = repair_dir / f"attempt-{attempt}.meta.json"
    target = REPLIES / f"{req_id}.json"

    if target.exists():
        try:
            target.replace(bad_path)
        except OSError:
            atomic_write_text(bad_path, exc.contents)
            try:
                target.unlink()
            except OSError:
                pass
    else:
        atomic_write_text(bad_path, exc.contents)

    atomic_write_json(
        meta_path,
        {
            "req_id": req_id,
            "attempt": attempt,
            "parse_error": exc.parse_error,
            "byte_length": len(exc.contents),
            "quarantined_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return bad_path


def run_repair_subprocess(req_id: str, attempt: int, prompt: str) -> int | None:
    """Run the selected CLI synchronously for a bounded JSON repair attempt."""
    repair_dir = ARCHIVE / f"invalid-json-repair-{req_id}"
    repair_dir.mkdir(parents=True, exist_ok=True)
    log_path = repair_dir / f"attempt-{attempt}.log"
    cmd = build_auto_responder_command(prompt)
    try:
        with open(log_path, "wb") as log_fh:
            log_fh.write(b"# claude-bridge invalid-json repair\n")
            log_fh.write(f"# req_id: {req_id}\n".encode("utf-8"))
            log_fh.write(f"# attempt: {attempt}\n".encode("utf-8"))
            log_fh.write(f"# backend: {AUTO_RESPOND_BACKEND}\n".encode("utf-8"))
            log_fh.write(f"# cmd: {format_command_for_log(cmd, prompt)}\n".encode("utf-8"))
            log_fh.write(b"# ---\n")
            log_fh.flush()
            result = subprocess.run(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(ROOT),
                timeout=INVALID_JSON_REPAIR_TIMEOUT_S,
                check=False,
            )
            return result.returncode
    except subprocess.TimeoutExpired:
        with open(log_path, "ab") as log_fh:
            log_fh.write(
                f"\n# repair timed out after {INVALID_JSON_REPAIR_TIMEOUT_S}s\n".encode(
                    "utf-8"
                )
            )
        return None
    except (OSError, FileNotFoundError) as run_exc:
        with open(log_path, "ab") as log_fh:
            log_fh.write(f"\n# repair failed to start: {run_exc}\n".encode("utf-8"))
        return None


class InvalidReplyError(Exception):
    """The reply file exists but is persistently invalid.

    Raised by wait_for_reply when the same byte sequence fails json.loads
    `INVALID_JSON_STABILITY_RETRIES` times in a row. Without this, broken
    replies would make the bridge spin until TIMEOUT_S (30 min default).
    Observed 6× across iter-7→iter-9 from Sonnet sub-agents producing
    syntactically invalid JSON (unescaped quotes inside content, off-by-one
    closing brackets).
    """

    def __init__(self, req_id: str, parse_error: str, contents: str) -> None:
        super().__init__(f"invalid JSON in reply for {req_id}: {parse_error}")
        self.req_id = req_id
        self.parse_error = parse_error
        self.contents = contents


INVALID_JSON_STABILITY_RETRIES = int(os.environ.get("CLAUDE_BRIDGE_INVALID_JSON_RETRIES", "8"))


async def wait_for_reply(req_id: str, timeout_s: float | None = None) -> dict[str, Any]:
    """Poll for io/replies/<id>.json until it appears or timeout.

    Raises InvalidReplyError when the file exists but is persistently
    unparseable — the same byte fingerprint failing json.loads
    INVALID_JSON_STABILITY_RETRIES times in a row. That's a real bug to
    surface, not something to spin on for 30 minutes.
    """
    target = REPLIES / f"{req_id}.json"
    deadline = time.monotonic() + (TIMEOUT_S if timeout_s is None else timeout_s)
    last_fingerprint: tuple[int, str] | None = None
    stable_parse_failures = 0
    last_parse_error = ""
    last_bad_contents = ""
    while time.monotonic() < deadline:
        if target.exists():
            try:
                contents = target.read_text(encoding="utf-8")
            except OSError:
                await asyncio.sleep(POLL_S)
                continue
            try:
                reply = json.loads(contents)
                validate_reply_payload(reply)
                return reply
            except (json.JSONDecodeError, ValueError) as exc:
                # Fingerprint: (length, hex of last 32 bytes). Sub-agent
                # mistakes usually surface as wrong bracket counts at EOF,
                # so the tail is a good change-detector.
                tail = contents.encode("utf-8", errors="replace")[-32:].hex()
                fingerprint: tuple[int, str] = (len(contents), tail)
                if fingerprint == last_fingerprint:
                    stable_parse_failures += 1
                else:
                    last_fingerprint = fingerprint
                    stable_parse_failures = 1
                last_parse_error = str(exc)
                last_bad_contents = contents
                if stable_parse_failures >= INVALID_JSON_STABILITY_RETRIES:
                    raise InvalidReplyError(req_id, last_parse_error, last_bad_contents) from exc
                await asyncio.sleep(POLL_S)
                continue
        await asyncio.sleep(POLL_S)
    wait_s = TIMEOUT_S if timeout_s is None else timeout_s
    raise TimeoutError(f"no reply for {req_id} within {wait_s}s")


async def wait_for_reply_with_repair(req_id: str) -> dict[str, Any]:
    """Wait for a reply and optionally repair invalid auto-responder JSON."""
    try:
        return await wait_for_reply(req_id)
    except InvalidReplyError as first_exc:
        if not (AUTO_RESPOND and INVALID_JSON_REPAIR and INVALID_JSON_REPAIR_ATTEMPTS > 0):
            raise

        current_exc = first_exc
        for attempt in range(1, INVALID_JSON_REPAIR_ATTEMPTS + 1):
            bad_path = quarantine_invalid_reply(req_id, current_exc, attempt)
            prompt = build_invalid_json_repair_prompt(
                req_id,
                bad_path,
                current_exc.parse_error,
            )
            print(
                f"[claude-bridge] invalid-json repair attempt {attempt}/{INVALID_JSON_REPAIR_ATTEMPTS} "
                f"for {req_id} (backend={AUTO_RESPOND_BACKEND}, bad={bad_path.name})",
                flush=True,
            )
            returncode = await asyncio.to_thread(
                run_repair_subprocess,
                req_id,
                attempt,
                prompt,
            )
            if returncode not in (0, None):
                print(
                    f"[claude-bridge] invalid-json repair attempt {attempt} for {req_id} "
                    f"exited {returncode}; checking for reply anyway",
                    flush=True,
                )

            try:
                repaired = await wait_for_reply(
                    req_id,
                    timeout_s=INVALID_JSON_REPAIR_TIMEOUT_S,
                )
                print(
                    f"[claude-bridge] invalid-json repair accepted {req_id} "
                    f"on attempt {attempt}",
                    flush=True,
                )
                return repaired
            except InvalidReplyError as repair_exc:
                current_exc = repair_exc
                print(
                    f"[claude-bridge] invalid-json repair attempt {attempt} "
                    f"still invalid for {req_id}: {repair_exc.parse_error}",
                    flush=True,
                )
            except TimeoutError as timeout_exc:
                current_exc = InvalidReplyError(
                    req_id,
                    f"repair attempt {attempt} produced no valid reply: {timeout_exc}",
                    current_exc.contents,
                )
                print(
                    f"[claude-bridge] invalid-json repair attempt {attempt} "
                    f"timed out for {req_id}",
                    flush=True,
                )

        raise current_exc


# v0.2 (2026-05-12): client-disconnect orphan drainer.
# When FastAPI cancels chat_completions mid-wait, the reply file (if it
# eventually arrives) used to sit in io/replies/ forever. Observed twice on
# sub-agent rounds that took 20+ sec — PressArk's HTTP client to the bridge
# closed before SSE was consumed, the handler task was cancelled, archive()
# never ran. This drainer runs detached, catches the late reply, and labels it
# as a disconnect so the inbox stays clean and forensics are easy.
ORPHAN_DRAIN_GRACE_S = float(os.environ.get("CLAUDE_BRIDGE_ORPHAN_GRACE", "30"))


async def _drain_orphan(req_id: str, envelope: dict[str, Any], md: str) -> None:
    """After a client-disconnect, watch briefly for a late reply and archive
    it. Survives the cancelled request's task because chat_completions spawns
    this with asyncio.create_task().
    """
    target = REPLIES / f"{req_id}.json"
    deadline = time.monotonic() + ORPHAN_DRAIN_GRACE_S
    while time.monotonic() < deadline:
        if target.exists():
            try:
                reply = json.loads(target.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                await asyncio.sleep(POLL_S)
                continue
            wrapped = {
                "orphan": True,
                "reason": "client_disconnect",
                "note": "client cancelled the streaming response before the reply was consumed; archived for forensics",
                "reply": reply,
            }
            archive(req_id, envelope, md, reply, wrapped)
            print(f"[claude-bridge] orphan-archived {req_id} (client disconnect, reply landed at +{time.monotonic() - (deadline - ORPHAN_DRAIN_GRACE_S):.1f}s)",
                  flush=True)
            return
        await asyncio.sleep(POLL_S)

    # No reply within grace. Move pending files into a labeled subdir so they
    # don't clog pending/ and so future iterations know this was a
    # disconnect-with-no-reply (e.g. sub-agent dead, or chain abandoned).
    pending_json = PENDING / f"{req_id}.json"
    pending_md   = PENDING / f"{req_id}.md"
    if pending_json.exists() or pending_md.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = ARCHIVE / f"orphan-no-reply-{ts}-{req_id}"
        dest.mkdir(parents=True, exist_ok=True)
        if pending_json.exists():
            pending_json.rename(dest / f"{req_id}.json")
        if pending_md.exists():
            pending_md.rename(dest / f"{req_id}.md")
        print(f"[claude-bridge] orphan-no-reply-archived {req_id} (no reply within {ORPHAN_DRAIN_GRACE_S}s of disconnect)",
              flush=True)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "port": PORT,
        "io": str(IO_DIR),
        "timeout_s": TIMEOUT_S,
        "pending": len(list(PENDING.glob("*.json"))),
        "archived": len(list(ARCHIVE.glob("*"))),
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    """Minimal /v1/models stub so clients that probe it don't fail."""
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": "claude-bridge", "object": "model", "created": now, "owned_by": "claude-bridge"},
        ],
    }


def sse_chunks_from_response(resp: dict[str, Any]) -> list[str]:
    """Split a completed chat-completion response into SSE `data:` chunks.

    Important: parallel tool_calls must be emitted with **per-call `index`**
    fields. OpenAI-compatible parsers (incl. PressArk and midsentence) bucket
    tool_calls by `index` and *append* `function.arguments` strings within a
    bucket. If multiple tool_calls share the same index, their arguments get
    concatenated and the dispatcher sees a single malformed tool. The fix is
    to emit each tool_call in its own delta with its index explicitly set.
    """
    resp_id = resp.get("id", f"chatcmpl-{uuid.uuid4().hex[:24]}")
    model   = resp.get("model", "claude-bridge")
    created = resp.get("created", int(time.time()))
    choice  = (resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish  = choice.get("finish_reason", "stop")

    def chunk(delta: dict[str, Any], finish_reason: Any = None) -> str:
        payload = {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    out = [chunk({"role": message.get("role", "assistant")})]

    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        # One chunk per tool_call, with an explicit index. Inside each chunk
        # the tool_call carries id, type, name, and the full arguments string
        # — equivalent to a single-shot stream of that tool_call.
        for i, tc in enumerate(tool_calls):
            fn = tc.get("function") or {}
            tc_delta = {
                "index": i,
                "id":    tc.get("id"),
                "type":  tc.get("type", "function"),
                "function": {
                    "name":      fn.get("name", ""),
                    "arguments": fn.get("arguments", "") or "",
                },
            }
            out.append(chunk({"tool_calls": [tc_delta]}))
    else:
        content = message.get("content") or ""
        if content:
            out.append(chunk({"content": content}))

    out.append(chunk({}, finish))
    out.append("data: [DONE]\n\n")
    return out


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc

    stream = bool(body.get("stream"))

    req_id = uuid.uuid4().hex[:12]
    envelope = {
        "id": req_id,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "client": request.client.host if request.client else None,
        "headers": sanitize_headers(dict(request.headers)),
        "query": dict(request.query_params),
        "stream": stream,
        "body": body,
    }

    ensure_dirs()
    atomic_write_json(PENDING / f"{req_id}.json", envelope)
    md = render_markdown(req_id, body)
    atomic_write_text(PENDING / f"{req_id}.md", md)

    print(f"[claude-bridge] pending request {req_id} "
          f"(model={body.get('model', '?')}, "
          f"messages={len(body.get('messages', []))}, "
          f"stream={stream})",
          flush=True)

    # v0.4: auto-responder. Fire `claude -p ...` as a detached subprocess if
    # enabled. The subprocess reads the pending md, writes the reply file.
    # wait_for_reply below picks up the result as usual — no special-casing.
    if AUTO_RESPOND:
        spawn_auto_responder(req_id)

    try:
        reply = await wait_for_reply_with_repair(req_id)
    except asyncio.CancelledError:
        # Client gave up before we could deliver. Hand off to a detached
        # task that watches briefly for a late reply (sub-agents commonly
        # finish writing AFTER the disconnect, especially on long rounds)
        # and archive it if it arrives — keeps the inbox clean.
        print(f"[claude-bridge] client disconnected mid-wait {req_id} — starting orphan drainer ({ORPHAN_DRAIN_GRACE_S:.0f}s grace)",
              flush=True)
        asyncio.create_task(_drain_orphan(req_id, envelope, md))
        raise
    except InvalidReplyError as exc:
        # v0.3 (2026-05-12): persistent invalid JSON. Don't spin for 30 min —
        # archive the bad reply with a clear reason and return 502 so the
        # caller can move on. Observed 6× across iter-7→iter-9 from Sonnet
        # sub-agents emitting broken bracket counts and unescaped quotes.
        err_msg = f"reply file failed json.loads after {INVALID_JSON_STABILITY_RETRIES} stable retries: {exc.parse_error}"
        archive(
            req_id, envelope, md,
            {"error": "invalid_json", "parse_error": exc.parse_error, "raw_bytes": exc.contents[:4096]},
            {"error": {"message": err_msg, "type": "invalid_json_reply",
                       "parse_error": exc.parse_error,
                       "reply_byte_length": len(exc.contents)}},
        )
        print(f"[claude-bridge] invalid-json archived {req_id} ({len(exc.contents)} bytes) — {exc.parse_error}",
              flush=True)
        if stream:
            err_payload = {"error": {"message": err_msg, "type": "invalid_json_reply"}}
            async def invalid_json_stream():
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(invalid_json_stream(), media_type="text/event-stream",
                                     status_code=502)
        return JSONResponse(
            status_code=502,
            content={"error": {"message": err_msg, "type": "invalid_json_reply"}},
        )
    except TimeoutError as exc:
        # Bind the message before defining the inner async generator: Python
        # implicitly `del`s `exc` when the except block exits, so any closure
        # that referenced `exc` directly would NameError when run later.
        err_msg = str(exc)
        archive(req_id, envelope, md,
                {"error": err_msg},
                {"error": {"message": err_msg, "type": "timeout"}})
        if stream:
            async def timeout_stream():
                err = {"error": {"message": err_msg, "type": "timeout"}}
                yield f"data: {json.dumps(err)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(timeout_stream(), media_type="text/event-stream",
                                     status_code=504)
        return JSONResponse(
            status_code=504,
            content={"error": {"message": err_msg, "type": "timeout"}},
        )

    if "error" in reply and "choices" not in reply:
        wrapped = {"error": {"message": str(reply["error"]), "type": "bridge_error"}}
        archive(req_id, envelope, md, reply, wrapped)
        if stream:
            async def err_stream():
                yield f"data: {json.dumps(wrapped)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(err_stream(), media_type="text/event-stream",
                                     status_code=502)
        return JSONResponse(status_code=502, content=wrapped)

    wrapped = wrap_shorthand(reply, body.get("model", "claude-bridge"))
    archive(req_id, envelope, md, reply, wrapped)
    print(f"[claude-bridge] resolved {req_id} ({'stream' if stream else 'json'})",
          flush=True)

    if stream:
        chunks = sse_chunks_from_response(wrapped)

        async def event_source():
            for c in chunks:
                yield c

        return StreamingResponse(event_source(), media_type="text/event-stream")

    return JSONResponse(status_code=200, content=wrapped)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_dirs()
    print(f"claude-bridge listening on http://127.0.0.1:{PORT}", flush=True)
    print(f"  OpenAI base_url : http://127.0.0.1:{PORT}/v1", flush=True)
    print(f"  inbox           : {PENDING}", flush=True)
    print(f"  replies drop    : {REPLIES}", flush=True)
    print(f"  archive         : {ARCHIVE}", flush=True)
    print(f"  timeout         : {TIMEOUT_S}s", flush=True)
    if AUTO_RESPOND:
        print(f"  auto-respond    : ENABLED (backend={AUTO_RESPOND_BACKEND!r}, "
              f"cli={AUTO_RESPOND_CLI!r}, model={AUTO_RESPOND_MODEL!r}, "
              f"effort={AUTO_RESPOND_EFFORT!r}, "
              f"timeout={AUTO_RESPOND_TIMEOUT_S}s)",
              flush=True)
        print(f"  json repair     : {'enabled' if INVALID_JSON_REPAIR else 'disabled'} "
              f"(attempts={INVALID_JSON_REPAIR_ATTEMPTS}, "
              f"timeout={INVALID_JSON_REPAIR_TIMEOUT_S}s)",
              flush=True)
    else:
        print(f"  auto-respond    : disabled (set CLAUDE_BRIDGE_AUTO_RESPOND=1 to enable)",
              flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
