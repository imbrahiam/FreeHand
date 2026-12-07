"""Standard-library transport to the person's own, signed-in Claude Code CLI (`claude`), for Claude Pro and Max plans.

Anthropic only lets its official runtime spend a Claude subscription, so Freehand does not hold a Claude token: each
model call runs `claude -p` for exactly one assistant message. The transcript before the last message is written as a
throwaway Claude Code session file and resumed, the last message goes in on stdin, and Freehand's tools are declared
through a stub MCP server that never runs anything. When the assistant message ends, the process is stopped and the
tool calls come back to Freehand's own loop, as they do on every other provider.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

try:
    from . import auth
except ImportError:
    import auth

PREFIX = "mcp__freehand__"           # how Claude Code names the tools of the MCP server called "freehand"
TOOLS_SERVER = Path(__file__).resolve().parent / "claude_tools.py"
INSTALL = "Install Claude Code first (https://claude.com/claude-code), then run `freehand login claude`."
LOGIN = "Not signed in to Claude Code with a Claude plan. Run `freehand login claude`."
MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"]
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Credentials in the environment would make Claude Code bill an API key or another account instead of the plan.
UNSET = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
         "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
CONTINUE = "[harness] continue"


class ClaudeCodeError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def binary() -> str | None:
    return shutil.which(os.environ.get("FREEHAND_CLAUDE_BIN") or "claude")


def available() -> bool:
    return binary() is not None


def environment() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in UNSET}
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def cached_status() -> dict[str, Any]:
    try:
        data = json.loads((auth.home() / "claude-status.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(status: dict[str, Any]) -> None:
    # Display metadata only. The sign-in itself stays in Claude Code's own credential store.
    data = {"authenticated": bool(status.get("authenticated")), "email": str(status.get("email") or ""),
            "plan": str(status.get("plan") or "")}
    path = auth.home() / "claude-status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(data, f)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def status() -> dict[str, Any]:
    """Claude Code's own report of its sign-in, reduced to what Freehand shows."""
    exe = binary()
    if not exe:
        raise ClaudeCodeError(INSTALL)
    try:
        out = subprocess.run([exe, "auth", "status", "--json"], capture_output=True, text=True, timeout=30,
                             env=environment(), stdin=subprocess.DEVNULL)
        data = json.loads(out.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise ClaudeCodeError("Could not read Claude Code's sign-in status (`claude auth status`).") from None
    result = {"authenticated": bool(data.get("loggedIn")) and data.get("authMethod") == "claude.ai",
              "email": data.get("email") or "", "plan": data.get("subscriptionType") or ""}
    remember(result)
    return result


def ready() -> bool:
    if not available():
        return False
    cached = cached_status()
    if "authenticated" in cached:
        return bool(cached["authenticated"])
    try:
        return bool(status()["authenticated"])
    except ClaudeCodeError:
        return False


def login() -> dict[str, Any]:
    """Claude Code's own browser sign-in, in this terminal."""
    exe = binary()
    if not exe:
        raise ClaudeCodeError(INSTALL)
    try:
        subprocess.run([exe, "auth", "login", "--claudeai"], env=environment(), check=False)
    except OSError:
        raise ClaudeCodeError("Could not start `claude auth login`.") from None
    return status()


def logout() -> dict[str, Any]:
    exe = binary()
    if not exe:
        raise ClaudeCodeError(INSTALL)
    subprocess.run([exe, "auth", "logout"], env=environment(), check=False, capture_output=True,
                   stdin=subprocess.DEVNULL, timeout=60)
    return status()


# ---- one model call ------------------------------------------------------------------------------------------------ #
def wire_tools(blocks: Any, add: bool) -> Any:
    """Tool names as Claude Code sees them (add) or as Freehand runs them (remove)."""
    if not isinstance(blocks, list):
        return blocks
    out = []
    for b in blocks:
        if isinstance(b, dict) and b.get("type") == "tool_use":
            name = str(b.get("name") or "")
            if add and not name.startswith(PREFIX):
                name = PREFIX + name
            elif not add and name.startswith(PREFIX):
                name = name[len(PREFIX):]
            b = {k: v for k, v in b.items() if k != "caller"}
            b["name"] = name
        out.append(b)
    return out


def split(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(history for the session file, the message to send). The sent message must be a plain user message: Claude Code
    drops a tool call left open at the end of a resumed session, so tool results stay in the history."""
    messages = [dict(m, role="user") if m.get("role") == "system" else m for m in messages]
    messages = [dict(m, content=[{"type": "text", "text": m["content"]}]) if isinstance(m.get("content"), str)
                else m for m in messages]
    if not messages or messages[-1].get("role") != "user":
        return messages, {"role": "user", "content": [{"type": "text", "text": CONTINUE}]}
    last = messages[-1]
    results = [b for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    rest = [b for b in last["content"] if not (isinstance(b, dict) and b.get("type") == "tool_result")]
    if not results:
        return messages[:-1], last
    history = messages[:-1] + [{"role": "user", "content": results}]
    return history, {"role": "user", "content": rest or [{"type": "text", "text": CONTINUE}]}


def session_file(history: list[dict[str, Any]], path: Path, cwd: str) -> str:
    sid = str(uuid.uuid4())
    parent = None
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
    with path.open("w", encoding="utf-8") as f:
        for m in history:
            me = str(uuid.uuid4())
            role = "assistant" if m.get("role") == "assistant" else "user"
            message = {"role": role, "content": wire_tools(m.get("content"), True)}
            f.write(json.dumps({"parentUuid": parent, "isSidechain": False, "type": role, "message": message,
                                "uuid": me, "timestamp": stamp, "userType": "external", "cwd": cwd,
                                "sessionId": sid}) + "\n")
            parent = me
    return sid


def command(exe: str, model: str, effort: str | None, files: dict[str, Path], resume: bool) -> list[str]:
    cmd = [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--include-partial-messages", "--model", model, "--system-prompt-file", str(files["prompt"]),
           "--tools", "", "--strict-mcp-config", "--mcp-config", str(files["mcp"]), "--setting-sources", "",
           "--disable-slash-commands", "--no-session-persistence", "--max-turns", "1"]
    if resume:
        cmd += ["--resume", str(files["session"]), "--fork-session"]
    if effort in EFFORTS:
        cmd += ["--effort", str(effort)]
    return cmd


def failure(data: dict[str, Any]) -> ClaudeCodeError:
    """A fixed explanation per kind: Claude Code's raw errors can carry account details."""
    kind = str(data.get("error") or data.get("subtype") or "")
    text = str(data.get("result") or "")
    if kind in ("authentication_failed", "oauth_org_not_allowed") or "login" in text.lower():
        return ClaudeCodeError("Claude Code's sign-in was not accepted. Run `freehand login claude`.", 401)
    if kind in ("rate_limit", "billing_error") or "limit" in text.lower():
        return ClaudeCodeError("Your Claude plan's usage limit is reached; it resets later (see claude.ai/settings"
                               "/usage).", 429)
    if "prompt is too long" in text.lower() or "context" in text.lower():
        return ClaudeCodeError("prompt is too long: the context no longer fits the model's window.", 400)
    return ClaudeCodeError("Claude Code could not complete the request" + (f": {text[:300]}" if text else "."),
                           int(data.get("status") or 502))


def call(*, exe: str, model: str, prompt: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
         effort: str | None, cwd: str, timeout: float, emit: Callable[[str, dict[str, Any]], Any],
         check: Callable[[], Any], started: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """One assistant message: {"content", "stop_reason", "usage", "model"} in the Messages API's shapes."""
    scratch = Path(tempfile.mkdtemp(prefix="freehand-claude-"))
    proc = None
    try:
        files = {"prompt": scratch / "prompt.md", "tools": scratch / "tools.json", "mcp": scratch / "mcp.json",
                 "session": scratch / "session.jsonl"}
        files["prompt"].write_text(prompt, encoding="utf-8")
        files["tools"].write_text(json.dumps(tools), encoding="utf-8")
        files["mcp"].write_text(json.dumps({"mcpServers": {"freehand": {
            "type": "stdio", "command": sys.executable, "args": ["-I", str(TOOLS_SERVER), str(files["tools"])]}}}),
            encoding="utf-8")
        history, last = split(messages)
        if history:
            session_file(history, files["session"], cwd)
        line = json.dumps({"type": "user", "message": {"role": "user", "content": wire_tools(last["content"], True)}})
        stderr = (scratch / "stderr.txt").open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(command(exe, model, effort, files, bool(history)), cwd=cwd if os.path.isdir(cwd)
                                    else str(scratch), env=environment(), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
                                    start_new_session=os.name != "nt")
        except OSError:
            raise ClaudeCodeError("Could not start Claude Code. " + INSTALL) from None
        finally:
            stderr.close()
        if started:
            started(proc)
        lines: Any = queue.Queue()

        def read() -> None:
            try:
                for raw in proc.stdout:
                    lines.put(raw)
            except (OSError, ValueError):
                pass
            finally:
                lines.put(None)
        threading.Thread(target=read, name="freehand-claude", daemon=True).start()
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        return collect(lines, timeout, emit, check, model)
    finally:
        if proc is not None:
            stop(proc)
        shutil.rmtree(scratch, ignore_errors=True)


def collect(lines: Any, timeout: float, emit: Callable[[str, dict[str, Any]], Any], check: Callable[[], Any],
            model: str) -> dict[str, Any]:
    first: str | None = None
    blocks: dict[int, dict[str, Any]] = {}
    kinds: dict[int, str] = {}
    usage: dict[str, Any] = {}
    stop_reason = None
    ended = False
    deadline = time.monotonic() + timeout
    while True:
        check()
        try:
            raw = lines.get(timeout=0.1)
        except queue.Empty:
            if time.monotonic() > deadline:
                raise ClaudeCodeError("Claude Code stopped answering; retry or check your connection.", 408)
            continue
        if raw is None:
            if stop_reason:
                break
            raise ClaudeCodeError("Claude Code ended without an answer. Check `claude auth status` and the model "
                                  "name.", 502)
        deadline = time.monotonic() + timeout
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        kind = data.get("type")
        if kind == "stream_event":
            event = data.get("event") or {}
            t = event.get("type")
            if t == "message_start":
                if first is not None:
                    continue
                first = (event.get("message") or {}).get("id") or "?"
                usage.update((event.get("message") or {}).get("usage") or {})
                model = (event.get("message") or {}).get("model") or model
            elif t == "content_block_start":
                kinds[event.get("index", 0)] = (event.get("content_block") or {}).get("type", "")
                if kinds[event.get("index", 0)] == "thinking":
                    emit("response.reasoning_summary_part.added", {})
            elif t == "content_block_delta":
                d = event.get("delta") or {}
                if d.get("type") == "text_delta":
                    emit("response.output_text.delta", {"delta": d.get("text", "")})
                elif d.get("type") == "thinking_delta":
                    emit("response.reasoning_summary_text.delta", {"delta": d.get("thinking", "")})
            elif t == "content_block_stop":
                emit("response.reasoning_summary_part.done" if kinds.get(event.get("index", 0)) == "thinking"
                     else "response.output_item.done", {})
            elif t == "message_delta":
                stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                usage.update(event.get("usage") or {})
            elif t == "message_stop" and stop_reason:
                emit("response.completed", {})
                ended = True
        elif kind == "assistant":
            message = data.get("message") or {}
            if data.get("error"):
                raise failure(data)
            if first is not None and message.get("id") not in (first, None):
                continue
            for b in message.get("content") or []:
                blocks[len(blocks)] = b
        elif kind == "rate_limit_event" and (data.get("rate_limit_info") or {}).get("status") == "rejected":
            raise failure({"error": "rate_limit"})
        elif kind == "result":
            if data.get("is_error") and not stop_reason:
                raise failure(data)
            if stop_reason:
                break
        # Claude Code prints each finished block as its own assistant line; wait for all of them.
        if ended and len(blocks) >= len(kinds):
            break
    return {"content": wire_tools([blocks[i] for i in sorted(blocks)], False), "stop_reason": stop_reason,
            "usage": usage, "model": model}


def stop(proc: Any) -> None:
    try:
        if proc.poll() is None:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass
    for pipe in (proc.stdin, proc.stdout):
        try:
            if pipe:
                pipe.close()
        except (OSError, ValueError):
            pass
