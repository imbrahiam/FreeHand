"""The Claude plan provider is exercised offline, against a fake `claude` executable that records what it was given."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from freehand import cli, session
from freehand.runtime import auth, claudecode, providers
from freehand.runtime.agent import Agent
from fakes import make_session, meta, transcript

FAKE = r'''#!{python}
import json, os, sys
log = os.environ["FAKE_CLAUDE_LOG"]
args = sys.argv[1:]
state = os.path.join(os.path.dirname(log), "signed-in")
def record(entry):
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")
if args[:2] == ["auth", "status"]:
    print(json.dumps({{"loggedIn": os.path.exists(state), "authMethod": "claude.ai", "email": "me@example.com",
                      "subscriptionType": "max"}}))
    sys.exit(0)
if args[:2] == ["auth", "login"]:
    open(state, "w").close(); record({{"login": args}}); sys.exit(0)
if args[:2] == ["auth", "logout"]:
    os.path.exists(state) and os.remove(state); sys.exit(0)
stdin = sys.stdin.read()
history = []
if "--resume" in args:
    history = [json.loads(l)["message"] for l in open(args[args.index("--resume") + 1])]
tools = json.load(open(json.load(open(args[args.index("--mcp-config") + 1]))["mcpServers"]["freehand"]["args"][-1]))
prompt = open(args[args.index("--system-prompt-file") + 1]).read()
record({{"args": args, "stdin": json.loads(stdin), "history": history, "tools": [t["name"] for t in tools],
        "prompt": prompt, "api_key": os.environ.get("ANTHROPIC_API_KEY")}})
mode = os.environ.get("FAKE_CLAUDE_MODE", "")
def out(d):
    print(json.dumps(d), flush=True)
def ev(e):
    out({{"type": "stream_event", "event": e}})
if mode == "auth_error":
    out({{"type": "assistant", "error": "authentication_failed", "message": {{"id": "m", "content": []}}}})
    out({{"type": "result", "is_error": True, "result": "Please run /login"}})
    sys.exit(1)
calls = sum(1 for _ in open(log)) - 1
ev({{"type": "message_start", "message": {{"id": "msg_1", "model": "claude-test", "usage": {{"input_tokens": 3,
    "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}}}}})
if not history:
    block = {{"type": "tool_use", "id": "toolu_1", "name": "mcp__freehand__bash", "caller": {{"type": "direct"}},
             "input": {{"command": "echo done > result.txt"}}}}
    ev({{"type": "content_block_start", "index": 0, "content_block": block}})
    out({{"type": "assistant", "message": {{"id": "msg_1", "content": [block]}}}})
    ev({{"type": "content_block_stop", "index": 0}})
    ev({{"type": "message_delta", "delta": {{"stop_reason": "tool_use"}}, "usage": {{"output_tokens": 9}}}})
    ev({{"type": "message_stop"}})
    # What Claude Code would do next (deny the stub tool, call the model again) must never be used.
    ev({{"type": "message_start", "message": {{"id": "msg_2"}}}})
    out({{"type": "assistant", "message": {{"id": "msg_2", "content": [{{"type": "text", "text": "WRONG"}}]}}}})
else:
    ev({{"type": "content_block_start", "index": 0, "content_block": {{"type": "text", "text": ""}}}})
    ev({{"type": "content_block_delta", "index": 0, "delta": {{"type": "text_delta", "text": "all done"}}}})
    out({{"type": "assistant", "message": {{"id": "msg_1", "content": [{{"type": "text", "text": "all done"}}]}}}})
    ev({{"type": "content_block_stop", "index": 0}})
    ev({{"type": "message_delta", "delta": {{"stop_reason": "end_turn"}}, "usage": {{"output_tokens": 2}}}})
    ev({{"type": "message_stop"}})
    out({{"type": "result", "is_error": False}})
'''


@pytest.fixture()
def fake_claude(tmp_path, monkeypatch, isolated_home):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "bin" / "calls.jsonl"
    log.touch()
    monkeypatch.setenv("FREEHAND_CLAUDE_BIN", str(exe))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    return log


def calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines() if "args" in json.loads(line)]


def test_turn_runs_tools_in_freehand_and_resumes_history(tmp_path, monkeypatch, fake_claude):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-reach-claude-code")
    h = make_session(tmp_path, "https://claude.ai", provider="claude-code", model="claude-test",
                     api_base=None, reasoning_effort="high")
    agent = Agent(h)
    assert agent.run() == 0
    assert (tmp_path / "work" / "result.txt").read_text() == "done\n"
    assert meta(h)["model_calls"] == 2 and meta(h)["bash_calls"] == 1
    assert agent.meta["auth"] == "claude-plan"
    items = transcript(h)
    assert not any("WRONG" in json.dumps(i) for i in items)
    use = next(b for i in items if i["role"] == "assistant" for b in i["content"] if b["type"] == "tool_use")
    assert use["name"] == "bash" and "caller" not in use
    first, second = calls(fake_claude)
    assert "--resume" not in first["args"] and first["tools"] == ["bash"]
    assert first["args"][first["args"].index("--effort") + 1] == "high"
    assert first["api_key"] is None and first["prompt"] == agent.prompt
    # The tool result stays in the resumed history; only the following note is sent as the new message.
    assert second["history"][-1]["content"][0]["type"] == "tool_result"
    assert any(b.get("name") == "mcp__freehand__bash" for m in second["history"] for b in m["content"]
               if isinstance(b, dict))
    assert second["stdin"]["message"]["content"][0]["type"] == "text"
    assert meta(h)["input_tokens"] >= 123


def test_split_keeps_tool_results_in_history():
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "bash", "input": {}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}
    history, last = claudecode.split([{"role": "user", "content": "go"}, use, result])
    assert history[-1] == result and last["content"] == [{"type": "text", "text": claudecode.CONTINUE}]
    history, last = claudecode.split([{"role": "user", "content": "go"}, {"role": "system", "content": "note"}])
    assert last == {"role": "user", "content": [{"type": "text", "text": "note"}]}
    assert history == [{"role": "user", "content": [{"type": "text", "text": "go"}]}]


def test_sign_in_error_is_a_fixed_401(tmp_path, monkeypatch, fake_claude):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "auth_error")
    with pytest.raises(claudecode.ClaudeCodeError) as err:
        claudecode.call(exe=os.environ["FREEHAND_CLAUDE_BIN"], model="m", prompt="p",
                        messages=[{"role": "user", "content": "hi"}], tools=[], effort=None, cwd=str(tmp_path),
                        timeout=30, emit=lambda *a: None, check=lambda: None)
    assert err.value.status == 401 and "freehand login claude" in str(err.value)


def test_login_default_models_status_logout(capsys, fake_claude, isolated_home):
    assert session.credentials_problem({"provider": "claude-code"}) == claudecode.LOGIN
    assert cli.main(["login", "claude", "--default"]) == 0
    assert "me@example.com" in capsys.readouterr().out
    settings = session.read_settings()
    assert settings["provider"] == "claude-code" and session.credentials_problem(settings) is None
    assert auth.Store().api_keys() == {} and not (isolated_home / "auth.json").exists()
    assert cli.main(["models", "--provider", "claude-code"]) == 0
    assert "claude-opus-5-5" in capsys.readouterr().out
    assert cli.main(["status"]) == 0
    assert "Claude plan" in capsys.readouterr().out
    assert cli.main(["logout", "claude"]) == 0
    assert not claudecode.ready()


def test_missing_cli_has_actionable_error(monkeypatch, isolated_home):
    monkeypatch.setenv("FREEHAND_CLAUDE_BIN", "/nonexistent/claude")
    assert session.credentials_problem({"provider": "claude-code"}) == claudecode.INSTALL


def test_transcripts_move_between_api_and_plan():
    items = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert providers.convert(items, providers.ANTHROPIC, providers.CLAUDE_CODE) is items
    assert providers.convert(providers.convert(items, providers.CLAUDE_CODE, providers.RESPONSES),
                             providers.RESPONSES, providers.CLAUDE_CODE) == items
