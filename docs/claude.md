# Claude plan (Pro or Max) through Claude Code

Freehand can use your Claude Pro or Max plan instead of an Anthropic API key. Anthropic lets only its official
runtime spend a Claude plan, so Freehand never holds a Claude token: every model call goes through your own,
signed-in `claude` CLI.

```bash
freehand login claude --default     # signs Claude Code in if it is not already, and makes it the default
freehand                            # new sessions use claude-opus-5-5 on your plan
freehand --provider claude-code --model claude-sonnet-5-5 -p "fix the failing test"
freehand logout claude              # signs Claude Code out
```

In the terminal interface, `/login` lists it as **Continue with Claude**.

## How a call works

Each model call runs `claude -p` for exactly one assistant message:

- the transcript before the last message is written as a throwaway Claude Code session file and resumed with
  `--fork-session --no-session-persistence`, so nothing is added to `~/.claude/projects`;
- the last message (normally the status line after the tool results) is sent on stdin;
- Freehand's tools are declared through a stub MCP server (`runtime/claude_tools.py`) that never runs anything;
- when the assistant message ends, Freehand stops the process and runs the tool calls in its own loop.

Claude Code's built-in tools, settings files, hooks, skills, slash commands, CLAUDE.md files and other MCP servers are
all turned off for these calls. `ANTHROPIC_API_KEY` and similar variables are removed from its environment so the
plan, not an API key, is billed.

## Differences from the Anthropic API provider

- Claude Code puts a short fixed preamble before Freehand's prompt (an identity line and an environment section).
- The model sees the tool as `mcp__freehand__bash`; the transcript keeps the name `bash`.
- Harness notes are user text, not mid-conversation system messages.
- `request_extra`, `max_output_tokens` and gateways are not supported. `reasoning_effort` maps to `--effort`.
- Each call starts a `claude` process, which adds about a second. Prompt caching still applies.
- Requests count toward your Claude plan's usage limits. The cost Freehand shows is the API price equivalent.

`FREEHAND_CLAUDE_BIN` points Freehand at a `claude` executable that is not on `PATH`.
