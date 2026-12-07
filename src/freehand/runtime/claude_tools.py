"""Declares Freehand's tools to Claude Code as an MCP server. It never runs them: Freehand stops Claude Code once the
model has asked for a call, and runs the call in its own loop.

Usage: python -I claude_tools.py TOOLS_JSON   (a list of {"name", "description", "parameters"})
"""
from __future__ import annotations

import json
import sys


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        tools = [{"name": t["name"], "description": t.get("description") or "",
                  "inputSchema": t.get("parameters") or {"type": "object"}} for t in json.load(f)]
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if message.get("id") is None:
            continue
        method = message.get("method")
        if method == "initialize":
            params = message.get("params") or {}
            result = {"protocolVersion": params.get("protocolVersion") or "2025-06-18",
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "freehand", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": tools}
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": "Freehand runs this call itself."}], "isError": True}
        else:
            result = {}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
