# AI_OWNED
"""A tiny MCP server for the tests: stdio, newline-delimited JSON-RPC, no SDK.

	python tests/fake_mcp.py

Tools: echo (logs and pings the client first), fail (isError), picture (an image),
slow (sleeps), crash (exits mid-call). tools/list is paged in two. FAKE_MCP_MODE=exit
exits before answering initialize; FAKE_MCP_PNG is the base64 image `picture` returns.
"""

import json
import os
import sys
import time

TOOLS = [
	{"name": "echo", "description": "Echo text back.",
	 "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
	{"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
	{"name": "picture", "description": "Return a picture.", "inputSchema": {"type": "object", "properties": {}}},
	{"name": "slow", "description": "Sleep, then answer.",
	 "inputSchema": {"type": "object", "properties": {"s": {"type": "number"}}}},
	{"name": "crash", "description": "Exit mid-call.", "inputSchema": {"type": "object", "properties": {}}},
]


def send(message):
	sys.stdout.write(json.dumps(message) + "\n")
	sys.stdout.flush()


def reply(mid, result):
	send({"jsonrpc": "2.0", "id": mid, "result": result})


def text(value, error=False):
	return {"content": [{"type": "text", "text": value}], "isError": error}


def main():
	print("fake mcp starting", file=sys.stderr, flush=True)
	if os.environ.get("FAKE_MCP_MODE") == "exit":
		sys.exit(7)
	for line in sys.stdin:
		message = json.loads(line)
		if "method" not in message or "id" not in message:
			continue  # notifications, and responses arriving late
		mid, method, params = message["id"], message["method"], message.get("params") or {}
		if method == "initialize":
			reply(mid, {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
			            "serverInfo": {"name": "fake", "version": "0"}})
		elif method == "tools/list":
			reply(mid, {"tools": TOOLS[2:]} if params.get("cursor") == "p2" else {"tools": TOOLS[:2], "nextCursor": "p2"})
		elif method == "tools/call":
			name, args = params["name"], params.get("arguments") or {}
			if name == "echo":
				# A notification and a server-to-client request first: the client must
				# skip the one and answer the other before this call can finish.
				send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "echoing"}})
				send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
				pong = json.loads(sys.stdin.readline())
				if pong.get("id") != "srv-1" or "result" not in pong:
					sys.exit(9)
				reply(mid, text(f"echo: {args.get('text', '')}"))
			elif name == "fail":
				reply(mid, text("the index is offline", error=True))
			elif name == "picture":
				reply(mid, {"content": [{"type": "text", "text": "a red square"},
				                        {"type": "image", "data": os.environ["FAKE_MCP_PNG"], "mimeType": "image/png"}]})
			elif name == "slow":
				time.sleep(float(args.get("s", 3)))
				reply(mid, text("slept"))
			elif name == "crash":
				os._exit(3)
			else:
				send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}})
		elif method == "ping":
			reply(mid, {})
		else:
			send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})


if __name__ == "__main__":
	main()
