#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tiny stand-in for a vkllm server, for trying the app without one.

Serves /api/tags and a streamed /api/chat that replies with some markdown.
Text models report a small context window (4096 tokens) and token counts,
so the context meter fills and auto-compact runs after a few messages.
On the first message of a turn it calls some of the tools it is offered: the
folder tools, and the first tool of an MCP server.
Run: python3 tools/mock_server.py [port]   (default 11434)
"""
import base64
import json
import struct
import zlib
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = """## Hello from the mock server

You said: **{prompt}**

Here is a list:

- one
- two with `inline code`

```rust
fn main() {{
    println!("hi");
}}
```

| Model | Kind |
|-------|------|
| flux2-klein | image |
"""


CONTEXT_LENGTH = 4096


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/tags":
            self.json({"models": [{"name": "llama3.2:3b"}, {"name": "qwen3:8b"}, {"name": "x/flux2-klein:4b"}, {"name": "mxbai-embed-large:latest"}]})
        elif self.path == "/api/ps":
            self.json({"models": []})
        else:
            self.send_error(404)

    def json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/show":
            name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            caps = ["image"] if "flux" in name else ["embedding"] if "embed" in name else ["completion", "tools"]
            self.json({"capabilities": caps, "parameters": f"num_ctx {CONTEXT_LENGTH}"})
            return
        if self.path == "/api/generate":
            self.generate()
            return
        if self.path != "/api/chat":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = request["messages"][-1]["content"]
        last = request["messages"][-1]
        prompt_tokens = len(json.dumps(request["messages"])) // 4
        if request.get("stream") is False:
            # A compaction summary.
            sys.stderr.write(f"summary model={request['model']} prompt_chars={len(prompt)}\n")
            summary = "Goal: what the first message asks.\nDone so far: the mock replied a few times.\nNext steps: keep going."
            self.json({"model": request["model"], "message": {"role": "assistant", "content": summary}, "done": True})
            return
        sys.stderr.write(
            f"request model={request['model']} messages={len(request['messages'])} tools={bool(request.get('tools'))} "
            f"roles={[m['role'] for m in request['messages']]} "
            f"images={len(last.get('images', []))} has_file={'<file name=' in prompt}\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        if request.get("tools") and last["role"] == "user":
            # Ask to use tools, the way a tool-capable model would. A project's
            # orchestrator starts two agents on the user's messages.
            names = [t["function"]["name"] for t in request["tools"]]
            if "create_agent" in names and "[Message from agent" not in prompt:
                calls = [
                    {"function": {"name": "create_agent", "arguments": {"name": name, "task": f"Work on the {name} part."}}}
                    for name in ("first", "second")
                ]
            elif "create_agent" in names:
                calls = [{"function": {"name": "check_agents", "arguments": {}}}]
            else:
                calls = [] if "run_command" not in names else [
                    {"function": {"name": "list_directory", "arguments": {"path": "."}}},
                    {"function": {"name": "run_command", "arguments": {"program": "echo", "args": ["hello from", "a command"]}}},
                ]
            calls += [sample_call(t["function"]) for t in request["tools"] if "__" in t["function"]["name"]][:1]
            chunk = {"model": request["model"], "message": {"role": "assistant", "content": "Let me look.", "tool_calls": calls}, "done": False}
            self.wfile.write((json.dumps(chunk) + "\n").encode())
            self.wfile.write((json.dumps({"model": request["model"], "done": True, "prompt_eval_count": prompt_tokens, "eval_count": 40}) + "\n").encode())
            return
        if last["role"] == "tool":
            prompt = "tool results: " + " | ".join(m["content"].splitlines()[0] for m in request["messages"] if m["role"] == "tool")
        text = REPLY.format(prompt=prompt)
        for i in range(0, len(text), 6):
            chunk = {"model": request["model"], "message": {"role": "assistant", "content": text[i:i + 6]}, "done": False}
            self.wfile.write((json.dumps(chunk) + "\n").encode())
            self.wfile.flush()
            time.sleep(0.01)
        done = {"model": request["model"], "done": True, "prompt_eval_count": prompt_tokens, "eval_count": len(text) // 4}
        self.wfile.write((json.dumps(done) + "\n").encode())


    def generate(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sys.stderr.write(f"generate model={request['model']} prompt={request['prompt']!r} "
                         f"size={request.get('width')}x{request.get('height')} steps={request.get('steps')}\n")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        total = request.get("steps") or 4
        for i in range(1, total + 1):
            self.wfile.write((json.dumps({"completed": i, "total": total, "done": False}) + "\n").encode())
            self.wfile.flush()
            time.sleep(0.3)
        image = base64.b64encode(solid_png(request.get("width") or 256, request.get("height") or 256)).decode()
        self.wfile.write((json.dumps({"done": True, "image": image, "response": ""}) + "\n").encode())


def sample_call(tool):
    """A call to an MCP server's tool, with a simple value for each argument."""
    samples = {"integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}
    parameters = tool["parameters"]
    names = parameters.get("required", [])
    arguments = {n: samples.get(str(parameters["properties"][n].get("type")), "example") for n in names}
    return {"function": {"name": tool["name"], "arguments": arguments}}


def solid_png(width, height):
    """A plain PNG with a gradient, so the app has something to show."""
    rows = b"".join(
        b"\x00" + b"".join(bytes((x * 255 // width, 80, y * 255 // height)) for x in range(width)) for y in range(height)
    )
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11434
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
