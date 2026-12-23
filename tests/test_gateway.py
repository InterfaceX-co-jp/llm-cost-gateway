from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gateway as gw


class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    @property
    def state(self):
        return self.server.state

    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n" % len(data))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            state = self.state
            if state["mode"] == "down":
                self._json(503, {"status": "down"})
                return
            connections = 2 if state["mode"] == "busy" else 0
            self._json(
                200,
                {
                    "status": "ok",
                    "model": state["model"],
                    "warming": False,
                    "max_batch_size": 2,
                    "live": {"connections": connections, "waiting": 0},
                },
            )
            return
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": []})
            return
        self._json(404, {})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._json(404, {})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        state = self.state
        with self.server.lock:
            state["hits"] += 1
            state["last_body"] = body
            state["last_auth"] = self.headers.get("Authorization")
            mode = state["mode"]
        if mode == "fail503":
            self._json(503, {"error": {"message": "busy"}})
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"role": "assistant", "content": "hello"}}]},
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                },
            ]
            for event in events:
                self._chunk(("data: " + json.dumps(event) + "\n\n").encode("utf-8"))
            self._chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        self._json(
            200,
            {
                "id": "chatcmpl-test",
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        )


class FakeUpstream:
    def __init__(self, model: str):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
        self.server.state = {
            "mode": "ok",
            "model": model,
            "hits": 0,
            "last_body": None,
            "last_auth": None,
        }
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    @property
    def state(self):
        return self.server.state

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _http(port, path, payload=None, token=None):
    data = None
    headers = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class GatewayTests(unittest.TestCase):
    def setUp(self):
        os.environ["TEST_CLOUD_KEY"] = "cloud-key"
        os.environ["TEST_GW_TOKEN"] = "gateway-key"
        self.local = FakeUpstream("local-model")
        self.cloud = FakeUpstream("cloud-model")
        self.addCleanup(self.local.close)
        self.addCleanup(self.cloud.close)

    def make_gateway(self, *, require_token=False):
        config = {
            "listen": {"host": "127.0.0.1", "port": 0},
            "gatewayTokenEnv": "TEST_GW_TOKEN" if require_token else None,
            "models": ["unified-model"],
            "upstreams": [
                {
                    "name": "local",
                    "baseUrl": self.local.base + "/v1",
                    "model": "local-model",
                    "health": {
                        "type": "tensorfold",
                        "url": self.local.base + "/health",
                        "expectModel": "local-model",
                        "ttlSeconds": 0,
                    },
                    "cooldownSeconds": 60,
                    "request": {
                        "remove": ["reasoning_effort"],
                        "set": {"chat_template_kwargs": {"enable_thinking": False}},
                    },
                },
                {
                    "name": "cloud",
                    "baseUrl": self.cloud.base + "/v1",
                    "model": "cloud-model",
                    "auth": {"type": "bearer", "apiKeyEnv": "TEST_CLOUD_KEY"},
                    "health": {"type": "none"},
                    "request": {
                        "remove": ["chat_template_kwargs"],
                        "set": {"reasoning_effort": "low"},
                        "ensureReasoningContent": True,
                    },
                },
            ],
        }
        gateway = gw.Gateway(config)
        server = gw.create_server(gateway)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]
        return self.port

    def ask(self, port, *, stream=False, token=None):
        payload = {
            "model": "anything",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        }
        return _http(port, "/v1/chat/completions", payload, token=token)

    def test_prefers_healthy_local(self):
        port = self.make_gateway()
        status, raw = self.ask(port, stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b"data:", raw)
        self.assertIn(b"hello", raw)
        self.assertEqual(self.local.state["hits"], 1)
        self.assertEqual(self.cloud.state["hits"], 0)
        self.assertEqual(self.local.state["last_body"]["model"], "local-model")
        self.assertEqual(
            self.local.state["last_body"]["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        self.assertIsNone(self.local.state["last_auth"])

    def test_busy_local_falls_back_to_cloud(self):
        self.local.state["mode"] = "busy"
        port = self.make_gateway()
        status, _ = self.ask(port)
        self.assertEqual(status, 200)
        self.assertEqual(self.local.state["hits"], 0)
        self.assertEqual(self.cloud.state["hits"], 1)
        self.assertEqual(self.cloud.state["last_body"]["model"], "cloud-model")
        self.assertEqual(self.cloud.state["last_body"]["reasoning_effort"], "low")
        self.assertNotIn("chat_template_kwargs", self.cloud.state["last_body"])
        self.assertEqual(self.cloud.state["last_auth"], "Bearer cloud-key")

    def test_down_local_falls_back_to_cloud(self):
        self.local.state["mode"] = "down"
        port = self.make_gateway()
        status, _ = self.ask(port)
        self.assertEqual(status, 200)
        self.assertEqual(self.cloud.state["hits"], 1)

    def test_cloud_backfills_missing_reasoning_content(self):
        self.local.state["mode"] = "down"
        port = self.make_gateway()
        payload = {
            "model": "unified-model",
            "stream": False,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_date",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "date?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_date", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "2026-12-23"},
                {
                    "role": "assistant",
                    "content": "done",
                    "reasoning_content": "kept",
                },
                {"role": "user", "content": "again"},
            ],
        }
        status, _ = _http(port, "/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        messages = self.cloud.state["last_body"]["messages"]
        self.assertEqual(messages[1]["reasoning_content"], "")
        self.assertEqual(messages[3]["reasoning_content"], "kept")

    def test_cloud_without_tools_does_not_backfill_reasoning_content(self):
        self.local.state["mode"] = "down"
        port = self.make_gateway()
        payload = {
            "model": "unified-model",
            "stream": False,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"},
            ],
        }
        status, _ = _http(port, "/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        messages = self.cloud.state["last_body"]["messages"]
        self.assertNotIn("reasoning_content", messages[1])

    def test_ensure_reasoning_content_must_be_boolean(self):
        with self.assertRaises(gw.ConfigError):
            gw.Upstream(
                {
                    "name": "cloud",
                    "baseUrl": "http://example.test/v1",
                    "model": "cloud-model",
                    "request": {"ensureReasoningContent": "yes"},
                }
            )

    def test_local_503_falls_back_to_cloud(self):
        self.local.state["mode"] = "fail503"
        port = self.make_gateway()
        status, _ = self.ask(port)
        self.assertEqual(status, 200)
        self.assertEqual(self.local.state["hits"], 1)
        self.assertEqual(self.cloud.state["hits"], 1)

    def test_last_upstream_error_is_relayed(self):
        self.local.state["mode"] = "down"
        self.cloud.state["mode"] = "fail503"
        port = self.make_gateway()
        status, raw = self.ask(port)
        self.assertEqual(status, 503)
        self.assertIn(b"error", raw)

    def test_requires_gateway_token(self):
        port = self.make_gateway(require_token=True)
        status, _ = self.ask(port)
        self.assertEqual(status, 401)
        self.assertEqual(self.local.state["hits"], 0)
        status, _ = self.ask(port, token="gateway-key")
        self.assertEqual(status, 200)
        self.assertEqual(self.local.state["hits"], 1)

    def test_models_endpoint(self):
        port = self.make_gateway(require_token=True)
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer gateway-key"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read())
        self.assertEqual(payload["data"][0]["id"], "unified-model")

    def test_usage_scanner_sse(self):
        scanner = gw.UsageScanner(True)
        scanner.feed(
            b'data: {"choices":[],"usage":{"prompt_tokens": 11, "completion_tokens": 5}}\n\n'
        )
        self.assertEqual(scanner.usage(), {"input": 11, "output": 5})


if __name__ == "__main__":
    unittest.main()
