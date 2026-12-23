#!/usr/bin/env python3
"""llm-cost-gateway: an OpenAI-compatible gateway that prefers local inference.

Requests are forwarded to the first available upstream in a priority list
(for example a local DGX Spark server) and fall back to the next upstream
(for example a paid API) when the preferred upstream is unhealthy, busy or
fails before it has produced any response bytes.

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import copy
import hmac
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

VERSION = "0.1.0"
DEFAULT_MAX_BODY = 64 * 1024 * 1024
DEFAULT_TIMEOUT = 600.0
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


class ConfigError(Exception):
    """Raised when the gateway configuration is invalid."""


def _positive_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{label} must be a number") from None
    if result <= 0:
        raise ConfigError(f"{label} must be greater than zero")
    return result


def _non_negative_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{label} must be a number") from None
    if result < 0:
        raise ConfigError(f"{label} must not be negative")
    return result


class HealthResult:
    __slots__ = ("ok", "reason", "capacity")

    def __init__(self, ok: bool, reason: str, capacity: int | None = None) -> None:
        self.ok = ok
        self.reason = reason
        self.capacity = capacity


class Upstream:
    """One upstream endpoint plus its health, capacity and request policy."""

    def __init__(self, raw: dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            raise ConfigError("each upstream must be an object")

        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("upstream.name is required")
        self.name = name.strip()

        base_url = raw.get("baseUrl")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigError(f"upstream {self.name}: baseUrl is required")
        self.base_url = base_url.strip().rstrip("/")

        model = raw.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError(f"upstream {self.name}: model is required")
        self.model = model.strip()

        self.timeout = _positive_float(
            raw.get("timeoutSeconds", DEFAULT_TIMEOUT),
            f"upstream {self.name}: timeoutSeconds",
        )
        self.cooldown_seconds = _non_negative_float(
            raw.get("cooldownSeconds", 45),
            f"upstream {self.name}: cooldownSeconds",
        )

        auth = raw.get("auth") or {}
        if not isinstance(auth, dict):
            raise ConfigError(f"upstream {self.name}: auth must be an object")
        self.auth_type = auth.get("type", "none")
        if self.auth_type not in ("none", "bearer"):
            raise ConfigError(
                f"upstream {self.name}: auth.type must be 'none' or 'bearer'"
            )
        self.api_key_env = auth.get("apiKeyEnv")
        self.api_key_file = auth.get("apiKeyFile")

        health = raw.get("health") or {}
        if not isinstance(health, dict):
            raise ConfigError(f"upstream {self.name}: health must be an object")
        self.health_type = health.get("type", "none")
        if self.health_type not in ("none", "models", "tensorfold"):
            raise ConfigError(
                f"upstream {self.name}: health.type must be 'none', 'models' or 'tensorfold'"
            )
        self.health_url = health.get("url")
        if self.health_url is not None and not isinstance(self.health_url, str):
            raise ConfigError(f"upstream {self.name}: health.url must be a string")
        self.health_ttl = _non_negative_float(
            health.get("ttlSeconds", 5),
            f"upstream {self.name}: health.ttlSeconds",
        )
        self.health_timeout = _positive_float(
            health.get("timeoutSeconds", 3),
            f"upstream {self.name}: health.timeoutSeconds",
        )
        self.expect_model = health.get("expectModel", self.model)
        if self.expect_model is not None and not isinstance(self.expect_model, str):
            raise ConfigError(f"upstream {self.name}: health.expectModel must be a string")
        self.max_waiting = int(health.get("maxWaiting", 0))
        if self.max_waiting < 0:
            raise ConfigError(f"upstream {self.name}: health.maxWaiting must not be negative")
        max_inflight = health.get("maxInflight")
        self.max_inflight = None if max_inflight is None else int(max_inflight)
        if self.max_inflight is not None and self.max_inflight < 0:
            raise ConfigError(f"upstream {self.name}: health.maxInflight must not be negative")

        request = raw.get("request") or {}
        if not isinstance(request, dict):
            raise ConfigError(f"upstream {self.name}: request must be an object")
        remove = request.get("remove") or []
        if not isinstance(remove, list) or any(not isinstance(key, str) for key in remove):
            raise ConfigError(f"upstream {self.name}: request.remove must be a list of strings")
        self.remove_fields = list(remove)
        set_fields = request.get("set") or {}
        if not isinstance(set_fields, dict):
            raise ConfigError(f"upstream {self.name}: request.set must be an object")
        self.set_fields = set_fields
        ensure_reasoning = request.get("ensureReasoningContent", False)
        if not isinstance(ensure_reasoning, bool):
            raise ConfigError(
                f"upstream {self.name}: request.ensureReasoningContent must be a boolean"
            )
        self.ensure_reasoning_content = ensure_reasoning

        self._lock = threading.Lock()
        self._health_probe_lock = threading.Lock()
        self._inflight = 0
        self._health_at = float("-inf")
        self._health = HealthResult(False, "unchecked")
        self._cooldown_until = 0.0

    # ---- credentials -------------------------------------------------

    def api_key(self) -> str | None:
        if self.auth_type == "none":
            return None
        if self.api_key_env:
            value = os.environ.get(str(self.api_key_env), "").strip()
            if value:
                return value
        if self.api_key_file:
            try:
                value = Path(str(self.api_key_file)).expanduser().read_text(
                    encoding="utf-8"
                ).strip()
            except OSError:
                return None
            if value:
                return value
        return None

    # ---- health and capacity ----------------------------------------

    def get_health(self) -> HealthResult:
        if self.health_type == "none":
            return HealthResult(True, "not_required", self.max_inflight)

        now = time.monotonic()
        with self._lock:
            if now - self._health_at < self.health_ttl:
                return self._health

        with self._health_probe_lock:
            with self._lock:
                now = time.monotonic()
                if now - self._health_at < self.health_ttl:
                    return self._health
            result = self._probe_health()
            with self._lock:
                self._health_at = time.monotonic()
                self._health = result
            return result

    def _probe_health(self) -> HealthResult:
        url = self.health_url or (self.base_url + "/models")
        request = urllib.request.Request(url=url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.health_timeout) as response:
                body = response.read(2 * 1024 * 1024)
                status = response.status
        except urllib.error.HTTPError as error:
            return HealthResult(False, f"http_{error.code}")
        except Exception:
            return HealthResult(False, "unreachable")

        if not 200 <= status < 300:
            return HealthResult(False, f"http_{status}")
        if self.health_type == "models":
            return HealthResult(True, "ok", self.max_inflight)

        try:
            payload = json.loads(body)
        except ValueError:
            return HealthResult(False, "invalid_health_json")
        if not isinstance(payload, dict):
            return HealthResult(False, "invalid_health_json")
        if payload.get("status") != "ok":
            return HealthResult(False, "not_ok")
        if payload.get("warming") is True:
            return HealthResult(False, "warming")
        if self.expect_model is not None and payload.get("model") != self.expect_model:
            return HealthResult(False, "model_mismatch")

        live = payload.get("live")
        if not isinstance(live, dict):
            return HealthResult(False, "missing_live_stats")
        try:
            connections = int(live.get("connections", 0) or 0)
            waiting = int(live.get("waiting", 0) or 0)
            max_batch = int(payload.get("max_batch_size", 0) or 0)
        except (TypeError, ValueError):
            return HealthResult(False, "invalid_health_stats")

        capacities: list[int] = []
        if max_batch > 0:
            capacities.append(max_batch)
        if self.max_inflight is not None:
            capacities.append(self.max_inflight)
        capacity = min(capacities) if capacities else None

        if waiting > self.max_waiting:
            return HealthResult(False, "busy_waiting", capacity)
        if capacity is not None and connections >= capacity:
            return HealthResult(False, "busy", capacity)
        return HealthResult(True, "ok", capacity)

    def reserve(self) -> None:
        with self._lock:
            self._inflight += 1

    def release(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

    def load(self) -> int:
        with self._lock:
            return self._inflight

    # ---- failure cooldown -------------------------------------------

    def cooling(self) -> bool:
        return self.cooldown_seconds > 0 and time.monotonic() < self._cooldown_until

    def mark_failure(self) -> None:
        if self.cooldown_seconds > 0:
            self._cooldown_until = time.monotonic() + self.cooldown_seconds


class UsageScanner:
    """Best-effort extraction of token usage without buffering whole streams."""

    __slots__ = ("is_sse", "_buffer", "_json", "_prompt", "_completion")

    def __init__(self, is_sse: bool) -> None:
        self.is_sse = is_sse
        self._buffer = b""
        self._json = bytearray()
        self._prompt: int | None = None
        self._completion: int | None = None

    def feed(self, chunk: bytes) -> None:
        if self.is_sse:
            self._buffer += chunk
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if not data or data == b"[DONE]" or b'"usage"' not in data:
                    continue
                try:
                    payload = json.loads(data)
                except ValueError:
                    continue
                self._take(payload)
        elif len(self._json) < 4 * 1024 * 1024:
            self._json += chunk

    def _take(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if isinstance(prompt, int):
            self._prompt = prompt
        if isinstance(completion, int):
            self._completion = completion

    def usage(self) -> dict[str, int] | None:
        if not self.is_sse and self._json:
            try:
                payload = json.loads(bytes(self._json))
            except ValueError:
                payload = None
            self._take(payload)
            self._json = bytearray()
        if self._prompt is None and self._completion is None:
            return None
        result: dict[str, int] = {}
        if self._prompt is not None:
            result["input"] = self._prompt
        if self._completion is not None:
            result["output"] = self._completion
        return result


class Gateway:
    """Configuration plus shared routing state for one gateway process."""

    def __init__(self, raw: dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            raise ConfigError("top-level configuration must be an object")

        listen = raw.get("listen") or {}
        if not isinstance(listen, dict):
            raise ConfigError("listen must be an object")
        host = listen.get("host", "127.0.0.1")
        if not isinstance(host, str) or not host:
            raise ConfigError("listen.host must be a non-empty string")
        try:
            port = int(listen.get("port", 8899))
        except (TypeError, ValueError):
            raise ConfigError("listen.port must be an integer") from None
        if not 0 <= port <= 65535:
            raise ConfigError("listen.port must be between 0 and 65535")
        self.host = host
        self.port = port

        try:
            self.max_body = int(raw.get("maxBodyBytes", DEFAULT_MAX_BODY))
        except (TypeError, ValueError):
            raise ConfigError("maxBodyBytes must be an integer") from None
        if self.max_body <= 0:
            raise ConfigError("maxBodyBytes must be greater than zero")

        self.token: str | None = None
        token_env = raw.get("gatewayTokenEnv")
        if token_env is not None:
            if not isinstance(token_env, str) or not token_env:
                raise ConfigError("gatewayTokenEnv must be a non-empty string or null")
            token = os.environ.get(token_env, "").strip()
            if not token:
                raise ConfigError(
                    f"gatewayTokenEnv {token_env!r} is set but that environment variable is empty"
                )
            self.token = token

        models = raw.get("models")
        if models is None:
            models = ["auto"]
        if (
            not isinstance(models, list)
            or not models
            or any(not isinstance(model, str) or not model for model in models)
        ):
            raise ConfigError("models must be a non-empty list of strings")
        self.models = list(models)

        upstreams = raw.get("upstreams")
        if not isinstance(upstreams, list) or not upstreams:
            raise ConfigError("upstreams must be a non-empty list")
        self.upstreams = [Upstream(item) for item in upstreams]
        names = [upstream.name for upstream in self.upstreams]
        if len(set(names)) != len(names):
            raise ConfigError("upstream names must be unique")

        self._counter = 0
        self._counter_lock = threading.Lock()
        self._log_lock = threading.Lock()

        log_file = raw.get("logFile")
        self._log_stream = None
        if log_file is not None:
            if not isinstance(log_file, str) or not log_file:
                raise ConfigError("logFile must be a non-empty string or null")
            try:
                self._log_stream = open(log_file, "a", encoding="utf-8")
            except OSError as error:
                raise ConfigError(f"cannot open logFile {log_file!r}: {error}") from None

    # ---- auth and routing -------------------------------------------

    def authorized(self, header: str | None) -> bool:
        if self.token is None:
            return True
        if not header:
            return False
        expected = "Bearer " + self.token
        return hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8"))

    def select(self) -> tuple[list[Upstream], list[dict[str, str]]]:
        usable: list[Upstream] = []
        skipped: list[dict[str, str]] = []
        for upstream in self.upstreams:
            if upstream.cooling():
                skipped.append({"name": upstream.name, "reason": "cooldown"})
                continue
            if upstream.auth_type != "none" and upstream.api_key() is None:
                skipped.append({"name": upstream.name, "reason": "missing_api_key"})
                continue
            health = upstream.get_health()
            if not health.ok:
                skipped.append({"name": upstream.name, "reason": health.reason})
                continue
            if health.capacity is not None and upstream.load() >= health.capacity:
                skipped.append(
                    {"name": upstream.name, "reason": "gateway_inflight_full"}
                )
                continue
            usable.append(upstream)
        return usable, skipped

    @staticmethod
    def encode_body(request_body: dict[str, Any], upstream: Upstream) -> bytes:
        body = dict(request_body)
        body["model"] = upstream.model
        for key in upstream.remove_fields:
            body.pop(key, None)
        for key, value in upstream.set_fields.items():
            body[key] = copy.deepcopy(value)
        if upstream.ensure_reasoning_content:
            Gateway._ensure_reasoning_content(body)
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )

    @staticmethod
    def _ensure_reasoning_content(body: dict[str, Any]) -> None:
        """Backfill reasoning_content on assistant messages for DeepSeek.

        With `tools` present and thinking enabled, DeepSeek's API rejects a
        request unless every assistant message carries `reasoning_content`.
        Clients that were routed to a non-thinking local model have no
        reasoning to send back; an empty string satisfies the check.
        """
        tools = body.get("tools")
        if not isinstance(tools, list) or not tools:
            return
        messages = body.get("messages")
        if not isinstance(messages, list):
            return
        for message in messages:
            if (
                isinstance(message, dict)
                and message.get("role") == "assistant"
                and message.get("reasoning_content") is None
            ):
                message["reasoning_content"] = ""

    @staticmethod
    def upstream_headers(
        client_headers: Iterable[tuple[str, str]],
        upstream: Upstream,
        body_length: int,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        for key, value in client_headers:
            lower = key.lower()
            if lower in HOP_BY_HOP or lower in (
                "host",
                "authorization",
                "content-length",
                "content-type",
                "accept-encoding",
            ):
                continue
            headers[key] = value
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(body_length)
        key = upstream.api_key()
        if upstream.auth_type == "bearer" and key:
            headers["Authorization"] = "Bearer " + key
        return headers

    # ---- logging -----------------------------------------------------

    def log(self, event: dict[str, Any]) -> None:
        payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._log_lock:
            stream = self._log_stream if self._log_stream is not None else sys.stderr
            try:
                stream.write(line + "\n")
                stream.flush()
            except Exception:
                pass

    def close(self) -> None:
        with self._log_lock:
            if self._log_stream is not None:
                try:
                    self._log_stream.close()
                except Exception:
                    pass
                self._log_stream = None

    def request_id(self) -> str:
        with self._counter_lock:
            self._counter += 1
            counter = self._counter
        return f"{counter:x}-{uuid.uuid4().hex[:6]}"


def _error(message: str, code: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": "gateway_error", "code": code}}


def _elapsed_ms(started: float) -> int:
    return int(round((time.monotonic() - started) * 1000))


def _read_limited(stream: Any, limit: int) -> bytes:
    chunks: list[bytes] = []
    remaining = limit
    try:
        while remaining > 0:
            chunk = stream.read(min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except Exception:
        pass
    return b"".join(chunks)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"llm-cost-gateway/{VERSION}"
    sys_version = ""

    @property
    def gateway(self) -> Gateway:
        return self.server.gateway  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Requests are logged as one JSON line per chat call by Gateway.log().
        return

    def handle_one_request(self) -> None:
        # Clients commonly close keep-alive connections without a graceful
        # FIN on Windows, which makes the next readline() raise
        # ConnectionResetError in socketserver. Treat that as a normal close
        # instead of printing a traceback.
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    # ---- response helpers -------------------------------------------

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _reject_unauthorized(self) -> None:
        self.close_connection = True
        self._send_json(
            401,
            _error("Unauthorized", "unauthorized"),
            {"WWW-Authenticate": 'Bearer realm="llm-cost-gateway"'},
        )

    def _authorized(self) -> bool:
        return self.gateway.authorized(self.headers.get("Authorization"))

    # ---- request body ------------------------------------------------

    def _read_body(self) -> bytes | None:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._send_json(
                400,
                _error("Chunked request bodies are not supported", "unsupported_transfer_encoding"),
            )
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            length = 0
        else:
            try:
                length = int(raw_length)
            except ValueError:
                self.close_connection = True
                self._send_json(400, _error("Invalid Content-Length", "invalid_content_length"))
                return None
        if length < 0:
            self.close_connection = True
            self._send_json(400, _error("Invalid Content-Length", "invalid_content_length"))
            return None
        if length > self.gateway.max_body:
            self.close_connection = True
            self._send_json(413, _error("Request body too large", "payload_too_large"))
            return None
        data = self.rfile.read(length) if length else b""
        if len(data) != length:
            self.close_connection = True
            return None
        return data

    # ---- HTTP methods ------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            self._send_json(
                200, {"ok": True, "service": "llm-cost-gateway", "version": VERSION}
            )
            return
        if not self._authorized():
            self._reject_unauthorized()
            return
        if path in ("/v1/models", "/models"):
            created = int(time.time())
            data = [
                {
                    "id": model,
                    "object": "model",
                    "created": created,
                    "owned_by": "llm-cost-gateway",
                }
                for model in self.gateway.models
            ]
            self._send_json(200, {"object": "list", "data": data})
            return
        self._send_json(404, _error("Not found", "not_found"))

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self.close_connection = True
            self._send_json(404, _error("Not found", "not_found"))
            return
        if not self._authorized():
            self._reject_unauthorized()
            return
        self._proxy_chat()

    def do_PUT(self) -> None:  # noqa: N802
        self.close_connection = True
        self._send_json(404, _error("Not found", "not_found"))

    do_DELETE = do_PUT
    do_PATCH = do_PUT
    do_OPTIONS = do_PUT

    # ---- chat completions proxy --------------------------------------

    def _proxy_chat(self) -> None:
        started = time.monotonic()
        request_id = self.gateway.request_id()
        raw_body = self._read_body()
        if raw_body is None:
            return

        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, _error("Request body must be valid JSON", "invalid_json"))
            return
        if not isinstance(parsed, dict) or not isinstance(parsed.get("messages"), list):
            self._send_json(
                400,
                _error("Request body must be a JSON object with a messages array", "invalid_request"),
            )
            return

        stream = bool(parsed.get("stream"))
        usable, skipped = self.gateway.select()
        attempts: list[dict[str, Any]] = []
        log_base: dict[str, Any] = {
            "event": "chat",
            "id": request_id,
            "stream": stream,
            "skipped": skipped,
        }

        if not usable:
            self._send_json(503, _error("No usable upstream", "no_usable_upstream"))
            self.gateway.log(
                {**log_base, "upstream": None, "status": 503, "attempts": attempts, "ms": _elapsed_ms(started)}
            )
            return

        for index, upstream in enumerate(usable):
            has_fallback = index + 1 < len(usable)
            payload = self.gateway.encode_body(parsed, upstream)
            upstream.reserve()
            attempt_started = time.monotonic()
            try:
                url = upstream.base_url + "/chat/completions"
                headers = self.gateway.upstream_headers(
                    self.headers.items(), upstream, len(payload)
                )
                request = urllib.request.Request(
                    url=url, data=payload, headers=headers, method="POST"
                )
                try:
                    response = urllib.request.urlopen(request, timeout=upstream.timeout)
                except urllib.error.HTTPError as error:
                    error_body = _read_limited(error, 2 * 1024 * 1024)
                    if error.code in RETRYABLE_STATUS and has_fallback:
                        upstream.mark_failure()
                        attempts.append(
                            {
                                "upstream": upstream.name,
                                "status": error.code,
                                "ms": _elapsed_ms(attempt_started),
                                "fallback": True,
                            }
                        )
                        continue
                    self._relay_error(error, error_body)
                    attempts.append(
                        {
                            "upstream": upstream.name,
                            "status": error.code,
                            "ms": _elapsed_ms(attempt_started),
                            "fallback": False,
                        }
                    )
                    self.gateway.log(
                        {
                            **log_base,
                            "upstream": upstream.name,
                            "status": error.code,
                            "attempts": attempts,
                            "ms": _elapsed_ms(started),
                        }
                    )
                    return
                except Exception as error:
                    if has_fallback:
                        upstream.mark_failure()
                        attempts.append(
                            {
                                "upstream": upstream.name,
                                "error": type(error).__name__,
                                "ms": _elapsed_ms(attempt_started),
                                "fallback": True,
                            }
                        )
                        continue
                    self._send_json(
                        502,
                        _error(
                            "Upstream request failed: " + type(error).__name__,
                            "upstream_unreachable",
                        ),
                    )
                    attempts.append(
                        {
                            "upstream": upstream.name,
                            "error": type(error).__name__,
                            "ms": _elapsed_ms(attempt_started),
                            "fallback": False,
                        }
                    )
                    self.gateway.log(
                        {
                            **log_base,
                            "upstream": upstream.name,
                            "status": 502,
                            "attempts": attempts,
                            "ms": _elapsed_ms(started),
                        }
                    )
                    return

                status, usage, stream_error = self._relay_response(response, upstream)
                attempts.append(
                    {
                        "upstream": upstream.name,
                        "status": status,
                        "ms": _elapsed_ms(attempt_started),
                        "fallback": False,
                    }
                )
                self.gateway.log(
                    {
                        **log_base,
                        "upstream": upstream.name,
                        "status": status,
                        "attempts": attempts,
                        "usage": usage,
                        "stream_error": stream_error,
                        "ms": _elapsed_ms(started),
                    }
                )
                return
            finally:
                upstream.release()

    def _relay_error(self, error: urllib.error.HTTPError, body: bytes) -> None:
        self.send_response(error.code)
        headers = error.headers
        if headers is not None:
            for key, value in headers.items():
                lower = key.lower()
                if lower in HOP_BY_HOP or lower == "content-length":
                    continue
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _relay_response(
        self, response: Any, upstream: Upstream
    ) -> tuple[int, dict[str, int] | None, str | None]:
        status = response.status
        content_type = (response.headers.get("Content-Type") or "").lower()
        scanner = UsageScanner("text/event-stream" in content_type)
        content_length = response.headers.get("Content-Length")
        client_error: str | None = None
        upstream_error: str | None = None

        try:
            self.send_response(status)
            for key, value in response.headers.items():
                lower = key.lower()
                if lower in HOP_BY_HOP or lower == "content-length":
                    continue
                self.send_header(key, value)

            read_chunk = getattr(response, "read1", None) or response.read
            if content_length is not None:
                self.send_header("Content-Length", content_length)
                self.end_headers()
                while True:
                    chunk = read_chunk(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    scanner.feed(chunk)
            elif self.request_version == "HTTP/1.1":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = read_chunk(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n" % len(chunk))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    scanner.feed(chunk)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                self.close_connection = True
                self.end_headers()
                while True:
                    chunk = read_chunk(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    scanner.feed(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            client_error = "client_disconnected"
            self.close_connection = True
        except Exception as error:
            upstream_error = "upstream_" + type(error).__name__
            self.close_connection = True
            upstream.mark_failure()
        finally:
            try:
                response.close()
            except Exception:
                pass

        if upstream_error is not None:
            return status, scanner.usage(), upstream_error
        if client_error is not None:
            return status, scanner.usage(), client_error
        return status, scanner.usage(), None


def create_server(gateway: Gateway) -> ThreadingHTTPServer:
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 64

        def __init__(self, address: tuple[str, int], owner: Gateway) -> None:
            self.gateway = owner
            super().__init__(address, Handler)

    return Server((gateway.host, gateway.port), gateway)


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into the environment without overriding existing vars."""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: Path) -> Gateway:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except ValueError as error:
        raise ConfigError(f"invalid JSON in {path}: {error}") from None
    return Gateway(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible gateway that prefers local inference and falls back to paid APIs."
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("GATEWAY_CONFIG")
        or str(Path(__file__).with_name("config.json")),
        help="path to config.json (default: %(default)s)",
    )
    parser.add_argument(
        "--env-file",
        default=os.environ.get("GATEWAY_ENV_FILE")
        or str(Path(__file__).with_name("gateway.env")),
        help="optional KEY=VALUE secrets file (default: %(default)s)",
    )
    parser.add_argument("--version", action="version", version=f"llm-cost-gateway {VERSION}")
    args = parser.parse_args(argv)

    env_path = Path(args.env_file)
    if env_path.is_file():
        try:
            load_env_file(env_path)
        except OSError as error:
            print(f"error: cannot read env file {env_path}: {error}", file=sys.stderr)
            return 2

    try:
        gateway = load_config(Path(args.config))
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    server = create_server(gateway)

    def _stop(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass

    upstreams = ", ".join(upstream.name for upstream in gateway.upstreams)
    startup = (
        f"llm-cost-gateway {VERSION} listening on http://{gateway.host}:{gateway.port} "
        f"(upstreams in priority order: {upstreams})"
    )
    print(startup, file=sys.stderr, flush=True)
    gateway.log(
        {
            "event": "startup",
            "version": VERSION,
            "listen": f"{gateway.host}:{gateway.port}",
            "upstreams": [upstream.name for upstream in gateway.upstreams],
        }
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
