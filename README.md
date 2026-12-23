# llm-cost-gateway

A tiny, dependency-free OpenAI-compatible gateway that **prefers free local
inference and falls back to a paid API** when the local server is unavailable
or busy.

It sits in front of one or more upstreams and keeps your clients pointed at a
single endpoint:

```text
client (DSH, SDK, curl, ...)
        │
        ▼
  llm-cost-gateway  (127.0.0.1:8899)
        ├─ 1) local inference server (e.g. 2x DGX Spark, self-hosted vLLM/TensorFold)
        └─ 2) paid API (e.g. DeepSeek API)
```

It is intentionally small: one Python file, the standard library only, no
database, no queue. It is not a general-purpose API gateway.

## Why

Running a local model is close to free, but the server can be down, overloaded,
or serving the wrong recipe. This gateway checks capacity and health before
every request, keeps using the local server while it is healthy, and routes to
the paid upstream only when needed. Every request is logged as one JSON line
with the chosen upstream and token usage, so you can measure the local hit
rate and the API cost you avoid.

## Features

- OpenAI-compatible `POST /v1/chat/completions` with streaming (SSE) pass-through.
- Ordered upstream list with health checks and capacity awareness.
- Fallback when the preferred upstream is unreachable, unhealthy, busy, or fails
  with a retryable status before any response bytes are sent.
- Per-upstream request rewriting (`model`, thinking/reasoning fields, etc.).
- `GET /v1/models` and an unauthenticated liveness endpoint `GET /healthz`.
- Optional bearer-token authentication for clients.
- One-line JSON request logs with the selected route and token usage.

## Requirements

- Python 3.10+ (uses only the standard library)
- At least one upstream speaking the OpenAI Chat Completions API

## Quick start

```bash
git clone https://github.com/InterfaceX-co-jp/llm-cost-gateway.git
cd llm-cost-gateway

cp config.example.json config.json      # edit upstreams for your environment
cp gateway.env.example gateway.env      # edit secrets; both files are gitignored

python gateway.py
```

`config.json` and `gateway.env` are ignored by git. Keep secrets in
`gateway.env` (or real environment variables) and never in `config.json`.

### Configuration

`config.json`:

| Field | Default | Description |
|---|---|---|
| `listen.host` | `127.0.0.1` | Bind address. Keep it on loopback if only local clients use it. |
| `listen.port` | `8899` | Bind port. |
| `gatewayTokenEnv` | `null` | Environment variable holding the client bearer token. `null` disables client auth. If set, the variable must be non-empty or the gateway refuses to start. |
| `models` | `["auto"]` | Model ids advertised by `GET /v1/models`. Incoming `model` values are replaced per upstream. |
| `maxBodyBytes` | `67108864` | Maximum accepted request body size. |
| `logFile` | `null` | Append logs to this file (relative to the working directory). When `null`, logs go to stderr. |
| `upstreams` | required | Ordered list, highest priority first. |

Each upstream:

| Field | Default | Description |
|---|---|---|
| `name` | required | Unique label used in logs and skip reasons. |
| `baseUrl` | required | OpenAI-compatible root. The gateway appends `/chat/completions`. |
| `model` | required | Model id sent to this upstream (the client's `model` is ignored). |
| `timeoutSeconds` | `600` | Per-read socket timeout. Raise it for upstreams with very long prefills. |
| `cooldownSeconds` | `45` | Skip this upstream for this many seconds after a connection failure, retryable HTTP status, or mid-stream failure. |
| `auth.type` | `none` | `none` or `bearer`. |
| `auth.apiKeyEnv` | — | Environment variable holding the bearer key. |
| `auth.apiKeyFile` | — | File holding the bearer key (alternative to `apiKeyEnv`). |
| `health.type` | `none` | `none`, `models`, or `tensorfold`. |
| `health.url` | `<baseUrl>/models` | Health endpoint for `tensorfold` (required for that type). |
| `health.ttlSeconds` | `5` | Health-check result cache lifetime. Set `0` to probe every request. |
| `health.timeoutSeconds` | `3` | Health endpoint timeout. |
| `health.expectModel` | upstream `model` | For `tensorfold`: expected value of the health response's `model`. Set to `null` to skip the check. |
| `health.maxWaiting` | `0` | For `tensorfold`: route elsewhere when `live.waiting` exceeds this. |
| `health.maxInflight` | `null` | Optional extra capacity cap (the gateway also compares with `max_batch_size`). |
| `request.remove` | `[]` | Top-level request fields removed before forwarding. |
| `request.set` | `{}` | Top-level request fields set (replaced) before forwarding. |
| `request.ensureReasoningContent` | `false` | For DeepSeek thinking mode: add `reasoning_content: ""` to assistant messages that lack it when the request has `tools`. |

### Health checks

- `none` — always usable (appropriate for a paid API; also the last fallback).
- `models` — `GET <baseUrl>/models` must return 2xx (for servers without a
  capacity endpoint).
- `tensorfold` — `GET health.url` must return a JSON object from the TensorFold
  server with:

  ```json
  {
    "status": "ok",
    "model": "DeepSeek-V4.1-Flash-1214",
    "warming": false,
    "max_batch_size": 4,
    "live": { "connections": 0, "waiting": 0 }
  }
  ```

  The upstream is usable only when all of these hold:

  - HTTP 2xx and `status == "ok"`
  - `warming` is not `true`
  - `model` equals `health.expectModel` (when not `null`)
  - `live.connections` is below the capacity (min of `max_batch_size` and
    `health.maxInflight` when provided)
  - `live.waiting <= health.maxWaiting`
  - the gateway's own in-flight count for this upstream is below the capacity

The model check matters because some local servers do not validate the
requested model id, so a request labelled with one model can silently be served
by a different recipe.

### Fallback semantics

- Before dispatch, the gateway evaluates the upstreams in order and picks the
  first usable one.
- If an upstream fails with a connection error, timeout before headers, or a
  retryable HTTP status (`408`, `425`, `429`, `500`, `502`, `503`, `504`) and
  another upstream remains, the failed upstream is put on cooldown and the next
  one is tried with the same request.
- Other 4xx responses are relayed as-is (the request itself is the problem).
- Once response headers have been sent to the client, the gateway cannot
  transparently switch upstreams. If the local stream fails mid-way, the
  stream ends, the upstream is put on cooldown, and the next client retry
  (or new request) prefers the fallback until the cooldown expires.
- If no upstream is usable, the gateway returns `503` with an OpenAI-style error
  body.

Streaming is relayed chunk by chunk, so clients see tokens as soon as the
upstream sends them.

### Logging

One JSON line per Chat Completions request goes to `logFile` (or stderr when
`logFile` is not set), for example:

```json
{"ts":"2026-12-23T16:00:00+0900","event":"chat","id":"1-a1b2c3","stream":true,
 "skipped":[{"name":"dgx","reason":"busy"}],
 "upstream":"deepseek","status":200,
 "attempts":[{"upstream":"deepseek","status":200,"ms":812,"fallback":false}],
 "usage":{"input":1234,"output":567},"stream_error":null,"ms":815}
```

No prompt or response content is logged. Keep `logFile` enabled (or redirect
stderr) to retain a history of route decisions and token usage.

## Using it with DeepSeek Harness (DSH)

Add a provider that points at the gateway. The gateway rewrites the model per
upstream, so the client can keep a single model id.

```yaml
- id: llm-pi-ai
  config:
    providers:
      llm-cost-gateway:
        displayName: DeepSeek Flash (local-first)
        apiKeyEnv: LLM_GATEWAY_TOKEN
        api: openai-completions
        baseURL: http://127.0.0.1:8899/v1
        streamIdleTimeoutMs: 900000
        compat:
          supportsDeveloperRole: false
          maxTokensField: max_tokens
        models:
          - id: deepseek-flash
            name: DeepSeek Flash (local-first)
            input: [ text, image ]
            contextWindow: 1048576
            maxTokens: 32768
            reasoningEfforts: false
```

Set the gateway token in DSH's credential store (`LLM_GATEWAY_TOKEN`) and
make `llm-cost-gateway` / `deepseek-flash` the default model if you want new
sessions to use the local-first route. The upstream model ids and thinking
settings stay in the gateway's `config.json`, so clients do not need to know
whether a request was served locally or by the API.

### Example configs

- **Local-first DeepSeek**: `config.example.json` prefers a TensorFold server
  reporting `/health` and falls back to `https://api.deepseek.com`.
- **Adding another local model**: append another upstream entry with
  `"health": {"type": "models"}` (for a plain OpenAI-compatible server) or
  `"model"`-only Docker/Ollama endpoints. Priority is the list order.

## Security notes

- The gateway does not terminate TLS. Bind it to `127.0.0.1` (default) or put
  it behind a TLS-terminating proxy.
- Set `gatewayTokenEnv` whenever the listener is reachable by other users or
  machines. Client bearer tokens are never forwarded upstream; the gateway
  substitutes the upstream credential from `apiKeyEnv` / `apiKeyFile`.
- `config.json` and `gateway.env` are gitignored. Do not commit real endpoints
  or keys if you publish a derivative configuration.

## Limitations

- Only Chat Completions (`/chat/completions`) and model listing are implemented.
- Request bodies must use `Content-Length`; chunked request bodies are rejected.
- Streaming fallback happens only before the first response byte.
- Health, cooldown, and in-flight state are in-memory and per process.
- There is no queue or retry backoff; the gateway picks another upstream and
  relies on the client's own retry behavior for later failures.
- The gateway rewrites `model` and the configured request fields but otherwise
  forwards the request unchanged.

## Development

```bash
python -m unittest discover -s tests -v
```

The tests start fake local and cloud upstreams and verify local preference,
busy/down/5xx fallback, token rewriting, auth, and usage parsing.

## License

[MIT](LICENSE)
