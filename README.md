# talkie-server

A small OpenAI-compatible HTTP shim for serving the
[talkie-1930-13b-it](https://huggingface.co/talkie-lm/talkie-1930-13b-it)
language model — a 13B parameter LLM trained exclusively on pre-1931
English text, released in April 2026 by Radford, Levine, and Duvenaud.

Provides `/v1/chat/completions` (with SSE streaming), `/v1/models`, and
`/health`, so any OpenAI-compatible client can talk to it unchanged.

Built for [Sparky](https://myrobotsparky.com), a household robot, to
let it talk in the voice of 1930. See it in action:

[![Talkie running on Sparky](https://img.youtube.com/vi/Ke0Jn1pK3Yw/hqdefault.jpg)](https://youtu.be/Ke0Jn1pK3Yw)

## Why this exists

Talkie ships as a custom transformer architecture (`TalkieForCausalLM`,
not standard Llama / Mistral / etc.), distributed via HuggingFace with
custom modeling code that requires `trust_remote_code=True`. As of
mid-2026 it is not supported by ollama, llama.cpp, vllm's native model
registry, or any commercial inference provider.

The simplest way to run it today is plain HuggingFace `transformers`
with `trust_remote_code=True`, wrapped in just enough HTTP to look like
an OpenAI endpoint. That's what this is.

## Hardware

Tested on an NVIDIA DGX Spark — Grace ARM CPU + GB10 Blackwell GPU,
aarch64 Linux, NVIDIA driver 580.142, CUDA 13.0 runtime, Python 3.12.

The non-obvious bit: GB10's compute capability is **sm_121**, which
PyTorch's stable cu128 wheels don't include SASS for. `install.sh`
therefore installs the cu130 **nightly**, which has it. With cu130
nightly, observed decode rate is **~7 tokens/sec** at batch 1.

## Install

```bash
git clone <this-repo>
cd talkie-server
./install.sh
```

`install.sh` creates `.venv/` and installs torch (cu130 nightly) plus
transformers, fastapi, uvicorn, and supporting libraries.

The model weights are not downloaded by `install.sh` — they are pulled
lazily on first server start (~26 GB from HuggingFace, a few minutes
on a gigabit link). To pre-download:

```bash
.venv/bin/hf download lewtun/talkie-1930-13b-it-hf
```

## Run

```bash
.venv/bin/python server.py
```

First startup takes a few minutes: download (if not already cached)
plus loading weights into GPU memory. Subsequent restarts skip the
download and take ~30 seconds for the load.

When you see this, it's ready:

```
[talkie] model loaded in 220.7s on cuda
INFO:     Uvicorn running on http://0.0.0.0:8001
```

To run as a long-lived service, see `talkie-server.service.example`
for a sample systemd user unit.

## Try it

```bash
# Health
curl http://localhost:8001/health

# Non-streaming
curl http://localhost:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "talkie-1930-13b-it",
    "messages": [{"role": "user", "content": "Pray, what news from the Continent?"}],
    "max_tokens": 80
  }' | jq -r '.choices[0].message.content'

# Streaming
curl -N http://localhost:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "talkie-1930-13b-it",
    "messages": [{"role": "user", "content": "Compose a short paragraph on horseless carriages."}],
    "max_tokens": 200,
    "stream": true
  }'
```

## Sample exchange

A short excerpt from a real session, to give a sense of the model's voice:

> **User:** Could you tell me about some recent events?
>
> **Talkie:** I could tell you about the great war, and the signing of peace. I was in France during the war, and saw some hard fighting.
>
> **User:** That sounds like that must have been very difficult.
>
> **Talkie:** Difficult enough, in all conscience. I was glad to get home again.

## Configuration

All via environment variables:

| Var | Default | Notes |
|---|---|---|
| `TALKIE_MODEL_ID` | `lewtun/talkie-1930-13b-it-hf` | HF repo id (transformers conversion of the original) |
| `TALKIE_SERVED_NAME` | `talkie-1930-13b-it` | The `model` string clients use in requests |
| `TALKIE_HOST` | `0.0.0.0` | Bind address |
| `TALKIE_PORT` | `8001` | Bind port |
| `TALKIE_DEVICE` | `cuda` if available, else `cpu` | Where to load the model |

## Notes

- Talkie's native context is 2048 tokens. The shim returns HTTP 400 if
  a request's prompt exceeds that.
- No request batching, no continuous batching, no PagedAttention. This
  is plain HF `model.generate()` per request — fine for one user.
- A harmless `[transformers] The attention mask is not set...` warning
  appears on every request because talkie's pad token and EOS token
  share an id. Output is correct.
- The first request after server start is slower than subsequent ones
  (CUDA kernels JIT-compile and cache).

## Acknowledgments

- [talkie-lm](https://github.com/talkie-lm/talkie) — the model
- [lewtun/talkie-1930-13b-it-hf](https://huggingface.co/lewtun/talkie-1930-13b-it-hf)
  — the transformers-format conversion of the original weights, which
  ships the custom `modeling_talkie.py` that makes loading possible

## License

Apache 2.0 — see [LICENSE](LICENSE). The talkie model itself is also
Apache 2.0.
