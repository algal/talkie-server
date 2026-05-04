"""OpenAI-compatible /v1/chat/completions shim for talkie-1930-13b-it.

Loads lewtun/talkie-1930-13b-it-hf via transformers (trust_remote_code) and
serves OpenAI-format chat completions over HTTP, with SSE streaming.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from threading import Thread
from typing import Any, Iterator

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID_ENV = os.environ.get("TALKIE_MODEL_ID", "lewtun/talkie-1930-13b-it-hf")
SERVED_NAME = os.environ.get("TALKIE_SERVED_NAME", "talkie-1930-13b-it")
HOST = os.environ.get("TALKIE_HOST", "0.0.0.0")
PORT = int(os.environ.get("TALKIE_PORT", "8001"))
DEVICE = os.environ.get("TALKIE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=None)
    max_completion_tokens: int | None = Field(default=None)
    temperature: float = 0.7
    top_p: float = 0.95
    stream: bool = False
    stop: list[str] | str | None = None
    n: int = 1


print(f"[talkie] loading tokenizer + model: {MODEL_ID_ENV}", flush=True)
_t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_ENV, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID_ENV,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).to(DEVICE)
model.eval()
print(f"[talkie] model loaded in {time.time() - _t0:.1f}s on {DEVICE}", flush=True)

EOS_IDS = []
gen_cfg = getattr(model, "generation_config", None)
if gen_cfg is not None and gen_cfg.eos_token_id is not None:
    eos = gen_cfg.eos_token_id
    EOS_IDS = list(eos) if isinstance(eos, (list, tuple)) else [eos]
if not EOS_IDS and tokenizer.eos_token_id is not None:
    EOS_IDS = [tokenizer.eos_token_id]
PAD_ID = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (EOS_IDS[0] if EOS_IDS else 0)

app = FastAPI()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "model": SERVED_NAME, "device": DEVICE}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": SERVED_NAME, "object": "model", "owned_by": "local"}],
    }


def _build_inputs(messages: list[ChatMessage]) -> torch.Tensor:
    rendered = tokenizer.apply_chat_template(
        [m.model_dump() for m in messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tokenizer([rendered], return_tensors="pt")
    return enc.input_ids.to(model.device)


def _resolve_max_new(req: ChatCompletionRequest, prompt_len: int) -> int:
    requested = req.max_completion_tokens or req.max_tokens or 512
    headroom = max(16, 2048 - prompt_len - 8)
    return max(1, min(requested, headroom))


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if req.n != 1:
        raise HTTPException(400, "n>1 not supported")

    input_ids = _build_inputs(req.messages)
    prompt_tokens = int(input_ids.shape[1])
    if prompt_tokens >= 2048:
        raise HTTPException(400, f"prompt {prompt_tokens} tokens exceeds talkie 2048 context")
    max_new = _resolve_max_new(req, prompt_tokens)

    gen_kwargs: dict[str, Any] = dict(
        input_ids=input_ids,
        max_new_tokens=max_new,
        do_sample=req.temperature > 0,
        temperature=max(req.temperature, 1e-5),
        top_p=req.top_p,
        eos_token_id=EOS_IDS or None,
        pad_token_id=PAD_ID,
    )

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if not req.stream:
        with torch.no_grad():
            out = model.generate(**gen_kwargs)
        new_tokens = out[0, prompt_tokens:].tolist()
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": SERVED_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(new_tokens),
                "total_tokens": prompt_tokens + len(new_tokens),
            },
        }

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_thread = Thread(target=model.generate, kwargs={**gen_kwargs, "streamer": streamer})
    gen_thread.start()

    def sse_iter() -> Iterator[str]:
        first = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": SERVED_NAME,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first)}\n\n"
        for piece in streamer:
            if not piece:
                continue
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": SERVED_NAME,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
        final = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": SERVED_NAME,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"
        gen_thread.join()

    return StreamingResponse(sse_iter(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
