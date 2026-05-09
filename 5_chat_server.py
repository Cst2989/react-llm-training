#!/usr/bin/env python3
"""Stage 5: Chat web server.

Run with:
    python 5_chat_server.py
    python 5_chat_server.py --checkpoint checkpoints/sft_best.pt
    python 5_chat_server.py --temperature 0.5 --top-k 20

Then open http://localhost:8000 in your browser.
"""
import argparse
import json
import os

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from chat_utils import load_for_chat, stream_generate


# Global state populated in main()
_state = {
    "model": None,
    "tokenizer": None,
    "config": None,
    "eos_id": None,
    "device": None,
    "args": None,
}


app = FastAPI(title="react-tiny-llm chat")


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


def _build_prompt(message: str, history: list[dict]) -> str:
    """Concatenate previous turns and the new question in Q&A format.

    The model was trained on single-turn Q: ... A: ... pairs. Multi-turn
    works because the model has seen lots of Q&A patterns; we simply give
    it the running transcript. It is not a sophisticated dialog manager.
    """
    parts: list[str] = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            parts.append(f"Q: {content}")
        elif role == "assistant":
            parts.append(f"A: {content}")
    parts.append(f"Q: {message}")
    parts.append("A:")
    return "\n".join(parts)


@app.get("/")
async def index():
    here = os.path.dirname(os.path.abspath(__file__))
    return FileResponse(os.path.join(here, "web", "index.html"))


@app.post("/chat")
async def chat(request: ChatRequest):
    args = _state["args"]
    prompt = _build_prompt(request.message, request.history)

    def event_stream():
        try:
            for chunk in stream_generate(
                _state["model"], _state["tokenizer"], prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                eos_id=_state["eos_id"],
                device=_state["device"],
            ):
                # Stop if the model starts a new "Q:" turn — cut off there.
                if "\nQ:" in chunk:
                    cut = chunk.split("\nQ:")[0]
                    if cut:
                        yield f"data: {json.dumps({'chunk': cut})}\n\n"
                    break
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:  # surface errors to the client
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="React-tiny-LLM chat server.")
    p.add_argument("--checkpoint", default="checkpoints/dpo_best.pt")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()


def pick_device(override) -> str:
    if override is not None:
        return override
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    print(f"Loading {args.checkpoint} on {device}...")
    model, tokenizer, config = load_for_chat(args.checkpoint, device=device)
    eos_id = tokenizer.token_to_id("<eos>")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded. Model has {n_params:,} parameters, "
          f"context window {config.context_length}.")
    print(f"Open http://{args.host}:{args.port}/ in your browser.")

    _state.update({
        "model": model,
        "tokenizer": tokenizer,
        "config": config,
        "eos_id": eos_id,
        "device": device,
        "args": args,
    })

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
