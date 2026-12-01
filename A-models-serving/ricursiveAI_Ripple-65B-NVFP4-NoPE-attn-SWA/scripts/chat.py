"""Interactive terminal chat with a deployed recipe.

    python scripts/chat.py --url https://<workspace>--vllm-<recipe>-serve.modal.run \
        --model <recipe name>

Type a message and press Enter. The conversation is kept, so follow-ups have
context. Commands: /reset clears the conversation, /system <text> sets a system
prompt, /exit quits (so does Ctrl+C or Ctrl+D).

--url and --model fall back to $VLLM_URL and $VLLM_MODEL. If the server has an
API key, pass --api-key or set $VLLM_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx

DIM, RESET = "\033[2m", "\033[0m"


def stream_reply(client: httpx.Client, args, messages: list[dict]) -> str:
    body = {"model": args.model, "messages": messages, "stream": True}
    if args.max_tokens:
        body["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        body["temperature"] = args.temperature

    content = ""
    in_reasoning = False
    with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        if resp.status_code != 200:
            resp.read()
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            for choice in json.loads(payload).get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning and not args.hide_reasoning:
                    if not in_reasoning:
                        sys.stdout.write(DIM)
                        in_reasoning = True
                    sys.stdout.write(reasoning)
                if delta.get("content"):
                    if in_reasoning:
                        sys.stdout.write(RESET + "\n\n")
                        in_reasoning = False
                    sys.stdout.write(delta["content"])
                    content += delta["content"]
                sys.stdout.flush()
    sys.stdout.write((RESET if in_reasoning else "") + "\n\n")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default=os.environ.get("VLLM_URL"))
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--system", help="System prompt for the conversation")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--hide-reasoning", action="store_true")
    args = parser.parse_args()
    if not args.url or not args.model:
        parser.error("--url and --model are required (or set VLLM_URL and VLLM_MODEL)")

    if os.name == "nt":
        os.system("")  # turn on ANSI colours in the Windows console
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", errors="replace")

    client = httpx.Client(
        base_url=args.url.rstrip("/"),
        headers={"Authorization": f"Bearer {args.api_key}"} if args.api_key else {},
        # The first message may wake the container and wait for a cold start.
        timeout=httpx.Timeout(1800, connect=30),
        follow_redirects=True,
    )
    system = args.system
    messages: list[dict] = []
    print(f"Chatting with {args.model}. /reset, /system <text>, /exit.\n")

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/reset":
            messages = []
            print("Conversation cleared.\n")
            continue
        if text.startswith("/system"):
            system = text[len("/system") :].strip() or None
            messages = []
            print("System prompt set; conversation cleared.\n")
            continue

        messages.append({"role": "user", "content": text})
        request = ([{"role": "system", "content": system}] if system else []) + messages
        try:
            reply = stream_reply(client, args, request)
        except KeyboardInterrupt:
            print(f"{RESET}\n[interrupted]\n")
            messages.pop()
            continue
        except (httpx.HTTPError, RuntimeError) as exc:
            print(f"{RESET}\n[error] {type(exc).__name__}: {exc}\n")
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    sys.exit(main())
