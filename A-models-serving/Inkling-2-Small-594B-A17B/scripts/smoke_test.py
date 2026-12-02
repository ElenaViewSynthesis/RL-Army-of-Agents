"""Smoke test for a deployed recipe.

    python scripts/smoke_test.py --url https://<workspace>--vllm-<recipe>-serve.modal.run \
        --model <recipe name>

If the server has an API key, pass --api-key or set $VLLM_API_KEY. Exits non-zero if any check
fails. The first request wakes the container, so it waits for a cold start. The tool-call check
runs only with --tools, for recipes that turn features.tool_calling on.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import httpx

HARD_PROMPTS = [
    "How many positive integers n <= 1000 are there such that n^2 + n + 41 is "
    "divisible by 43? Work it out carefully and give the exact count.",
    "Three friends split a bill. Ana pays twice what Ben pays, and Cal pays 7 "
    "more than Ben. If the total is 131 and one of them paid a prime amount, "
    "who was it? Verify every step.",
]

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


IMAGE_URL = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"
)


class CheckFailed(Exception):
    pass


def reasoning_of(message: dict) -> str:
    # vLLM has used both field names across releases.
    return message.get("reasoning_content") or message.get("reasoning") or ""


def chat(client: httpx.Client, model: str, **body) -> dict:
    resp = client.post("/v1/chat/completions", json={"model": model, **body})
    if resp.status_code != 200:
        raise CheckFailed(f"HTTP {resp.status_code}: {resp.text[:500]}")
    return resp.json()


def check_health(client: httpx.Client, args) -> str:
    deadline = time.monotonic() + args.startup_wait
    started = time.monotonic()
    last = "no response"
    while time.monotonic() < deadline:
        try:
            resp = client.get("/health", timeout=150)
            if resp.status_code == 200:
                return f"healthy after {time.monotonic() - started:.0f}s"
            last = f"HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(5)
    raise CheckFailed(f"not healthy within {args.startup_wait}s (last: {last})")


def check_models(client: httpx.Client, args) -> str:
    resp = client.get("/v1/models")
    if resp.status_code != 200:
        raise CheckFailed(f"HTTP {resp.status_code}: {resp.text[:300]}")
    ids = [m["id"] for m in resp.json()["data"]]
    if args.model not in ids:
        raise CheckFailed(f"{args.model!r} not served; server lists {ids}")
    return f"serving {ids}"


def check_chat(client: httpx.Client, args) -> str:
    data = chat(
        client,
        args.model,
        messages=[{"role": "user", "content": "Reply with a one-sentence greeting."}],
        max_tokens=512,
    )
    content = data["choices"][0]["message"].get("content") or ""
    if not content.strip():
        raise CheckFailed(f"empty content: {json.dumps(data['choices'][0])[:500]}")
    return repr(content.strip()[:80])


def check_image(client: httpx.Client, args) -> str:
    data = chat(
        client,
        args.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                    {"type": "text", "text": "What animal is on the candy? Answer in one sentence."},
                ],
            }
        ],
        max_tokens=4096,
    )
    content = data["choices"][0]["message"].get("content") or ""
    if not content.strip():
        raise CheckFailed(f"empty content: {json.dumps(data['choices'][0])[:500]}")
    return repr(content.strip()[:80])


def check_reasoning(client: httpx.Client, args) -> str:
    # The model decides per turn whether to reason, so try more than one hard
    # prompt before calling it a failure.
    for attempt, prompt in enumerate(HARD_PROMPTS, 1):
        data = chat(
            client,
            args.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=8192,
        )
        message = data["choices"][0]["message"]
        reasoning = reasoning_of(message)
        if reasoning.strip():
            field = "reasoning_content" if message.get("reasoning_content") else "reasoning"
            return f"{len(reasoning)} chars in `{field}` (hard prompt {attempt})"
    raise CheckFailed(f"no reasoning on {len(HARD_PROMPTS)} hard prompts")


def check_tool_call(client: httpx.Client, args) -> str:
    data = chat(
        client,
        args.model,
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        max_tokens=2048,
    )
    message = data["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        raise CheckFailed(f"no tool_calls: {json.dumps(message)[:500]}")
    call = calls[0]
    function = call.get("function") or {}
    if not call.get("id") or call.get("type") != "function":
        raise CheckFailed(f"malformed tool call: {json.dumps(call)[:300]}")
    if function.get("name") != "get_weather":
        raise CheckFailed(f"unexpected function name: {function.get('name')!r}")
    try:
        arguments = json.loads(function.get("arguments") or "")
    except json.JSONDecodeError as exc:
        raise CheckFailed(f"arguments are not JSON: {function.get('arguments')!r}") from exc
    if not isinstance(arguments, dict) or "city" not in arguments:
        raise CheckFailed(f"arguments missing 'city': {arguments!r}")
    return f"get_weather({json.dumps(arguments)})"


def check_streaming(client: httpx.Client, args) -> str:
    body = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": "Write a 200-word explanation of how a hash map works."}
        ],
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.monotonic()
    first = last = None
    completion_tokens = None
    with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        if resp.status_code != 200:
            resp.read()
            raise CheckFailed(f"HTTP {resp.status_code}: {resp.text[:500]}")
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                completion_tokens = chunk["usage"].get("completion_tokens")
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or reasoning_of(delta):
                    last = time.monotonic()
                    first = first or last
    if first is None:
        raise CheckFailed("stream produced no tokens")
    if not completion_tokens:
        raise CheckFailed("stream ended without a usage chunk")
    ttft = first - started
    window = last - first
    rate = (completion_tokens - 1) / window if window > 0 else float("nan")
    return f"TTFT {ttft:.2f}s, {rate:.1f} tokens/sec ({completion_tokens} tokens in {last - started:.1f}s)"


CHECKS = [
    ("/health", check_health),
    ("/v1/models", check_models),
    ("chat completion", check_chat),
    ("image input", check_image),
    ("reasoning", check_reasoning),
    ("tool call", check_tool_call),
    ("streaming", check_streaming),
]
OPT_IN = {"tool call": "tools"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", required=True, help="Base URL of the deployed server")
    parser.add_argument("--model", required=True, help="Served model name (the recipe name)")
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument(
        "--startup-wait",
        type=int,
        default=1800,
        help="Seconds to wait for a cold start before failing /health",
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="Also check a tool call (needs features.tool_calling on in the recipe)",
    )
    args = parser.parse_args()
    checks = [(name, check) for name, check in CHECKS if getattr(args, OPT_IN.get(name, ""), True)]

    client = httpx.Client(
        base_url=args.url.rstrip("/"),
        headers={"Authorization": f"Bearer {args.api_key}"} if args.api_key else {},
        timeout=httpx.Timeout(600, connect=30),
        follow_redirects=True,
    )
    failed = 0
    for name, check in checks:
        try:
            print(f"PASS  {name}: {check(client, args)}", flush=True)
        except (CheckFailed, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
            if name == "/health":
                break  # nothing else can pass
    print(f"\n{len(checks)}/{len(checks)} checks passed" if not failed else f"\n{failed} check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
