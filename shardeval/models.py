"""Model adapters: OpenAI-compatible HTTP (stdlib only) + offline demo."""

from __future__ import annotations

import json
import os
import urllib.request

from .core import ModelFn

DEFAULT_TIMEOUT = 120.0


def openai_compatible(
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> ModelFn:
    """Any /chat/completions endpoint (OpenAI, Together, vLLM, Ollama...).

    Defaults from SHARDEVAL_MODEL / SHARDEVAL_BASE_URL / OPENAI_API_KEY.
    """
    model = model or os.environ.get("SHARDEVAL_MODEL", "")
    base = (base_url or os.environ.get(
        "SHARDEVAL_BASE_URL", "https://api.openai.com/v1"
    )).rstrip("/")
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not model:
        raise ValueError("set --model or SHARDEVAL_MODEL")

    def call(messages: list) -> str:
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(
                {"model": model, "messages": messages, "temperature": temperature}
            ).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {key}"} if key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"]

    return call


def demo_model() -> ModelFn:
    """Offline simulated assistant for the 60-second demo ONLY.

    It is deliberately scripted to exhibit the failure mode the paper
    documents (answering from the first shard, then anchoring), so the
    report shape is visible without an API key. Its numbers are NOT
    evidence about any real model; the CLI labels demo output as such.
    """

    def call(messages: list) -> str:
        users = [m["content"] for m in messages if m["role"] == "user"]
        if len(users) > 1:
            # Scripted failure mode: commits early, then anchors.
            if len(users) == 2:
                return "The answer is probably based on what you said first."
            return "Sticking with my earlier answer."
        # Single turn: toy solver for the bundled sample tasks only.
        import re

        nums = [int(n) for n in re.findall(r"\d+", users[0])]
        if len(nums) >= 3 and ("drain" in users[0] or "remains" in users[0]):
            return f"The answer is {nums[0] - nums[1] * nums[2]}"
        if len(nums) >= 2:
            return f"The answer is {nums[-2] * nums[-1]}"
        return "I need more information."

    return call
