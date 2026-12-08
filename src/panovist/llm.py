"""LLM access: Ollama native API or any OpenAI-compatible endpoint.

JSON answers are never trusted to be well formed: they are parsed, validated
against a pydantic model, and repaired once by asking the model again.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> str:
    """Pull the JSON object out of an answer that may carry code fences or chatter."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the answer")
    return text[start : end + 1]


class LLM:
    def __init__(
        self,
        api: str,
        url: str,
        model: str,
        embed_model: str,
        api_key: str = "",
        timeout: float = 180.0,
        client: httpx.Client | None = None,
    ):
        self.api = api
        self.url = url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout, headers=headers)
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def close(self) -> None:
        self._client.close()

    # --- models -------------------------------------------------------

    def models(self) -> list[str]:
        """Chat models the server offers, sorted, without the embedding model."""
        ollama = self.api == "ollama"
        try:
            r = self._client.get(self.url + ("/api/tags" if ollama else "/models"))
            if r.status_code != 200:
                raise LLMError(f"model list failed (HTTP {r.status_code}): {r.text[:200]}")
            rows = r.json()["models" if ollama else "data"]
            names = [str(m["name" if ollama else "id"]) for m in rows]
        except httpx.HTTPError as exc:
            raise LLMError(f"model list failed: {type(exc).__name__}: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("model list failed: unexpected answer from the server") from exc
        base = self.embed_model.split(":")[0]
        keep = [n for n in set(names) if "embed" not in n.lower() and n != self.embed_model and n.split(":")[0] != base]
        return sorted(keep, key=str.lower)

    # --- chat ---------------------------------------------------------

    def _chat(self, messages: list[dict], schema: dict) -> str:
        self.calls += 1
        if self.api == "ollama":
            r = self._client.post(
                self.url + "/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "format": schema,
                    "options": {"temperature": 0.2},
                },
            )
            if r.status_code != 200:
                raise LLMError(f"LLM chat failed (HTTP {r.status_code}): {r.text[:200]}")
            data = r.json()
            self.tokens_in += int(data.get("prompt_eval_count") or 0)
            self.tokens_out += int(data.get("eval_count") or 0)
            return data.get("message", {}).get("content", "")
        r = self._client.post(
            self.url + "/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
        )
        if r.status_code != 200:
            raise LLMError(f"LLM chat failed (HTTP {r.status_code}): {r.text[:200]}")
        data = r.json()
        usage = data.get("usage") or {}
        self.tokens_in += int(usage.get("prompt_tokens") or 0)
        self.tokens_out += int(usage.get("completion_tokens") or 0)
        return data["choices"][0]["message"]["content"] or ""

    def chat_json(self, system: str, user: str, model: type[T]) -> T:
        schema = model.model_json_schema()
        system = (
            system
            + "\n\nAnswer with one JSON object only, no code fences and no text around it. JSON schema:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        answer = self._chat(messages, schema)
        try:
            return model.model_validate_json(extract_json(answer))
        except (ValueError, ValidationError) as first:
            messages += [
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": f"That answer is not valid: {str(first)[:500]}\nSend the corrected JSON object only.",
                },
            ]
            answer = self._chat(messages, schema)
            try:
                return model.model_validate_json(extract_json(answer))
            except (ValueError, ValidationError) as second:
                raise LLMError(f"model did not return valid JSON after one repair: {str(second)[:200]}") from second

    # --- embeddings ---------------------------------------------------

    def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch):
            chunk = texts[i : i + batch]
            if self.api == "ollama":
                r = self._client.post(self.url + "/api/embed", json={"model": self.embed_model, "input": chunk})
                if r.status_code != 200:
                    raise LLMError(f"embedding failed (HTTP {r.status_code}): {r.text[:200]}")
                vectors.extend(r.json()["embeddings"])
            else:
                r = self._client.post(self.url + "/embeddings", json={"model": self.embed_model, "input": chunk})
                if r.status_code != 200:
                    raise LLMError(f"embedding failed (HTTP {r.status_code}): {r.text[:200]}")
                rows = sorted(r.json()["data"], key=lambda d: d["index"])
                vectors.extend(d["embedding"] for d in rows)
        return np.asarray(vectors, dtype=np.float32)
