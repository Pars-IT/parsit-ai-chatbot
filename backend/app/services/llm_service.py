from __future__ import annotations

from collections.abc import AsyncGenerator
import json
from typing import Any

import httpx

from app.models.schemas import RetrievedChunk
from app.utils.config import settings


class LLMService:
    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.default_chat_model = settings.default_chat_model
        self.default_embedding_model = settings.default_embedding_model
        self.timeout = settings.ollama_timeout

    def _raise_helpful_error(self, response: httpx.Response) -> None:
        try:
            payload = response.json()
        except Exception:
            payload = {}

        detail = (
            payload.get("error")
            or payload.get("message")
            or response.text.strip()
            or f"Ollama request failed with status {response.status_code}."
        )

        if response.status_code == 404:
            raise ValueError(
                "The selected local Ollama model is not available. "
                "Please install it on your machine first with `ollama pull <model-name>`."
            )

        raise ValueError(f"Ollama request failed: {detail}")

    def _build_messages(
        self,
        user_message: str,
        system_prompt: str | None,
        history: list[dict[str, str]] | None,
        context_chunks: list[RetrievedChunk] | None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []

        base_system_prompt = system_prompt or settings.default_system_prompt
        if context_chunks:
            context_block = "\n\n".join(
                f"[Source: {chunk.source}] {chunk.text}" for chunk in context_chunks
            )
            base_system_prompt = (
                f"{base_system_prompt}\n\n"
                "Use the retrieved knowledge below when it is relevant. "
                "If the answer is not in the context, say so clearly.\n\n"
                f"{context_block}"
            )

        messages.append({"role": "system", "content": base_system_prompt})

        for item in history or []:
            messages.append({"role": item["role"], "content": item["content"]})

        messages.append({"role": "user", "content": user_message})
        return messages

    async def generate_response(
        self,
        user_message: str,
        model: str | None = None,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": model or self.default_chat_model,
            "messages": self._build_messages(user_message, system_prompt, history, context_chunks),
            "stream": False,
            "options": {"temperature": temperature},
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            if response.is_error:
                self._raise_helpful_error(response)
            data = response.json()

        return data.get("message", {}).get("content", "").strip()

    async def stream_response(
        self,
        user_message: str,
        model: str | None = None,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[str, None]:
        payload = {
            "model": model or self.default_chat_model,
            "messages": self._build_messages(user_message, system_prompt, history, context_chunks),
            "stream": True,
            "options": {"temperature": temperature},
        }

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                if response.is_error:
                    body = await response.aread()
                    buffered = httpx.Response(
                        status_code=response.status_code,
                        headers=response.headers,
                        content=body,
                        request=response.request,
                    )
                    self._raise_helpful_error(buffered)
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token

    async def embed(self, text: str, model: str | None = None) -> list[float]:
        payload = {
            "model": model or self.default_embedding_model,
            "input": text,
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/embed", json=payload)
            if response.is_error:
                self._raise_helpful_error(response)
            data = response.json()

        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise ValueError("Ollama did not return embeddings.")

        embedding = embeddings[0]
        if not isinstance(embedding, list):
            raise TypeError("Unexpected embedding payload returned by Ollama.")

        return [float(value) for value in embedding]

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            if response.is_error:
                self._raise_helpful_error(response)
            data: dict[str, Any] = response.json()

        return [model["name"] for model in data.get("models", [])]
