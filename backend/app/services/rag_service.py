from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.models.schemas import RetrievedChunk
from app.services.llm_service import LLMService
from app.utils.config import settings
from app.utils.text import chunk_text


class RAGService:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service
        self.index_path = Path(settings.vector_index_path)
        self.metadata_path = Path(settings.vector_metadata_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> faiss.Index | None:
        if not self.index_path.exists():
            return None
        return faiss.read_index(str(self.index_path))

    def _save_index(self, index: faiss.Index) -> None:
        faiss.write_index(index, str(self.index_path))

    def _load_metadata(self) -> list[dict[str, str]]:
        if not self.metadata_path.exists():
            return []
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _save_metadata(self, metadata: list[dict[str, str]]) -> None:
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    async def ingest_text(self, content: str, source: str) -> dict[str, int | str]:
        chunks = chunk_text(content, chunk_size=settings.rag_chunk_size, overlap=settings.rag_chunk_overlap)
        if not chunks:
            raise ValueError("No valid chunks were generated from the provided content.")

        embeddings = []
        metadata = self._load_metadata()
        for index, chunk in enumerate(chunks):
            vector = await self.llm_service.embed(chunk)
            embeddings.append(vector)
            metadata.append(
                {
                    "source": source,
                    "chunk_id": str(len(metadata)),
                    "position": str(index),
                    "text": chunk,
                }
            )

        matrix = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(matrix)

        index_store = self._load_index()
        if index_store is None:
            index_store = faiss.IndexFlatIP(matrix.shape[1])

        index_store.add(matrix)
        self._save_index(index_store)
        self._save_metadata(metadata)

        return {"status": "trained", "chunks_added": len(chunks), "source": source}

    def reset_knowledge_base(self) -> dict[str, str]:
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()

        return {
            "status": "reset",
            "message": "Knowledge base cleared. All trained vector data has been removed.",
        }

    async def retrieve_context(self, query: str, limit: int = 4) -> list[RetrievedChunk]:
        index_store = self._load_index()
        metadata = self._load_metadata()
        if index_store is None or not metadata:
            return []

        vector = await self.llm_service.embed(query)
        query_matrix = np.array([vector], dtype="float32")
        faiss.normalize_L2(query_matrix)

        scores, indices = index_store.search(query_matrix, min(limit, len(metadata)))
        chunks: list[RetrievedChunk] = []

        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata[idx]
            chunks.append(
                RetrievedChunk(
                    text=item["text"],
                    source=item["source"],
                    score=float(score),
                )
            )
        return chunks
