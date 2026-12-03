"""Persistent local vector memory backed by ChromaDB and sentence-transformers."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from chromadb.utils.embedding_functions import register_embedding_function

from app.config import get_settings
from app.schemas import ResearchFindings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "nexusflow_research"


@register_embedding_function
class LocalSentenceTransformerEF(EmbeddingFunction[Documents]):
    """Zero-cost local embedding function powered by sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        model = self._get_model()
        vectors = model.encode(list(input), normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    @staticmethod
    def name() -> str:
        return "nexusflow_sentence_transformer"

    def default_space(self) -> Space:
        return "cosine"

    def supported_spaces(self) -> list[Space]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalSentenceTransformerEF":
        return LocalSentenceTransformerEF(
            model_name=str(config.get("model_name", EMBEDDING_MODEL_NAME))
        )


class LocalVectorMemory:
    """ChromaDB PersistentClient wrapper for cross-session research memory."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._embedding_fn = LocalSentenceTransformerEF(EMBEDDING_MODEL_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _format_findings(query: str, item: ResearchFindings | dict[str, Any] | str) -> tuple[str, dict[str, Any]]:
        if isinstance(item, ResearchFindings):
            facts = "\n".join(f"- {fact}" for fact in item.synthesized_facts)
            metrics = "\n".join(
                f"- {m.label}: {m.value} {m.unit}".strip()
                for m in item.key_numerical_data
            )
            urls = ", ".join(item.source_urls)
            document = (
                f"Query: {query}\n"
                f"Sub-query: {item.sub_query}\n"
                f"Facts:\n{facts}\n"
                f"Numerical Data:\n{metrics}\n"
                f"Sources: {urls}"
            ).strip()
            metadata: dict[str, Any] = {
                "query": query,
                "sub_query": item.sub_query,
                "source_urls": json.dumps(item.source_urls),
                "stored_at": datetime.now(timezone.utc).isoformat(),
            }
            return document, metadata

        if isinstance(item, dict):
            document = f"Query: {query}\nFindings:\n{json.dumps(item, ensure_ascii=False)}"
            metadata = {
                "query": query,
                "sub_query": str(item.get("sub_query", "")),
                "source_urls": json.dumps(item.get("source_urls", [])),
                "stored_at": datetime.now(timezone.utc).isoformat(),
            }
            return document, metadata

        document = f"Query: {query}\nFindings:\n{str(item)}"
        metadata = {
            "query": query,
            "sub_query": query,
            "source_urls": "[]",
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
        return document, metadata

    def store_findings(
        self,
        query: str,
        findings: ResearchFindings | list[ResearchFindings] | dict[str, Any] | str,
    ) -> int:
        """Persist research findings into ChromaDB and return the number of stored chunks."""
        items: list[ResearchFindings | dict[str, Any] | str]
        if isinstance(findings, list):
            items = findings
        else:
            items = [findings]

        if not items:
            return 0

        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []

        for item in items:
            doc, meta = self._format_findings(query, item)
            digest = hashlib.sha256(f"{query}::{meta['sub_query']}::{doc}".encode("utf-8")).hexdigest()[:24]
            documents.append(doc)
            metadatas.append(meta)
            ids.append(f"rf_{digest}")

        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        return len(documents)

    def retrieve_context(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        """Retrieve up to ``k`` relevant prior findings for the given query."""
        if not query.strip() or k <= 0:
            return []

        count = self._collection.count()
        if count == 0:
            return []

        n_results = min(k, count)
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        context_items: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            context_items.append(
                {
                    "document": doc,
                    "metadata": meta or {},
                    "distance": float(dist) if dist is not None else None,
                }
            )
        return context_items


@lru_cache(maxsize=1)
def get_vector_memory() -> LocalVectorMemory:
    """Return a cached singleton LocalVectorMemory instance."""
    return LocalVectorMemory()


def store_findings(
    query: str,
    findings: ResearchFindings | list[ResearchFindings] | dict[str, Any] | str,
) -> int:
    """Store research findings in the default persistent ChromaDB store."""
    return get_vector_memory().store_findings(query=query, findings=findings)


def retrieve_context(query: str, k: int = 4) -> list[dict[str, Any]]:
    """Retrieve prior research context from the default persistent ChromaDB store."""
    return get_vector_memory().retrieve_context(query=query, k=k)
