"""Hybrid question retrieval from lexical and vector indexes."""

import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, vectordb: Chroma) -> None:
        self.vectordb = vectordb
        records = vectordb.get(include=["documents", "metadatas"])
        texts = records.get("documents") or []
        metadatas = records.get("metadatas") or []
        self.documents = [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(texts, metadatas)
            if text
        ]
        tokenized_documents = [_tokenize(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_documents) if tokenized_documents else None

    def retrieve(self, question: str, candidate_count: int = 5) -> str:
        if candidate_count <= 0:
            raise ValueError("candidate_count must be greater than zero")

        vector_results = self.vectordb.similarity_search_with_relevance_scores(
            question, k=candidate_count
        )
        lexical_results = []
        query_tokens = _tokenize(question)
        if self.bm25 is not None and query_tokens:
            scores = self.bm25.get_scores(query_tokens)
            top_indices = sorted(
                range(len(scores)), key=scores.__getitem__, reverse=True
            )[:candidate_count]
            top_indices = [index for index in top_indices if scores[index] > 0]
            lexical_results = [
                (self.documents[index], scores[index]) for index in top_indices
            ]

        fused: dict[object, tuple[Document, float]] = {}
        for results in (vector_results, lexical_results):
            for rank, (doc, _) in enumerate(results, start=1):
                key = doc.metadata.get("block_uuid")
                if key is None:
                    key = (
                        doc.metadata.get("document_id"),
                        doc.metadata.get("page_number"),
                        doc.page_content,
                    )
                previous = fused.get(key)
                fused[key] = (doc, (previous[1] if previous else 0.0) + 1 / (60 + rank))

        ranked = sorted(fused.values(), key=lambda item: item[1], reverse=True)
        return "\n\n".join(
            f"[Hybrid score {score:.4f}]\n"
            f"Document ID: {doc.metadata.get('document_id', 'unknown')} "
            f"[Page {doc.metadata.get('page_number', 'unknown')}, "
            f"block {doc.metadata.get('block_uuid', 'unknown')}]\n"
            f"{doc.page_content}"
            for doc, score in ranked[:candidate_count]
        )
