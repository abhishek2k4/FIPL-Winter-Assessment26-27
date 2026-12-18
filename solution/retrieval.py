"""Hybrid lexical and semantic retrieval for the small ERP knowledge base."""
from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
CODE_RE = re.compile(r"\b[A-Z]{2,4}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.I)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LOGGER = logging.getLogger(__name__)

SYNONYMS = {
    "voided": "cancelled",
    "void": "cancelled",
    "canceled": "cancelled",
    "slip": "payslip",
    "surplus": "extra",
    "twice": "duplicate",
    "doubled": "duplicate",
    "useby": "expiry",
    "use": "expiry",
}


def tokenize(value: str) -> list[str]:
    tokens = [token.lower() for token in TOKEN_RE.findall(value or "")]
    expanded = list(tokens)
    for token in tokens:
        if token in SYNONYMS:
            expanded.append(SYNONYMS[token])
    return expanded


def _trigrams(value: str) -> Counter[str]:
    compact = " ".join(TOKEN_RE.findall(value.lower()))
    if len(compact) < 3:
        return Counter()
    return Counter(compact[i : i + 3] for i in range(len(compact) - 2))


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(count * right.get(term, 0) for term, count in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


class HybridRetriever:
    """BM25 + character trigrams + local BGE embeddings + exact error codes.

    Semantic search can be disabled with FIPL_SEMANTIC_SEARCH=0. If FastEmbed or
    its local model is unavailable, retrieval safely falls back to lexical search.
    """

    def __init__(
        self,
        documents: list[dict[str, Any]],
        semantic_search: bool | None = None,
    ) -> None:
        self.documents = documents
        self.document_texts = [
            str(doc.get("issue_text") or doc.get("text") or "")
            for doc in documents
        ]
        self.tokens = [tokenize(value) for value in self.document_texts]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))
        self.trigram_vectors = [_trigrams(value) for value in self.document_texts]
        document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        count = max(1, len(documents))
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

        env_enabled = os.getenv("FIPL_SEMANTIC_SEARCH", "1").strip().lower()
        self.semantic_requested = (
            env_enabled not in {"0", "false", "no", "off"}
            if semantic_search is None else semantic_search
        )
        self.semantic_attempted = False
        self.semantic_enabled = False
        self.embedding_model = None
        self.semantic_vectors: list[Any] = []

    @property
    def model_name(self) -> str:
        if self.semantic_enabled:
            return f"bm25-chartrigram-{EMBEDDING_MODEL}"
        return "bm25-chartrigram"

    def warmup(self) -> None:
        """Load the local model and encode documents before ticket processing."""
        self._ensure_semantic()

    def _ensure_semantic(self) -> None:
        if (
            not self.semantic_requested
            or self.semantic_attempted
            or not self.document_texts
        ):
            return

        self.semantic_attempted = True
        try:
            from fastembed import TextEmbedding

            cache_dir = Path.home() / ".cache" / "fastembed"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.embedding_model = TextEmbedding(
                model_name=EMBEDDING_MODEL,
                cache_dir=str(cache_dir),
                threads=2,
            )
            self.semantic_vectors = list(
                self.embedding_model.passage_embed(self.document_texts)
            )
            if len(self.semantic_vectors) != len(self.document_texts):
                raise RuntimeError("Embedding count does not match document count.")
            self.semantic_enabled = True
        except Exception as error:
            self.embedding_model = None
            self.semantic_vectors = []
            LOGGER.warning(
                "Semantic retrieval unavailable (%s); using BM25 and character trigrams.",
                type(error).__name__,
            )

    def _bm25(self, query_tokens: list[str], index: int) -> float:
        frequencies = Counter(self.tokens[index])
        score = 0.0
        k1, b = 1.5, 0.75
        document_length = self.lengths[index]
        for term in query_tokens:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            denominator = frequency + k1 * (
                1 - b + b * document_length / max(1.0, self.average_length)
            )
            score += self.idf.get(term, 0.0) * frequency * (k1 + 1) / denominator
        return score

    def _score_query(self, query: str) -> list[tuple[int, float, bool, float]]:
        self._ensure_semantic()
        query_tokens = tokenize(query)
        query_trigrams = _trigrams(query)
        query_codes = {code.upper() for code in CODE_RE.findall(query)}
        query_vector = None

        if self.semantic_enabled and self.embedding_model is not None:
            try:
                query_vector = next(self.embedding_model.query_embed([query]))
            except Exception as error:
                self.semantic_enabled = False
                self.semantic_vectors = []
                self.embedding_model = None
                LOGGER.warning(
                    "Semantic query embedding failed (%s); falling back to lexical search.",
                    type(error).__name__,
                )

        scored: list[tuple[int, float, bool, float]] = []
        for index, document in enumerate(self.documents):
            bm25 = self._bm25(query_tokens, index)
            bm25_scaled = bm25 / (bm25 + 4.0) if bm25 > 0 else 0.0
            character = _cosine(query_trigrams, self.trigram_vectors[index])
            semantic = 0.0
            if query_vector is not None:
                semantic = max(
                    0.0,
                    min(
                        1.0,
                        sum(
                            float(left) * float(right)
                            for left, right in zip(query_vector, self.semantic_vectors[index])
                        ),
                    ),
                )

            document_codes = {
                str(code).upper() for code in document.get("error_codes", [])
            }
            if not document_codes:
                document_codes = {
                    code.upper() for code in CODE_RE.findall(self.document_texts[index])
                }
            exact_code = bool(query_codes.intersection(document_codes))

            if query_vector is not None:
                score = 0.30 * bm25_scaled + 0.10 * character + 0.60 * semantic
            else:
                score = 0.7 * bm25_scaled + 0.3 * character
            if exact_code:
                score = min(1.0, score + 0.5)
            scored.append((index, score, exact_code, semantic))
        return scored

    @staticmethod
    def split_queries(text: str) -> list[str]:
        """Split multi-issue tickets into sentence-level searches."""
        parts = re.split(r"[.!?;\n]+|\b(?:and also|also)\b", text, flags=re.I)
        cleaned = [part.strip() for part in parts if len(tokenize(part)) >= 3]
        return cleaned[:6] or [text]

    def search(
        self,
        query: str,
        ticket_top_k: int = 5,
        note_top_k: int = 5,
    ) -> dict[str, list[dict[str, Any]]]:
        clauses = self.split_queries(query)
        queries = clauses if len(clauses) > 1 else [query]
        best: dict[int, dict[str, Any]] = {}
        for clause in queries:
            for index, score, exact_code, semantic_score in self._score_query(clause):
                if score <= 0:
                    continue
                existing = best.get(index)
                if existing is None or score > existing["score"]:
                    best[index] = {
                        "document": self.documents[index],
                        "score": score,
                        "semantic_score": semantic_score,
                        "exact_code_match": exact_code,
                        "matched_query": clause,
                    }
                elif exact_code:
                    existing["exact_code_match"] = True

        ranked = sorted(best.values(), key=lambda item: (
            item["score"], item["exact_code_match"], item["document"]["id"]
        ), reverse=True)
        tickets = [
            item for item in ranked
            if item["document"]["source_type"] == "ticket" and item["score"] >= 0.12
        ][:ticket_top_k]
        notes = [
            item for item in ranked
            if item["document"]["source_type"] == "module_note" and item["score"] >= 0.12
        ][:note_top_k]
        return {"tickets": tickets, "notes": notes}
