import json
import re
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.schemas import RetrievedDoc


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_\-]+", text.lower())


class HybridRetriever:
    """Sparse (BM25) + Dense (FAISS) retriever combined with Reciprocal Rank Fusion."""

    def __init__(
        self,
        docs: list[dict],
        embed_model: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
    ):
        self.docs = docs
        self.rrf_k = rrf_k
        self.texts = [f"{d.get('title', '')}. {d['text']}".strip() for d in docs]

        # Sparse lexical index
        tokenized_corpus = [_tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Dense semantic index (L2-normalized vectors + Inner Product == Cosine Similarity)
        self.encoder = SentenceTransformer(embed_model)
        embeddings = self.encoder.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
    ) -> "HybridRetriever":
        docs = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(docs=docs, embed_model=embed_model, rrf_k=rrf_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: Literal["hybrid", "bm25", "dense"] = "hybrid",
    ) -> list[RetrievedDoc]:
        n_docs = len(self.docs)
        top_k = min(top_k, n_docs)

        # 1. BM25 scores & ranks
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        if mode == "bm25":
            return [
                RetrievedDoc(
                    id=self.docs[int(i)]["id"],
                    title=self.docs[int(i)].get("title", ""),
                    text=self.docs[int(i)]["text"],
                    score=float(bm25_scores[int(i)]),
                )
                for i in bm25_ranks[:top_k]
            ]

        # 2. Dense FAISS scores & ranks
        q_emb = self.encoder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        dense_scores, dense_ranks = self.index.search(q_emb, n_docs)
        dense_scores = dense_scores[0]
        dense_ranks = dense_ranks[0]

        if mode == "dense":
            return [
                RetrievedDoc(
                    id=self.docs[int(i)]["id"],
                    title=self.docs[int(i)].get("title", ""),
                    text=self.docs[int(i)]["text"],
                    score=float(s),
                )
                for i, s in zip(dense_ranks[:top_k], dense_scores[:top_k])
            ]

        # 3. Hybrid Reciprocal Rank Fusion
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        return [
            RetrievedDoc(
                id=self.docs[i]["id"],
                title=self.docs[i].get("title", ""),
                text=self.docs[i]["text"],
                score=round(rrf_scores[i], 6),
            )
            for i in ranked_ids
        ]
