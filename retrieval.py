
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
from torch import nn

from rank_bm25 import BM25Okapi
from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"

MODEL_NAME = "all-MiniLM-L6-v2"

RERANKER_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

ROLE_ACCESS = {
    "employee": ["public"],
    "hr": ["public", "hr"],
    "admin": ["public", "hr", "confidential"]
}


# 2. Tokenization

def tokenize(text):

    return re.findall(
        r"\w+(?:[.-]\w+)*",
        text.lower()
    )


# 3. Reciprocal Rank Fusion

def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, result in enumerate(
            ranking, start=1
        ):

            chunk_id = result["chunk_id"]

            scores[chunk_id] = (
                scores.get(chunk_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


# 4. Retrieval Engine

class RetrievalEngine:

    def __init__(self, role):

        if role not in ROLE_ACCESS:
            raise PermissionError("Invalid role")

        self.role = role

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        # Load reranker only when required
        self.reranker = None

        self.indexes = {}
        self.records = []
        self.record_map = {}

        self.load_authorized_indexes()

        # Build BM25 from authorized records only
        self.tokenized_docs = [
            tokenize(record["text"])
            for record in self.records
        ]

        self.bm25 = (
            BM25Okapi(self.tokenized_docs)
            if self.records
            and any(self.tokenized_docs)
            else None
        )


    # 5. Authorization-aware index loading

    def load_authorized_indexes(self):

        allowed_levels = ROLE_ACCESS[self.role]

        for level in allowed_levels:

            folder = STORAGE_DIR / level

            index_path = folder / "index.faiss"

            metadata_path = (
                folder / "metadata.json"
            )

            with metadata_path.open(
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            records = metadata["records"]

            if metadata["embedding_model"] != MODEL_NAME:
                raise ValueError("Model mismatch")

            if metadata["normalized"] is not True:
                raise ValueError("Invalid normalization")

            # Only load locally generated trusted indexes
            index = faiss.read_index(
                str(index_path)
            )

            if index.ntotal != len(records):
                raise ValueError("Index metadata mismatch")

            if index.d != metadata["dimension"]:
                raise ValueError("Dimension mismatch")

            if index.d != self.model.get_sentence_embedding_dimension():
                raise ValueError("Embedding dimension mismatch")

            if index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("Invalid index metric")

            for record in records:

                if record["access_level"] != level:
                    raise PermissionError(
                        "Invalid access classification"
                    )

                if self.role not in record["allowed_roles"]:
                    raise PermissionError(
                        "Unauthorized metadata"
                    )

                chunk_id = record["chunk_id"]

                if chunk_id in self.record_map:
                    raise ValueError("Duplicate chunk ID")

                self.record_map[chunk_id] = record

            self.indexes[level] = (
                index,
                records
            )

            self.records.extend(records)


    # 6. Dense retrieval

    def dense_search(self, query, top_k=10):

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32
        )

        results = []

        for index, records in self.indexes.values():

            if index.ntotal == 0:
                continue

            k = min(top_k, index.ntotal)

            scores, indices = index.search(
                query_vector,
                k
            )

            for score, idx in zip(
                scores[0],
                indices[0]
            ):

                if idx < 0:
                    continue

                results.append({
                    **records[int(idx)],
                    "dense_score": float(score)
                })

        return sorted(
            results,
            key=lambda x: x["dense_score"],
            reverse=True
        )[:top_k]


    # 7. Sparse retrieval

    def sparse_search(self, query, top_k=10):

        if self.bm25 is None:
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(
            query_tokens
        )

        indices = np.argsort(
            scores
        )[::-1]

        results = []

        query_terms = set(query_tokens)

        for idx in indices:

            idx = int(idx)

            # Exclude documents without keyword matches.
            # BM25 scores can be zero or negative
            # on very small corpora.
            if not query_terms.intersection(
                self.tokenized_docs[idx]
            ):
                continue

            results.append({
                **self.records[idx],
                "bm25_score": float(scores[idx])
            })

            if len(results) >= top_k:
                break

        return results


    # 8. Hybrid retrieval

    def hybrid_search(self, query, top_k=10):

        dense_results = self.dense_search(
            query,
            top_k
        )

        sparse_results = self.sparse_search(
            query,
            top_k
        )

        fused = reciprocal_rank_fusion([
            dense_results,
            sparse_results
        ])

        results = []

        for chunk_id, score in fused[:top_k]:

            results.append({
                **self.record_map[chunk_id],
                "rrf_score": float(score)
            })

        return results


    # 9. Cross-encoder reranking

    def rerank(self, query, results, top_k=3):

        if not results:
            return []

        if self.reranker is None:

            self.reranker = CrossEncoder(
                RERANKER_NAME,
                device="cpu"
            )

        pairs = [
            [query, result["text"]]
            for result in results
        ]

        scores = self.reranker.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
            activation_fn=nn.Identity()
        )

        ranked = [
            {
                **result,
                "rerank_score": float(score)
            }
            for result, score in zip(
                results,
                scores
            )
        ]

        return sorted(
            ranked,
            key=lambda x: x["rerank_score"],
            reverse=True
        )[:top_k]


    # 10. Unified search interface

    def search(
        self,
        query,
        mode="rerank",
        top_k=3
    ):

        query = query.strip()

        if not query or len(query) > 2000:
            raise ValueError("Invalid query")

        if not isinstance(top_k, int):
            raise ValueError("Invalid top_k")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be 1-20")

        if len(self.model.tokenizer.encode(query)) > self.model.max_seq_length:
            raise ValueError("Query exceeds embedding limit")

        start = time.perf_counter()

        if mode == "dense":

            results = self.dense_search(
                query, top_k
            )

        elif mode == "sparse":

            results = self.sparse_search(
                query, top_k
            )

        elif mode == "hybrid":

            results = self.hybrid_search(
                query, top_k
            )

        elif mode == "rerank":

            candidates = self.hybrid_search(
                query,
                top_k=max(10, top_k)
            )

            results = self.rerank(
                query,
                candidates,
                top_k
            )

        else:

            raise ValueError("Invalid retrieval mode")

        # Defense-in-depth authorization check
        for result in results:

            if self.role not in result["allowed_roles"]:
                raise PermissionError(
                    "Unauthorized retrieval result"
                )

        latency = (
            time.perf_counter() - start
        ) * 1000

        return {
            "mode": mode,
            "latency_ms": round(latency, 2),
            "results": results
        }


# 11. Local demonstration

if __name__ == "__main__":

    # Demo identity only.
    # Real role must come from verified authentication.
    engine = RetrievalEngine(role="employee")

    while True:

        query = input("\nQuestion: ").strip()

        if query.lower() == "exit":
            break

        mode = input(
            "Mode (dense/sparse/hybrid/rerank): "
        ).strip().lower()

        try:

            response = engine.search(
                query,
                mode=mode or "rerank"
            )

            print(
                "\nLatency:",
                response["latency_ms"],
                "ms"
            )

            for result in response["results"]:

                print("\nSource:", result["source"])
                print("Page:", result["page"])
                print("Text:", result["text"])

                for key, value in result.items():

                    if key.endswith("_score"):
                        print(key, round(value, 5))

        except (ValueError, PermissionError) as error:

            print("Error:", error)

