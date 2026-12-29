
import re
import math
import time

from retrieval import (
    RetrievalEngine,
    reciprocal_rank_fusion
)


# Starting values, not calibrated thresholds
RELEVANCE_THRESHOLD = 0.65
CANDIDATE_K = 10
FINAL_K = 3

ABSTENTION_MESSAGE = (
    "I could not find sufficient information "
    "in the documents available to you."
)


# 1. Convert logits into bounded relevance scores

def sigmoid(value):

    value = max(-60, min(60, float(value)))

    return 1 / (1 + math.exp(-value))


# 2. Adaptive query routing

def route_query(query):

    query = query.strip().lower()

    if query in {
        "hi", "hello", "hey",
        "good morning", "good evening"
    }:
        return "greeting"

    # Exact identifiers, codes and numbers
    if re.search(
        r"\b[a-z]+[_-][a-z0-9_-]+\b",
        query
    ):
        return "sparse"

    # Queries requiring multiple pieces of evidence
    if re.search(
        r"\b(compare|difference|and|versus|both)\b",
        query
    ):
        return "hybrid"

    # Short keyword-oriented queries
    if len(query.split()) <= 3:
        return "hybrid"

    return "dense"


# 3. Lightweight query rewriting

def rewrite_queries(query):

    replacements = {
        "work from home": "remote work",
        "time off": "paid leave",
        "vacation": "annual leave",
        "pay raise": "salary revision",
        "medical insurance": "health insurance",
        "business trip": "business travel",
        "protect my login": "account security authentication",
        "new employee": "employee probation"
    }

    original = query.strip()

    rewritten = original.lower()

    for old, new in replacements.items():

        rewritten = rewritten.replace(old, new)

    queries = [
        original,
        rewritten
    ]

    # Additional keyword-oriented query
    stopwords = {
        "what", "is", "the", "a", "an",
        "how", "can", "i", "do", "does",
        "my", "me", "get", "please",
        "tell", "about"
    }

    keywords = [
        word
        for word in rewritten.split()
        if word not in stopwords
    ]

    if keywords:
        queries.append(" ".join(keywords))

    # Deduplicate and limit retrieval attempts
    return list(dict.fromkeys(queries))[:3]


# 4. Intelligent RAG engine

class IntelligentRAG:

    def __init__(
        self,
        role,
        threshold=RELEVANCE_THRESHOLD
    ):

        if not 0 < threshold < 1:
            raise ValueError("Invalid threshold")

        self.engine = RetrievalEngine(role)

        self.threshold = threshold


    # 5. Multi-Query RAG

    def multi_query_search(
        self,
        query,
        top_k=CANDIDATE_K
    ):

        queries = rewrite_queries(query)

        rankings = []
        record_map = {}

        for alternative in queries:

            response = self.engine.search(
                alternative,
                mode="hybrid",
                top_k=top_k
            )

            results = response["results"]

            rankings.append(results)

            for result in results:

                record_map[
                    result["chunk_id"]
                ] = result

        fused = reciprocal_rank_fusion(
            rankings
        )

        candidates = [
            {
                **record_map[chunk_id],
                "multi_query_score": float(score)
            }

            for chunk_id, score in fused[:top_k]
        ]

        return candidates, queries


    # 6. Optional HyDE retrieval

    def hyde_search(
        self,
        query,
        generate_document,
        top_k=CANDIDATE_K
    ):

        # generate_document must be a trusted,
        # explicitly configured generation function.

        hypothetical = generate_document(query)

        if not isinstance(hypothetical, str):
            raise ValueError("Invalid HyDE document")

        hypothetical = hypothetical.strip()

        if not hypothetical:
            return []

        # Keep generated text within embedding limits
        tokenizer = self.engine.model.tokenizer

        tokens = tokenizer.encode(
            hypothetical,
            add_special_tokens=False
        )

        limit = self.engine.model.max_seq_length - 2

        hypothetical = tokenizer.decode(
            tokens[:limit],
            skip_special_tokens=True
        )

        response = self.engine.search(
            hypothetical,
            mode="dense",
            top_k=top_k
        )

        # Rerank real documents against original query.
        # Never return hypothetical text as evidence.

        return self.engine.rerank(
            query,
            response["results"],
            top_k=top_k
        )


    # 7. Evidence relevance validation

    def validate_evidence(
        self,
        query,
        candidates
    ):

        if not candidates:
            return []

        # Score candidates against original query
        ranked = self.engine.rerank(
            query,
            candidates,
            top_k=len(candidates)
        )

        accepted = []

        for result in ranked:

            score = sigmoid(
                result["rerank_score"]
            )

            if score >= self.threshold:

                accepted.append({
                    **result,
                    "relevance_score": round(
                        score, 4
                    )
                })

        return accepted[:FINAL_K]


    # 8. Corrective retrieval pipeline

    def retrieve(self, query):

        start = time.perf_counter()

        query = query.strip()

        if not query or len(query) > 2000:
            raise ValueError("Invalid query")

        mode = route_query(query)

        trace = {
            "initial_strategy": mode,
            "retrieval_attempts": 0,
            "fallback_used": False,
            "queries": [query]
        }

        # Greetings do not need document retrieval
        if mode == "greeting":

            return {
                "status": "greeting",
                "message": "Hello! Ask me about your documents.",
                "evidence": [],
                "trace": trace,
                "latency_ms": 0
            }

        # Attempt 1: Adaptive retrieval
        response = self.engine.search(
            query,
            mode=mode,
            top_k=CANDIDATE_K
        )

        trace["retrieval_attempts"] += 1

        evidence = self.validate_evidence(
            query,
            response["results"]
        )

        # Attempt 2: Corrective Multi-Query retrieval
        if not evidence:

            trace["fallback_used"] = True

            candidates, queries = (
                self.multi_query_search(query)
            )

            trace["queries"] = queries

            trace["retrieval_attempts"] += len(
                queries
            )

            evidence = self.validate_evidence(
                query,
                candidates
            )

        # Final authorization check
        for record in evidence:

            if self.engine.role not in record["allowed_roles"]:

                raise PermissionError(
                    "Unauthorized evidence"
                )

        latency = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        if not evidence:

            return {
                "status": "abstained",
                "message": ABSTENTION_MESSAGE,
                "evidence": [],
                "trace": trace,
                "latency_ms": latency
            }

        return {
            "status": "ready",
            "message": "Relevant evidence retrieved.",
            "evidence": evidence,
            "trace": trace,
            "latency_ms": latency
        }


# 9. Local demonstration

if __name__ == "__main__":

    # Demo identity only
    rag = IntelligentRAG(
        role="employee"
    )

    while True:

        query = input("\nQuestion: ").strip()

        if query.lower() == "exit":
            break

        try:

            result = rag.retrieve(query)

            print("\nStatus:", result["status"])
            print("Message:", result["message"])
            print("Trace:", result["trace"])
            print("Latency:", result["latency_ms"], "ms")

            for record in result["evidence"]:

                print("\nSource:", record["source"])

                print(
                    "Relevance:",
                    record["relevance_score"]
                )

                print("Text:", record["text"])

        except (ValueError, PermissionError) as error:

            print("Error:", error)
