import time
from typing import List, Dict, Any
from backend.config import settings

_FLASHRANK_CLIENT = None


def get_reranker_client():
    if settings.LOW_MEMORY_MODE:
        return "heuristic"
    global _FLASHRANK_CLIENT
    if _FLASHRANK_CLIENT is None:
        try:
            from flashrank import Ranker
            print(f"[INFO] Initializing FlashRank reranker: {settings.RERANKER_MODEL_NAME}...")
            _FLASHRANK_CLIENT = Ranker(model_name=settings.RERANKER_MODEL_NAME, cache_dir="./data/models")
        except Exception as e:
            print(f"[WARN] FlashRank init exception: {e}. Using fast hybrid score reranker.")
            _FLASHRANK_CLIENT = "heuristic"
    return _FLASHRANK_CLIENT


from backend.retrieval.bm25_search import indic_tokenize


class CrossEncoderReranker:
    """
    Ultra-low latency cross-encoder reranker. Evaluates query-passage relevance
    over top candidate passages in 10-25ms.
    """

    def __init__(self, top_k: int = settings.FINAL_CONTEXT_K):
        self.top_k = top_k
        # Warmup ranker once on init
        self._warmup()

    def _warmup(self):
        try:
            ranker = get_reranker_client()
            if ranker != "heuristic" and ranker is not None:
                from flashrank import RerankRequest
                dummy = [{"id": 0, "text": "warmup sentence", "meta": {}}]
                ranker.rerank(RerankRequest(query="warmup", passages=dummy))
        except Exception:
            pass

    def rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        # Take up to RERANKER_TOP_K candidates
        candidate_subset = candidates[:settings.RERANKER_TOP_K]
        ranker = get_reranker_client()

        if ranker != "heuristic" and ranker is not None:
            try:
                from flashrank import RerankRequest
                # Limit passage length to 350 chars for ultra-fast ONNX inference
                passages = [{"id": i, "text": c["text"][:350], "meta": c} for i, c in enumerate(candidate_subset)]
                rerank_req = RerankRequest(query=query, passages=passages)
                results = ranker.rerank(rerank_req)

                reranked_docs = []
                for res in results:
                    meta = res["meta"]
                    raw_res_score = float(res["score"])
                    base_rrf_score = float(meta.get("score", 0.5))
                    # True cross-encoder score blended with base RRF rank
                    calibrated_score = round(0.75 * raw_res_score + 0.25 * base_rrf_score, 3)
                    reranked_docs.append({
                        **meta,
                        "rerank_score": raw_res_score,
                        "score": calibrated_score
                    })
                
                reranked_docs.sort(key=lambda x: x["score"], reverse=True)
                return reranked_docs[:self.top_k]
            except Exception as e:
                print(f"[WARN] FlashRank rerank failure: {e}")

        # Heuristic scoring fallback
        stop_words = {
            "what", "is", "are", "the", "a", "an", "of", "in", "on", "to", "for",
            "does", "do", "did", "mean", "terms", "about", "tell", "me", "who",
            "won", "when", "where", "why", "how", "can", "you", "and", "or",
            "definition", "meaning", "explain", "describe"
        }
        import re
        query_terms = {w for w in re.findall(r"\w+", query.lower()) if w not in stop_words and len(w) > 1}
        for c in candidate_subset:
            base_score = float(c.get("score", 0.0))
            text_terms = set(re.findall(r"\w+", c["text"].lower()))
            if query_terms:
                overlap = len(query_terms.intersection(text_terms)) / len(query_terms)
            else:
                overlap = 0.0
            boost = 0.25 if overlap >= 0.5 else 0.0
            c["rerank_score"] = min(1.0, round(0.75 * overlap + boost + 0.15 * min(1.0, base_score * 10.0), 4))
            c["score"] = c["rerank_score"]

        sorted_docs = sorted(candidate_subset, key=lambda x: x["score"], reverse=True)
        return sorted_docs[:self.top_k]
