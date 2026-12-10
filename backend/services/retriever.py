"""Hybrid retrieval: vector search + BM25 keyword search, fused by reciprocal
rank fusion, optionally reranked by a cross-encoder, with a relevance cutoff.

Modes (RETRIEVAL_MODE, read once at startup):

  vector         Chroma similarity search, top k. What the app always did.
  hybrid         Chroma top 20 and BM25 top 20 over the same chunks, merged by
                 reciprocal rank fusion (RRF): score = sum of 1 / (60 + rank)
                 over the lists a chunk appears in. Vectors match meaning;
                 BM25 matches exact words, so a policy code like "POL-305" or a
                 form name, which embeddings blur, still ranks.
  hybrid_rerank  hybrid, then a cross-encoder reads (question, chunk) pairs for
                 the fused top 20 and the best k are kept. Slower, but it scores
                 relevance directly instead of comparing two separate vectors.

Relevance cutoff: when the best chunk scores below the cutoff (the reranker's
score in hybrid_rerank; the best cosine similarity otherwise) the search returns
nothing, and the RAG chain answers NOT_FOUND without calling the LLM.

Keeping BM25 in sync: Chroma is the single source of truth. The BM25 index is
built in memory from the chunks stored in Chroma, on the first search, and
marked stale whenever VectorStoreService adds or deletes a document; the next
search rebuilds it. A count check also catches writes that bypass the service.
A rebuild reads every chunk once and tokenizes it: linear in the size of the
library (milliseconds for hundreds of chunks, seconds for ~100k), paid by the
first query after a change, never by the upload itself.
"""
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain.schema import BaseRetriever, Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

MODES = ("vector", "hybrid", "hybrid_rerank")
# hybrid_rerank won the extended eval (best hit@1 and MRR, same hit@4 and
# refusals as vector, with a much wider cutoff margin); README, "Retrieval".
DEFAULT_MODE = "hybrid_rerank"
CANDIDATES = 20         # from each of vector and BM25, and what the reranker reads
RRF_K = 60
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Default cutoffs per mode, chosen from eval/run_eval.py --sweep (see README,
# "Retrieval"): the highest cutoff that refuses no answerable eval question,
# at the midpoint of the gap between the lowest-scoring answerable question and
# the highest-scoring out-of-scope one below it. A wrongly refused answer is a
# hard failure; an out-of-scope question that passes still meets the prompt's
# own abstain rule. The cosine cutoffs (vector, hybrid) are those of the
# default local model, all-MiniLM-L6-v2. Each embedding model puts its
# similarities on its own scale, so other local models have their own cosine
# cutoff, derived the same way (LOCAL_COSINE_CUTOFFS), and a model with none
# (Gemini) has the cosine cutoff off unless RELEVANCE_CUTOFF sets one. The
# reranker's score (a logit) doesn't depend on the embedding model.
DEFAULT_CUTOFFS: Dict[str, Optional[float]] = {"vector": 0.215, "hybrid": 0.215, "hybrid_rerank": -10.27}
LOCAL_ONLY_CUTOFF_MODES = ("vector", "hybrid")
# Derived with the same rule from eval/run_eval.py --mode vector --sweep, per
# model (README, "Choosing the local embedding model").
LOCAL_COSINE_CUTOFFS: Dict[str, float] = {
    "BAAI/bge-small-en-v1.5": 0.585,
    "intfloat/e5-small-v2": 0.805,
    "thenlper/gte-small": 0.815,
}

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its me my "
    "of on or our so that the their there this to under was we what when where which who "
    "why will with you your".split())


def tokenize(text: str) -> List[str]:
    """Lowercased words and numbers, stopwords dropped. "POL-305" -> pol, 305;
    "1,200" -> 1, 200 (the same split for the question and the chunk)."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> List[Tuple[str, float]]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) for every id in
    it (rank from 1). Returns (id, score), best first; ties keep first-seen order."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _matches(meta: Dict, where: Optional[Dict]) -> bool:
    return not where or all(meta.get(k) == v for k, v in where.items())


class BM25Index:
    """BM25 over a fixed list of chunks (rebuilt, not updated, on change)."""

    def __init__(self, ids: List[str], texts: List[str], metadatas: List[Dict]):
        self.ids, self.texts, self.metadatas = ids, texts, metadatas
        self._bm25 = BM25Okapi([tokenize(t) or [""] for t in texts]) if texts else None

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, n: int, where: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """Top n (id, score) with a positive score: chunks sharing a query word."""
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        ranked = sorted((i for i in range(len(self.ids))
                         if scores[i] > 0 and _matches(self.metadatas[i], where)),
                        key=lambda i: -scores[i])
        return [(self.ids[i], float(scores[i])) for i in ranked[:n]]


_cross_encoder: Any = None
_cross_encoder_lock = threading.Lock()


def load_cross_encoder() -> Any:
    """The cross-encoder, loaded once per process on first use."""
    global _cross_encoder
    with _cross_encoder_lock:
        if _cross_encoder is None:
            from sentence_transformers import CrossEncoder
            _cross_encoder = CrossEncoder(RERANK_MODEL, max_length=512, device="cpu")
    return _cross_encoder


@dataclass
class SearchResult:
    docs: List[Document]                 # what the caller gets (empty when refused)
    ranked: List[Document] = field(default_factory=list)  # top k before the cutoff
    scores: List[float] = field(default_factory=list)     # one per ranked doc (meaning depends on mode)
    best: float = 0.0                    # the score the cutoff compares
    refused: bool = False


class HybridRetriever:
    """Retrieves chunks from a LangChain Chroma store in one of MODES."""

    def __init__(self, vectorstore: Any, embeddings: Any, mode: Optional[str] = None,
                 cutoff: Optional[float] = None, reranker: Any = None):
        mode = mode or DEFAULT_MODE
        if mode not in MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {', '.join(MODES)}, not {mode!r}")
        self.vectorstore, self.embeddings, self.mode = vectorstore, embeddings, mode
        self.cutoff = cutoff
        self._reranker = reranker
        self._bm25: Optional[BM25Index] = None
        self._bm25_count = -1
        self._lock = threading.Lock()

    # BM25 sync ---------------------------------------------------------------

    def invalidate(self) -> None:
        """Mark the BM25 index stale; the next search rebuilds it."""
        with self._lock:
            self._bm25 = None

    def bm25(self) -> BM25Index:
        count = self.vectorstore._collection.count()
        with self._lock:
            if self._bm25 is None or count != self._bm25_count:
                got = self.vectorstore.get(include=["documents", "metadatas"])
                self._bm25 = BM25Index(got["ids"], got["documents"] or [], got["metadatas"] or [])
                self._bm25_count = count
            return self._bm25

    # Search --------------------------------------------------------------------

    def _vector(self, query: str, n: int, where: Optional[Dict]) -> List[Tuple[str, Document, float]]:
        """Chroma's nearest n as (id, doc, cosine similarity), best first."""
        collection = self.vectorstore._collection
        total = collection.count()
        if not total:
            return []
        qv = self.embeddings.embed_query(query)
        got = collection.query(query_embeddings=[qv], n_results=min(n, total), where=where or None,
                               include=["documents", "metadatas", "embeddings"])
        return [(i, Document(page_content=text, metadata=meta or {}), _cosine(qv, emb))
                for i, text, meta, emb in zip(got["ids"][0], got["documents"][0],
                                              got["metadatas"][0], got["embeddings"][0])]

    def _rerank(self, query: str, docs: List[Document]) -> List[float]:
        model = self._reranker or load_cross_encoder()
        return [float(s) for s in model.predict([(query, d.page_content) for d in docs])]

    def search(self, query: str, k: int = 4, filter: Optional[Dict] = None) -> SearchResult:
        vec = self._vector(query, k if self.mode == "vector" else CANDIDATES, filter)
        best_cosine = vec[0][2] if vec else 0.0

        if self.mode == "vector":
            ranked = [d for _, d, _ in vec[:k]]
            scores = [s for _, _, s in vec[:k]]
            best = best_cosine
        else:
            index = self.bm25()
            by_id = {i: d for i, d, _ in vec}
            keyword = index.search(query, CANDIDATES, filter)
            for i, _ in keyword:
                if i not in by_id:
                    pos = index.ids.index(i)
                    by_id[i] = Document(page_content=index.texts[pos], metadata=dict(index.metadatas[pos]))
            fused = rrf([[i for i, _, _ in vec], [i for i, _ in keyword]])[:CANDIDATES]
            if self.mode == "hybrid":
                ranked = [by_id[i] for i, _ in fused[:k]]
                scores = [s for _, s in fused[:k]]
                best = best_cosine
            else:
                candidates = [by_id[i] for i, _ in fused]
                rerank_scores = self._rerank(query, candidates) if candidates else []
                order = sorted(range(len(candidates)), key=lambda j: -rerank_scores[j])[:k]
                ranked = [candidates[j] for j in order]
                scores = [rerank_scores[j] for j in order]
                best = scores[0] if scores else 0.0

        refused = not ranked or (self.cutoff is not None and best < self.cutoff)
        return SearchResult(docs=[] if refused else ranked, ranked=ranked, scores=scores,
                            best=best, refused=refused)


def configured_mode() -> str:
    return os.getenv("RETRIEVAL_MODE") or DEFAULT_MODE


def configured_cutoff(mode: str, embedding_model: str) -> Optional[float]:
    """RELEVANCE_CUTOFF if set ("off" disables it), else the mode's default;
    cosine defaults apply only to the local embedding models they were tuned on."""
    raw = os.getenv("RELEVANCE_CUTOFF")
    if raw:
        return None if raw.strip().lower() in ("off", "none") else float(raw)
    from services.embeddings import LOCAL_MODEL
    if mode in LOCAL_ONLY_CUTOFF_MODES and embedding_model != LOCAL_MODEL:
        return LOCAL_COSINE_CUTOFFS.get(embedding_model)
    return DEFAULT_CUTOFFS.get(mode)


class LangChainRetriever(BaseRetriever):
    """HybridRetriever behind LangChain's retriever interface, for the RAG chain.
    It returns no documents when the cutoff refuses, so the chain can answer
    NOT_FOUND without calling the LLM (response_if_no_docs_found)."""
    hybrid: Any
    k: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> List[Document]:
        return self.hybrid.search(query, k=self.k).docs
