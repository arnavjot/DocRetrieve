"""Hybrid retrieval, reranking and the relevance cutoff, offline.

A real Chroma in a temp folder, with a fake embedding model whose vectors are
picked by hand (so "vectors miss it" is deterministic), a fake cross-encoder
and a fake LLM: nothing calls Gemini or downloads a model.
"""
from typing import Dict, List, Optional

import pytest
from langchain.schema import Document
from langchain_community.llms.fake import FakeListLLM
from pydantic.v1 import Field

import services.retriever as retriever_module
import services.vectorstore as vectorstore_module
from services.retriever import HybridRetriever, configured_cutoff, rrf, tokenize

CODE = "Relocation policy POL-305: repay the payment if you leave within a year."
GYM = "Gym memberships are reimbursed monthly."
HOTEL = "Hotels are capped per night."
LEAVE = "Parental leave lasts sixteen weeks."
QUESTION = "What does POL-305 say?"

# The question's vector points at GYM and HOTEL, away from CODE: an embedding
# model that blurs the policy code.
VECTORS: Dict[str, List[float]] = {
    CODE: [0.0, 0.0, 1.0],
    GYM: [1.0, 0.0, 0.1],
    HOTEL: [0.9, 0.1, 0.1],
    LEAVE: [0.0, 1.0, 0.0],
    QUESTION: [1.0, 0.0, 0.0],
}


class HandPickedEmbeddings:
    def _vec(self, text: str) -> List[float]:
        return VECTORS.get(text, [0.3, 0.3, 0.3])

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class FakeCrossEncoder:
    """Scores a chunk by how many times it says 'leave'; records every call."""

    def __init__(self):
        self.calls: List[List[tuple]] = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return [float(text.lower().count("leave")) for _, text in pairs]


class RecordingLLM(FakeListLLM):
    prompts: List[str] = Field(default_factory=list)

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager=None, **kwargs) -> str:
        self.prompts.append(prompt)
        return super()._call(prompt, stop, run_manager, **kwargs)


@pytest.fixture
def make_store(tmp_path, monkeypatch):
    """A VectorStoreService on a fresh Chroma folder with the hand-picked embeddings."""
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path))
    monkeypatch.delenv("RELEVANCE_CUTOFF", raising=False)
    monkeypatch.setattr(vectorstore_module, "load_embeddings",
                        lambda: (HandPickedEmbeddings(), "hand-picked"))

    def make(mode="hybrid", docs=None):
        store = vectorstore_module.VectorStoreService(retrieval_mode=mode)
        pages = docs or [(CODE, 3), (GYM, 1), (HOTEL, 2), (LEAVE, 4)]
        store.add_documents([Document(page_content=t, metadata={"page": p}) for t, p in pages],
                            "policies.pdf")
        return store
    return make


# --- fusion and keyword search ----------------------------------------------

def test_rrf_rewards_chunks_both_lists_rank_well():
    fused = rrf([["a", "b", "c"], ["c", "a"]])
    assert [key for key, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)   # a: rank 1 and rank 2
    assert fused[1][1] == pytest.approx(1 / 63 + 1 / 61)   # c: rank 3 and rank 1
    assert fused[2][1] == pytest.approx(1 / 62)            # b: one list only


def test_tokenize_splits_codes_the_same_way_in_question_and_chunk():
    assert tokenize("What does POL-305 say?") == ["pol", "305", "say"]
    assert {"pol", "305"} <= set(tokenize(CODE))


def test_bm25_finds_an_exact_code_that_vectors_miss(make_store):
    vector = make_store(mode="vector")
    assert CODE not in [d.page_content for d in vector.search(QUESTION, k=2).docs]

    hybrid = make_store(mode="hybrid")
    assert hybrid.retriever.bm25().search(QUESTION, n=5)[0][0] in \
        hybrid.vectorstore.get(where={"page": 3})["ids"]
    assert hybrid.search(QUESTION, k=2).docs[0].page_content == CODE


def test_vector_mode_returns_what_chroma_similarity_search_did(make_store):
    """RETRIEVAL_MODE=vector keeps the app's old behaviour: Chroma's order."""
    store = make_store(mode="vector")
    old = [d.page_content for d in store.vectorstore.similarity_search(QUESTION, k=3)]
    assert [d.page_content for d in store.search(QUESTION, k=3).docs] == old


# --- reranking -----------------------------------------------------------------

def test_reranker_reorders_the_fused_candidates_and_keeps_4(make_store):
    docs = [(CODE, 3), (GYM, 1), (HOTEL, 2), (LEAVE, 4)] + [(f"Filler passage {i}.", 10 + i) for i in range(6)]
    store = make_store(mode="hybrid", docs=docs)
    reranker = FakeCrossEncoder()
    rerank = HybridRetriever(store.vectorstore, store.embeddings, mode="hybrid_rerank", reranker=reranker)

    result = rerank.search(QUESTION, k=4)
    assert len(result.docs) == 4
    # The fake scorer likes chunks saying "leave": CODE (once) and LEAVE (once)
    # come first, though vectors rank LEAVE low.
    assert {d.page_content for d in result.docs[:2]} == {CODE, LEAVE}
    assert result.scores == sorted(result.scores, reverse=True)
    # It read every fused candidate once, paired with the question.
    assert len(reranker.calls) == 1 and len(reranker.calls[0]) == len(docs)
    assert all(q == QUESTION for q, _ in reranker.calls[0])


# --- relevance cutoff ------------------------------------------------------------

def _rag(store, monkeypatch):
    import agents.rag_agent as rag_module
    llm = RecordingLLM(responses=["From the documents: repay it (policies.pdf, page 3)."])
    monkeypatch.setattr(rag_module, "ChatGoogleGenerativeAI", lambda **kwargs: llm)
    return rag_module.RAGAgent(vectorstore_service=store), llm


def test_cutoff_refuses_without_calling_the_llm(make_store, monkeypatch):
    from agents.rag_agent import NOT_FOUND
    store = make_store(mode="hybrid_rerank")
    store.retriever._reranker = FakeCrossEncoder()
    store.retriever.cutoff = 5.0           # every chunk scores 0 or 1: all refused

    rag, llm = _rag(store, monkeypatch)
    result = rag.query(QUESTION)
    assert result == {"answer": NOT_FOUND, "sources": []}
    assert llm.prompts == []               # Gemini was never asked

    store.retriever.cutoff = 0.5           # CODE scores 1: it passes, and the LLM answers
    assert "repay" in rag.query(QUESTION)["answer"]
    assert len(llm.prompts) == 1


def test_agent_search_applies_the_same_cutoff(make_store):
    from agents.doc_agent import DocTools
    store = make_store(mode="hybrid")
    store.retriever.cutoff = 1.01          # above any cosine similarity: everything is refused
    tools = DocTools(store)
    assert tools.search_docs(QUESTION) == "No matching passages."
    assert tools.evidence == []


def test_default_cutoffs_follow_mode_and_embedding_model(monkeypatch):
    from services.embeddings import LOCAL_MODEL
    monkeypatch.delenv("RELEVANCE_CUTOFF", raising=False)
    assert configured_cutoff("hybrid_rerank", "models/gemini-embedding-001") == \
        retriever_module.DEFAULT_CUTOFFS["hybrid_rerank"]
    assert configured_cutoff("vector", LOCAL_MODEL) == retriever_module.DEFAULT_CUTOFFS["vector"]
    # Cosine cutoffs were tuned on the local model only.
    assert configured_cutoff("vector", "models/gemini-embedding-001") is None
    monkeypatch.setenv("RELEVANCE_CUTOFF", "off")
    assert configured_cutoff("hybrid_rerank", LOCAL_MODEL) is None
    monkeypatch.setenv("RELEVANCE_CUTOFF", "1.5")
    assert configured_cutoff("vector", "models/gemini-embedding-001") == 1.5


def test_unknown_retrieval_mode_is_rejected():
    with pytest.raises(ValueError):
        HybridRetriever(vectorstore=None, embeddings=None, mode="keyword")


# --- citations ---------------------------------------------------------------------

def test_citations_keep_file_and_page_for_keyword_only_hits(make_store, monkeypatch):
    """A chunk that only BM25 found is rebuilt from the BM25 index: it must
    still carry its file and page to the RAG sources and the agent's labels."""
    from agents.doc_agent import DocTools
    store = make_store(mode="hybrid")
    monkeypatch.setattr(retriever_module, "CANDIDATES", 2)   # vectors return GYM and HOTEL, not CODE
    docs = store.search(QUESTION, k=2).docs
    assert [d.page_content for d in docs if d.page_content != CODE] == [GYM]   # CODE came from BM25 alone
    hit = next(d for d in docs if d.page_content == CODE)
    assert hit.metadata["source"] == "policies.pdf" and hit.metadata["page"] == 3

    rag, _ = _rag(store, monkeypatch)
    sources = rag.query(QUESTION)["sources"]
    assert {"source": "policies.pdf", "page": 3} in [{"source": s["source"], "page": s["page"]} for s in sources]
    assert "[policies.pdf, page 3]" in DocTools(store).search_docs(QUESTION)


# --- keeping BM25 in sync -----------------------------------------------------------

def test_adding_and_deleting_a_document_updates_bm25(make_store):
    store = make_store(mode="hybrid")
    assert store.retriever.bm25().search("99", n=5) == []

    store.add_documents([Document(page_content="Expenses are filed on FORM-99.", metadata={"page": 1})], "forms.pdf")
    assert "FORM-99" in store.search("FORM-99", k=1).docs[0].page_content

    # Re-indexing with the same number of chunks: the count is unchanged, so
    # only the invalidation tells BM25 the text changed.
    store.add_documents([Document(page_content="Expenses are filed on FORM-12.", metadata={"page": 1})], "forms.pdf")
    index = store.retriever.bm25()
    assert index.search("99", n=5) == []    # "form" still matches; the number tells them apart
    assert index.search("12", n=5)

    store.delete_document("forms.pdf")
    assert store.retriever.bm25().search("12", n=5) == []
    assert "forms.pdf" not in {m["source"] for m in store.retriever.bm25().metadatas}


def test_an_empty_library_returns_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(vectorstore_module, "load_embeddings", lambda: (HandPickedEmbeddings(), "hand-picked"))
    for mode in retriever_module.MODES:
        store = vectorstore_module.VectorStoreService(retrieval_mode=mode)
        result = store.search(QUESTION)
        assert result.docs == [] and result.refused
