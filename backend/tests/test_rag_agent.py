import pytest
from agents.rag_agent import RAGAgent

@pytest.fixture
def rag_agent():
    return RAGAgent()

def test_rag_agent_initialization(rag_agent):
    """Test RAG agent initializes correctly"""
    assert rag_agent.llm is not None
    assert rag_agent.retriever is not None
    assert rag_agent.chain is not None

def test_query_structure(rag_agent):
    """Test query returns correct structure"""
    result = rag_agent.query("What is AI?")
    assert "answer" in result
    assert "sources" in result
    assert isinstance(result["sources"], list)

def test_history_is_per_request(rag_agent):
    """Each query sees only the history it was sent, never a previous caller's."""
    seen = []
    rag_agent.chain = lambda inputs: seen.append(inputs) or {"answer": "a", "source_documents": []}
    rag_agent.query("q2", [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}])
    rag_agent.query("q3")
    assert [m.content for m in seen[0]["chat_history"]] == ["q1", "a1"]
    assert seen[1]["chat_history"] == []
def test_failures_reach_the_server_log(rag_agent, caplog):
    def broken_chain(inputs):
        raise RuntimeError("upstream down")
    rag_agent.chain = broken_chain
    assert "upstream down" in rag_agent.query("q")["answer"]
    assert "Query failed" in caplog.text


def test_quota_errors_get_a_friendly_answer(rag_agent):
    """Over REST a Gemini 429 is TooManyRequests (ResourceExhausted is only the
    gRPC form); both must give the 'wait a minute' answer, not a raw error."""
    from google.api_core.exceptions import ResourceExhausted, from_http_status
    for error in (from_http_status(429, "quota"), ResourceExhausted("quota")):
        def limited(inputs, error=error):
            raise error
        rag_agent.chain = limited
        assert "rate limit" in rag_agent.query("q")["answer"]


def test_an_answer_split_into_parts_comes_back_as_one_text(rag_agent):
    """Gemini sometimes splits a reply into parts, which langchain-google-genai
    returns as a list; the answer must still be one string."""
    rag_agent.chain = lambda inputs: {
        "answer": [{"type": "text", "text": "You have 48 hours to report it, "},
                   {"type": "text", "text": "and 30 days to submit the receipt."}],
        "source_documents": [],
    }
    assert rag_agent.query("q")["answer"] == "You have 48 hours to report it, and 30 days to submit the receipt."
