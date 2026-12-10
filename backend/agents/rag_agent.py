from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.schema import AIMessage, HumanMessage
from typing import List, Dict, Optional
import logging
import os
from google.api_core.exceptions import TooManyRequests  # REST 429s; ResourceExhausted (gRPC) is a subclass
from tenacity import retry, stop_after_attempt, retry_if_exception_type, wait_exponential
import google.api_core.exceptions as _gexc
import langchain_google_genai.chat_models as _gcm

# Patch langchain-google-genai 0.0.6 which hardcodes 10 retries on ResourceExhausted.
# We only retry transient ServiceUnavailable errors (two retries, short backoff),
# not quota errors.
def _patched_retry_decorator():
    return retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(max=4),
        retry=retry_if_exception_type(_gexc.ServiceUnavailable),
    )
_gcm._create_retry_decorator = _patched_retry_decorator

from services.vectorstore import VectorStoreService
from services.embeddings import GEMINI_TRANSPORT
from agents.prompt_templates import RAG_PROMPT_TEMPLATE, CONDENSE_QUESTION_TEMPLATE, DOCUMENT_TEMPLATE

logger = logging.getLogger(__name__)

# Google's alias for its newest Flash-Lite model. Fixed IDs get retired (gemini-2.0-flash
# was shut down on June 1, 2026, which turned every answer into a 404), and the
# full Flash alias sits on the newest, busiest model: in Oct 2026 it answered
# free-tier keys with 503s, 429s and 60s gRPC deadlines while Flash-Lite replied
# in 1-2s. Answering from retrieved context doesn't need the larger model.
CHAT_MODEL = "gemini-flash-lite-latest"

# The answer when retrieval returns nothing: the relevance cutoff refused the
# question, or the library is empty. Returned without calling the LLM.
NOT_FOUND = "I couldn't find this in the documents."


def message_text(content) -> str:
    """A model reply's content as one string.

    When Gemini splits a reply into several parts, langchain-google-genai 0.0.6
    returns them as a list of {"type": "text", "text": ...} dicts instead of a
    string, and LangChain 0.1 passes that list on as the answer. Joining the
    parts keeps the reply; a plain string is returned unchanged.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part if isinstance(part, str) else str(part.get("text") or "")
                       for part in content if isinstance(part, (str, dict)))
    return "" if content is None else str(content)

class RAGAgent:
    def __init__(self, vectorstore_service: Optional[VectorStoreService] = None):
        self.llm = ChatGoogleGenerativeAI(  # type: ignore[call-arg]
            model=CHAT_MODEL,
            temperature=0.3,
            google_api_key=os.getenv("GEMINI_API_KEY"),
            transport=GEMINI_TRANSPORT,
        )
        # Injected by the app so the agent reads the same store the upload path
        # writes to. Constructing one here is a fallback for standalone use.
        self.vectorstore_service = vectorstore_service or VectorStoreService()
        self.retriever = self.vectorstore_service.get_retriever()

        # No memory object: the client sends the history with each request, so
        # the chain stays stateless and one agent can serve every caller.
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            combine_docs_chain_kwargs={
                "prompt": PromptTemplate.from_template(RAG_PROMPT_TEMPLATE),
                "document_prompt": PromptTemplate.from_template(DOCUMENT_TEMPLATE),
            },
            condense_question_prompt=PromptTemplate.from_template(CONDENSE_QUESTION_TEMPLATE),
            return_source_documents=True,
            # No chunks passed the relevance cutoff: answer without the LLM.
            response_if_no_docs_found=NOT_FOUND,
        )
    
    def query(self, question: str, conversation_history: Optional[List[Dict]] = None) -> Dict:
        """Process a query and return answer with sources"""
        try:
            chat_history = [
                HumanMessage(content=msg["content"]) if msg["role"] == "user" else AIMessage(content=msg["content"])
                for msg in conversation_history or []
                if msg["role"] in ("user", "assistant")
            ]
            result = self.chain({"question": question, "chat_history": chat_history})
            
            sources = [
                {
                    "content": doc.page_content[:200] + "...",
                    "page": doc.metadata.get("page", "N/A"),
                    "source": doc.metadata.get("source", "Unknown")
                }
                for doc in result.get("source_documents", [])
            ]
            return {"answer": message_text(result["answer"]), "sources": sources}
        
        except TooManyRequests as e:
            # Google's message names the quota that ran out (per minute or per day).
            logger.warning(f"Gemini quota exhausted: {e}")
            return {
                "answer": "Gemini's rate limit was hit. Wait a minute and try again; if it keeps happening, the free tier's daily quota is used up and resets at midnight Pacific time.",
                "sources": []
            }
        except Exception as e:
            # The client only sees the message; the traceback belongs in the server log.
            logger.exception("Query failed")
            return {
                "answer": f"I apologize, but I encountered an error: {str(e)}",
                "sources": []
            }