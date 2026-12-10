"""Agent mode: a LangChain ReAct agent that answers by calling document tools.

The RAG chain (agents/rag_agent.py) retrieves once and answers. That fails on
questions whose facts sit in two places ("How many more days of PTO than weeks
of parental leave?"): one similarity search rarely brings back both passages.
This agent runs a loop instead:

  plan   the model's first Thought decides which documents and searches it needs
  act    it calls tools (list_documents, search_docs, read_page), reads each
         Observation and decides the next step, at most MAX_ITERATIONS times
  check  after the loop, plain Python (no LLM call) decides what is returned:
         sources are only chunks the tools returned in this run, an answer with
         no evidence behind it is replaced, and a run that hit its limit says so

Memory: the client's recent conversation (PII-redacted by the endpoint) goes
into the prompt as chat_history; within a run, the agent's own
Thought/Action/Observation steps (agent_scratchpad) are its working memory.
"""
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from google.api_core.exceptions import TooManyRequests
from google.generativeai.types.generation_types import StopCandidateException
from langchain.agents import AgentExecutor
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.tools import Tool
from langchain.tools.render import render_text_description
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda, RunnablePassthrough

# Importing rag_agent also applies its retry patch to langchain-google-genai,
# so quota errors fail fast here too instead of retrying ten times.
from agents.rag_agent import CHAT_MODEL, NOT_FOUND, message_text
from agents.prompt_templates import AGENT_PROMPT_TEMPLATE, DOCUMENT_TEMPLATE
from services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 6
MAX_EXECUTION_SECONDS = 60
SEARCH_K = 4
CHUNK_CHARS = 1000      # per chunk in a search_docs Observation: whole chunks (document_processor.MAX_CHUNK_CHARS)
PAGE_CHARS = 5000       # per read_page Observation: a whole page of chunks

STOPPED = ("I stopped before finishing: the agent reached its limit of "
           f"{MAX_ITERATIONS} steps or {MAX_EXECUTION_SECONDS} seconds without a final answer. "
           "Try asking a narrower question, or ask it in parts.")
RATE_LIMITED = ("Gemini's rate limit was hit. Wait a minute and try again; if it keeps happening, "
                "the free tier's daily quota is used up and resets at midnight Pacific time.")
# What AgentExecutor returns (early_stopping_method="force") when it hits
# max_iterations or max_execution_time.
_EXECUTOR_STOPPED = "Agent stopped due to iteration limit or time limit."
# Observation the model gets when its output isn't in the ReAct format.
PARSE_ERROR_HINT = ("Invalid format. Reply with 'Thought:', then either 'Action:' and "
                    "'Action Input:' lines, or 'Final Answer:'.")


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def _label(doc: Document, limit: int = CHUNK_CHARS) -> str:
    """A chunk as the RAG prompt shows it: [file, page N] then its text."""
    return DOCUMENT_TEMPLATE.format(
        source=doc.metadata.get("source", "Unknown"),
        page=doc.metadata.get("page", "N/A"),
        page_content=_trim(doc.page_content, limit),
    )


def _parse_input(raw: Any) -> Dict[str, Any]:
    """The ReAct parser hands every tool one string (its Action Input). Tools
    that take several arguments read it as JSON; a bare string is a query."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)  # tolerate ```json fences
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {"query": text.strip("'\"")} if text else {}


class DocTools:
    """The agent's tools for one run. Every chunk a tool returns is recorded
    in self.evidence, which is the only place the response's sources come from."""

    def __init__(self, vectorstore_service: Any):
        self.vs = vectorstore_service
        self.evidence: List[Document] = []
        self._seen: set = set()

    def _record(self, docs: List[Document]) -> None:
        for doc in docs:
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            if key not in self._seen:
                self._seen.add(key)
                self.evidence.append(doc)

    def _unknown(self, filename: str) -> Optional[str]:
        names = sorted(self.vs.indexed_sources())
        if filename in names:
            return None
        return f"No document named {filename!r}. Indexed documents: {', '.join(names) or 'none'}."

    # Typed tool functions -------------------------------------------------

    def list_documents(self) -> str:
        names = sorted(self.vs.indexed_sources())
        return "\n".join(names) if names else "No documents are indexed."

    def search_docs(self, query: str, filename: Optional[str] = None) -> str:
        if not query.strip():
            return 'search_docs needs a query, e.g. {"query": "parental leave"}.'
        where = None
        if filename:
            if (msg := self._unknown(filename)):
                return msg
            where = {"source": filename}
        if hasattr(self.vs, "search"):
            # The app's retriever: RETRIEVAL_MODE and the relevance cutoff, as in the RAG chain.
            docs = self.vs.search(query, k=SEARCH_K, filter=where).docs
        else:
            # A store without it (e.g. a bare Chroma wrapper): plain similarity search.
            docs = self.vs.vectorstore.similarity_search(query, k=SEARCH_K, **({"filter": where} if where else {}))
        self._record(docs)
        return "\n\n".join(_label(d) for d in docs) if docs else "No matching passages."

    def read_page(self, filename: str, page: int) -> str:
        if (msg := self._unknown(filename)):
            return msg
        got = self.vs.vectorstore.get(
            where={"$and": [{"source": filename}, {"page": page}]},
            include=["documents", "metadatas"],
        )
        docs = [Document(page_content=text, metadata=meta)
                for text, meta in zip(got.get("documents") or [], got.get("metadatas") or [])]
        if not docs:
            return f"{filename} has no indexed text on page {page}."
        self._record(docs)
        # Chunks come back in the order they were stored, i.e. reading order.
        text = "\n".join(d.page_content for d in docs)
        return f"[{filename}, page {page}]\n{_trim(text, PAGE_CHARS)}"

    # Adapters from the ReAct parser's single string to the typed functions --

    def _search_adapter(self, raw: Any) -> str:
        args = _parse_input(raw)
        return self.search_docs(str(args.get("query", "")), args.get("filename") or None)

    def _read_page_adapter(self, raw: Any) -> str:
        args = _parse_input(raw)
        try:
            page = int(args.get("page"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 'read_page needs a filename and a page number, e.g. {"filename": "report.pdf", "page": 3}.'
        if not args.get("filename"):
            return 'read_page needs a filename, e.g. {"filename": "report.pdf", "page": 3}.'
        return self.read_page(str(args["filename"]), page)

    def as_tools(self) -> List[Tool]:
        return [
            Tool(name="list_documents", func=lambda _raw="": self.list_documents(),
                 description="Lists the names of the indexed documents. Input: {}"),
            Tool(name="search_docs", func=self._search_adapter,
                 description=('Similarity search over the documents; returns up to 4 passages, each '
                              'labelled [file, page N]. Optionally limit it to one document. Input: '
                              '{"query": "what to look for", "filename": "optional-file.pdf"}')),
            Tool(name="read_page", func=self._read_page_adapter,
                 description=('Returns the full text of one page of one document. Input: '
                              '{"filename": "file.pdf", "page": 3}')),
        ]


def _history_text(history: Optional[List[Dict]]) -> str:
    lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m.get('content', '')}"
             for m in history or [] if m.get("role") in ("user", "assistant")]
    return "\n".join(lines) if lines else "(none)"


def _summary(tool: str, observation: str) -> str:
    """One line about what a step returned, for the UI (no raw text)."""
    if tool == "_Exception":
        return "The model's reply wasn't in the expected format; it was asked to retry."
    labels = re.findall(r"^\[(.+?), page (\S+?)\]", observation, re.MULTILINE)
    if labels:
        pages = ", ".join(dict.fromkeys(f"{s} p.{p}" for s, p in labels))
        return f"{len(labels)} passage{'s' if len(labels) != 1 else ''}: {pages}"
    if tool == "list_documents":
        names = [n for n in observation.splitlines() if n.strip()]
        return f"{len(names)} document{'s' if len(names) != 1 else ''}"
    return _trim(observation.splitlines()[0] if observation else "", 120)


def _reply_text(reply: Any) -> str:
    """The model's reply as one string for the ReAct parser.

    When Gemini splits a reply into several parts, langchain-google-genai 0.0.6
    returns them as a list of {"type": "text", "text": ...} dicts, and LangChain
    0.1 hands that list to the parser, which crashes on it ("expected string or
    bytes-like object"). Joining the parts keeps the reply. An empty reply
    becomes "", which the parser reports as a format error, so the loop goes on
    with PARSE_ERROR_HINT instead of failing.
    """
    return message_text(getattr(reply, "content", reply))


def _model_step(llm: Any) -> Runnable:
    """One model call per loop step, always returning text.

    Gemini sometimes ends a reply with no usable content, which the SDK raises
    as StopCandidateException (seen as finish_reason 10). That call is retried
    once; if it fails again the step returns "", i.e. a format error, and the
    loop continues. Rate-limit errors (TooManyRequests) are not caught here.
    """
    llm_with_stop = llm.bind(stop=["\nObservation"])

    def call(prompt_value: Any, config: RunnableConfig) -> str:
        for attempt in (1, 2):
            try:
                return _reply_text(llm_with_stop.invoke(prompt_value, config))
            except StopCandidateException as e:
                logger.warning(f"Gemini returned no usable reply (attempt {attempt}): {e}")
        return ""

    return RunnableLambda(call)


class DocAgent:
    def __init__(self, vectorstore_service: Optional[Any] = None, llm: Optional[Any] = None):
        if llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI
            from services.embeddings import GEMINI_TRANSPORT
            llm = ChatGoogleGenerativeAI(  # type: ignore[call-arg]
                model=CHAT_MODEL,
                temperature=0.1,
                google_api_key=os.getenv("GEMINI_API_KEY"),
                transport=GEMINI_TRANSPORT,
            )
        self.llm = llm
        self.vectorstore_service = vectorstore_service or VectorStoreService()
        self.prompt = PromptTemplate.from_template(AGENT_PROMPT_TEMPLATE)

    def _build_agent(self, tools: List[Tool]) -> Runnable:
        """The same pipeline as LangChain 0.1.0's create_react_agent
        (scratchpad -> prompt -> model -> ReAct parser), with _model_step in
        place of the bare model call so every reply reaches the parser as text."""
        prompt = self.prompt.partial(
            tools=render_text_description(list(tools)),
            tool_names=", ".join(t.name for t in tools),
        )
        return (
            RunnablePassthrough.assign(
                agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"]))
            | prompt
            | _model_step(self.llm)
            | ReActSingleInputOutputParser()
        )

    def _executor(self, tools: List[Tool]) -> AgentExecutor:
        # Built per run: the tools hold this run's evidence, so concurrent
        # requests never share it.
        return AgentExecutor(
            agent=self._build_agent(tools),  # type: ignore[arg-type]
            tools=tools,
            max_iterations=MAX_ITERATIONS,
            max_execution_time=MAX_EXECUTION_SECONDS,
            early_stopping_method="force",
            handle_parsing_errors=PARSE_ERROR_HINT,
            return_intermediate_steps=True,
        )

    def query(self, question: str, conversation_history: Optional[List[Dict]] = None) -> Dict:
        """Run the agent; returns {"answer", "sources", "steps"}."""
        doc_tools = DocTools(self.vectorstore_service)
        try:
            result = self._executor(doc_tools.as_tools()).invoke(
                {"input": question, "chat_history": _history_text(conversation_history)})
        except TooManyRequests as e:
            logger.warning(f"Gemini quota exhausted: {e}")
            return {"answer": RATE_LIMITED, "sources": [], "steps": []}
        except Exception as e:
            logger.exception("Agent query failed")
            return {"answer": f"I apologize, but I encountered an error: {str(e)}",
                    "sources": [], "steps": []}
        return self.check(result, doc_tools.evidence)

    @staticmethod
    def check(result: Dict, evidence: List[Document]) -> Dict:
        """The deterministic check step: what the run may claim, decided from
        what the tools actually returned rather than from the model's text."""
        steps: List[Tuple[Any, str]] = result.get("intermediate_steps", [])
        trace = [{
            "tool": "format error" if action.tool == "_Exception" else action.tool,
            "input": "" if action.tool == "_Exception" else _trim(str(action.tool_input), 200),
            "summary": _summary(action.tool, str(observation)),
        } for action, observation in steps]

        answer = str(result.get("output", "")).strip()
        if answer == _EXECUTOR_STOPPED:
            answer = STOPPED
        elif not evidence:
            # Whatever the model wrote, no tool backed it up.
            answer = NOT_FOUND

        sources = [{
            "content": doc.page_content[:200] + "...",
            "page": doc.metadata.get("page", "N/A"),
            "source": doc.metadata.get("source", "Unknown"),
        } for doc in evidence]
        return {"answer": answer, "sources": sources, "steps": trace}
