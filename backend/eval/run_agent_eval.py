"""
RAG chain vs agent mode on multi-step questions (needs a GEMINI_API_KEY).

The eval corpus (eval/corpus.py) is split into three named "documents", one
passage per page, and indexed into a temporary Chroma collection with the local
embedding model, through the app's own VectorStoreService. Each question then
goes through both:

  * RAG   — RAGAgent: one retrieval (top 4 chunks), one answer
  * agent — DocAgent: the ReAct loop with list_documents / search_docs / read_page

8 questions need two facts from two different pages (often two documents); 2 ask
for something the documents don't contain and should be refused. An answer is
correct when it contains every required fact (each a case-insensitive regex);
a refusal is correct when the answer says it couldn't find the information.

Usage:
    python -m eval.run_agent_eval [--pause 15] [--threshold 0.7] [--dry-run]

--dry-run builds the library and runs each tool once, with no Gemini calls.
Exits non-zero when the agent's overall score (correct answers + correct
refusals, out of 10) is below --threshold.

Scope: a tiny fictional handbook with single-topic pages, scored by regex. It
measures whether a second retrieval helps on two-fact questions, not general
answer quality.
"""
import argparse
import os
import re
import shutil
import sys
import tempfile
import time
from typing import Dict, List

from dotenv import load_dotenv

from eval.corpus import CORPUS

# Which passage goes on which page of which document.
LIBRARY = {
    "policies.pdf": ["pto", "remote", "office", "conduct", "security"],
    "benefits.pdf": ["health", "parental", "equipment"],
    "processes.pdf": ["expenses", "reviews"],
}

# (question, required facts: each a regex the answer must match)
MULTI_STEP = [
    ("How many more days of paid vacation do employees get per year than weeks of parental leave?",
     [r"\b4\b|\bfour\b"]),
    ("If I lose my company laptop and also bought a replacement charger myself, how long do I have "
     "to report the loss to IT, and how long do I have to submit the receipt?",
     [r"48 hours", r"30 days"]),
    ("What percentage of the dependents' health premium does the company pay, and how many weeks "
     "of parental leave are offered?",
     [r"60\s?%|60 percent", r"\b16\b|sixteen"]),
    ("Which happens later in the year: health insurance open enrollment or the review cycle in "
     "which promotions are decided? Give both months.",
     [r"november", r"december"]),
    ("How big is the home-office stipend, and above what amount does an expense need manager approval?",
     [r"\b500\b", r"\b75\b"]),
    ("In which city is headquarters, and how often is company hardware refreshed?",
     [r"seattle", r"three years|3 years|every three|every 3"]),
    ("How many weeks of parental leave does Northwind offer, and how many formal performance "
     "reviews happen each year?",
     [r"\b16\b|sixteen", r"twice|two|\b2\b"]),
    ("On which days must hybrid employees be in the office, and what is the minimum password length?",
     [r"tuesday", r"thursday", r"\b14\b|fourteen"]),
]

UNANSWERABLE = [
    "What percentage of salary does Northwind match in the 401(k) plan?",
    "How many paid sick days do employees get each year, separate from vacation?",
]

_REFUSAL = re.compile(
    r"couldn'?t find|could not find|can'?t find|cannot find|don'?t have enough information|"
    r"do not have enough information|not enough information|no information|not in the documents|"
    r"do(?:es)? not (?:contain|mention|include|specify)|doesn'?t (?:contain|mention|include|specify)|"
    r"(?:is|are) not (?:mentioned|specified|provided)|unable to answer", re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer or ""))


def is_correct(answer: str, facts: List[str]) -> bool:
    return all(re.search(f, answer or "", re.IGNORECASE) for f in facts)


def build_library():
    """Index the corpus as three documents in a throwaway Chroma folder."""
    from langchain.schema import Document
    from services.vectorstore import VectorStoreService

    texts = {c["id"]: c["text"] for c in CORPUS}
    vs = VectorStoreService()
    for filename, ids in LIBRARY.items():
        docs = [Document(page_content=texts[i], metadata={"page": n}) for n, i in enumerate(ids, 1)]
        vs.add_documents(docs, filename)
    return vs


def ask(fn, question: str, rate_limited: str, log: Dict) -> Dict:
    """Run one query, waiting out Gemini 429s (at most twice); returns the
    result with its latency (of the attempt that counted)."""
    for attempt in range(3):
        start = time.perf_counter()
        result = fn(question)
        latency = time.perf_counter() - start
        if result["answer"] != rate_limited or attempt == 2:
            return {**result, "latency": latency}
        log["retries"] += 1
        print("    (Gemini rate limit; waiting 65s and retrying)", flush=True)
        time.sleep(65)
    raise AssertionError("unreachable")


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="RAG vs agent mode on multi-step questions")
    ap.add_argument("--pause", type=float, default=15.0, help="seconds between questions (free tier)")
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="minimum agent score, correct answers + refusals out of 10")
    ap.add_argument("--dry-run", action="store_true", help="build the library and test the tools only")
    args = ap.parse_args()

    # Local embeddings and a temporary index: nothing touches backend/data.
    os.environ["EMBEDDING_MODEL"] = "local"
    tmp = tempfile.mkdtemp(prefix="agent-eval-")
    os.environ["CHROMA_PERSIST_DIRECTORY"] = tmp
    if not args.dry_run and not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set (backend/.env); use --dry-run to test offline.")
        return 2
    os.environ.setdefault("GEMINI_API_KEY", "unused-in-dry-run")

    try:
        from agents.doc_agent import CHAT_MODEL, DocAgent, DocTools, RATE_LIMITED

        vs = build_library()
        print(f"Library: {', '.join(f'{f} ({len(p)} pages)' for f, p in LIBRARY.items())}"
              f"  [embeddings: {vs.embedding_model}]")
        if args.dry_run:
            tools = DocTools(vs)
            print(tools.list_documents())
            print(tools.search_docs("parental leave weeks", "benefits.pdf")[:200])
            print(tools.read_page("processes.pdf", 2)[:200])
            return 0

        from agents.rag_agent import RAGAgent
        rag = RAGAgent(vectorstore_service=vs)
        agent = DocAgent(vectorstore_service=vs)
        log = {"retries": 0}
        rows = []
        items = [(q, facts) for q, facts in MULTI_STEP] + [(q, None) for q in UNANSWERABLE]
        print(f"Model: {CHAT_MODEL}   questions: {len(MULTI_STEP)} multi-step + {len(UNANSWERABLE)} unanswerable\n")

        for n, (question, facts) in enumerate(items, 1):
            if n > 1:
                time.sleep(args.pause)
            r = ask(lambda q: rag.query(q), question, RATE_LIMITED, log)
            a = ask(lambda q: agent.query(q), question, RATE_LIMITED, log)
            ok = (lambda ans: is_correct(ans, facts)) if facts else is_refusal
            row = {
                "kind": "multi" if facts else "refuse",
                "rag_ok": ok(r["answer"]), "agent_ok": ok(a["answer"]),
                "rag_s": r["latency"], "agent_s": a["latency"],
                "tool_calls": sum(s["tool"] != "format error" for s in a["steps"]),
                "steps": len(a["steps"]),
            }
            rows.append(row)
            mark = lambda b: "PASS" if b else "FAIL"
            print(f"[{n:2}] {question}")
            print(f"     RAG   {mark(row['rag_ok'])} {r['latency']:5.1f}s  {r['answer'][:160]!r}")
            print(f"     Agent {mark(row['agent_ok'])} {a['latency']:5.1f}s  {a['answer'][:160]!r}")
            trace = " -> ".join(f"{s['tool']}({s['input']})" if s["input"] else s["tool"] for s in a["steps"])
            print(f"     trace: {trace or '(no tool calls)'}", flush=True)

        multi = [r for r in rows if r["kind"] == "multi"]
        refuse = [r for r in rows if r["kind"] == "refuse"]
        count = lambda rs, k: sum(r[k] for r in rs)
        avg = lambda k: sum(r[k] for r in rows) / len(rows)

        print("\n| System | Multi-step correct | Correct refusals | Avg tool calls | Avg steps | Avg latency |")
        print("|---|---|---|---|---|---|")
        print(f"| RAG chain | {count(multi, 'rag_ok')}/{len(multi)} | {count(refuse, 'rag_ok')}/{len(refuse)} "
              f"| 1 retrieval | n/a | {avg('rag_s'):.1f}s |")
        print(f"| Agent | {count(multi, 'agent_ok')}/{len(multi)} | {count(refuse, 'agent_ok')}/{len(refuse)} "
              f"| {avg('tool_calls'):.1f} | {avg('steps'):.1f} | {avg('agent_s'):.1f}s |")
        print(f"\nModel {CHAT_MODEL}, local embeddings, {log['retries']} rate-limit retries.")

        score = (count(multi, "agent_ok") + count(refuse, "agent_ok")) / len(rows)
        verdict = "PASS" if score >= args.threshold else "FAIL"
        print(f"{verdict}: agent scored {score:.0%} (threshold {args.threshold:.0%})")
        return 0 if score >= args.threshold else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
