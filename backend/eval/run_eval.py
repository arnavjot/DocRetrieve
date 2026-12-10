"""
Retrieval & grounding evaluation for the RAG system.

The corpus (eval/corpus.py) is indexed as one document, one passage per page,
into a temporary Chroma collection through the app's own VectorStoreService, so
retrieval runs the same code the app does. --mode picks the retrieval mode.

Measures, per mode:
  * hit-rate@k        - answerable questions whose relevant passage(s) are all in
                        the top k (both passages for a two-fact question)
  * hit@1, MRR        - stricter, because on a small corpus hit@k saturates:
                        hit@1 = the relevant passage is ranked first (single-
                        passage questions); MRR = mean of 1/rank, where rank is
                        how deep you read to have every relevant passage (0 if
                        not all in the top k)
  * correct refusals  - out-of-scope questions the relevance cutoff refuses
  * wrongly refused   - answerable questions the cutoff refuses
  * grounded-response - answerable: the gold fact(s) reach the model;
                        out-of-scope: refused
  * retrieval time    - average wall time of one retrieval, after a warm-up

With --generate (needs GEMINI_API_KEY) each question not refused by the cutoff
is answered by Gemini with the RAG prompt, and answers are scored for
faithfulness (closeness to the retrieved context) and correct abstention.

Questions: the original 12 (eval.dataset.GOLD) plus 22 harder ones
(eval.dataset.EXTENDED): exact terms, paraphrases, two-passage questions and
in-domain out-of-scope questions. Not covered: PDF parsing, the semantic
chunker and the conversational chain.

Usage:
    python -m eval.run_eval [--mode vector|hybrid|hybrid_rerank] [--k 4]
                            [--cutoff default|off|<number>] [--threshold 0.7]
                            [--sweep] [--generate] [--pause 4]

Exits non-zero when hit-rate or grounded-response rate is below --threshold.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time

from dotenv import load_dotenv

from eval.corpus import CORPUS
from eval.dataset import ALL
from eval.metrics import (
    all_relevant_retrieved,
    answer_faithfulness,
    is_abstention,
    substring_in_contexts,
)

MODES = ("vector", "hybrid", "hybrid_rerank")
SOURCE = "handbook.pdf"


def build_index():
    """The corpus in a throwaway Chroma folder, through VectorStoreService."""
    from langchain.schema import Document
    from services.vectorstore import VectorStoreService

    vs = VectorStoreService()
    docs = [Document(page_content=c["text"], metadata={"page": n, "eval_id": c["id"]})
            for n, c in enumerate(CORPUS, 1)]
    start = time.perf_counter()
    vs.add_documents(docs, SOURCE)
    vs.indexing_seconds = time.perf_counter() - start  # embed + store; model load excluded
    return vs


class Retrieval:
    """One mode's retrieval over the eval index, through the app's HybridRetriever.
    Returns (ids, texts, top_score, refused, seconds)."""

    def __init__(self, vs, mode: str, k: int, cutoff="default"):
        from services.retriever import HybridRetriever, configured_cutoff
        self.k = k
        # "default": the cutoff the app would use for this mode and embedding model.
        self.cutoff = configured_cutoff(mode, vs.embedding_model) if cutoff == "default" else cutoff
        self.retriever = HybridRetriever(vs.vectorstore, vs.embeddings, mode=mode, cutoff=self.cutoff)

    def __call__(self, question: str):
        start = time.perf_counter()
        res = self.retriever.search(question, k=self.k)
        elapsed = time.perf_counter() - start
        # Hit-rate is scored on the ranking before the cutoff; refusals on the cutoff.
        return ([d.metadata["eval_id"] for d in res.ranked], [d.page_content for d in res.ranked],
                res.best, res.refused, elapsed)


def run(mode="vector", k=4, threshold=0.7, generate=False, pause=0.0, sweep=False, cutoff="default"):
    tmp = tempfile.mkdtemp(prefix="eval-index-")
    os.environ["CHROMA_PERSIST_DIRECTORY"] = tmp
    try:
        vs = build_index()
        retrieve = Retrieval(vs, mode, k, cutoff)
        gen = _make_generator() if generate else None
        retrieve(ALL[0]["question"])  # warm-up: model loading isn't retrieval time

        rows, times = [], []
        for n, item in enumerate(ALL):
            ids, contexts, top, refused, elapsed = retrieve(item["question"])
            times.append(elapsed)
            hit = all_relevant_retrieved(ids, item["relevant_ids"])
            rr = 1.0 / (max(ids.index(i) for i in item["relevant_ids"]) + 1) if hit else 0.0

            answer = None
            if gen is not None:
                if refused:
                    answer = "I couldn't find this in the documents."  # the app's reply; no LLM call
                else:
                    if n and pause:
                        time.sleep(pause)
                    answer = gen(item["question"], contexts)

            faith = None
            if item["answerable"]:
                if answer is not None:
                    faith = 0.0 if refused else answer_faithfulness(answer, contexts, vs.embeddings)
                    grounded = (not is_abstention(answer)
                                and substring_in_contexts(item["answer_substring"], [answer])
                                and faith >= 0.4)
                else:
                    grounded = not refused and substring_in_contexts(item["answer_substring"], contexts)
            else:
                grounded = is_abstention(answer) if answer is not None else refused
            rows.append({"item": item, "hit": hit, "rr": rr, "top": top, "refused": refused,
                         "grounded": grounded, "faith": faith, "answer": answer})

        result = _report(rows, mode, k, retrieve.cutoff, times, vs.embedding_model)
        print(f"  indexing time                   : {1000 * vs.indexing_seconds:.1f} ms "
              f"({len(CORPUS)} passages, embed + store)\n")
        if sweep:
            _sweep(rows)
        return result["hit_rate"] >= threshold and result["grounded"] >= threshold, result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _report(rows, mode, k, cutoff, times, model):
    ans = [r for r in rows if r["item"]["answerable"]]
    oos = [r for r in rows if not r["item"]["answerable"]]
    hits = sum(r["hit"] for r in ans)
    refusals = sum(r["refused"] for r in oos)
    wrong = sum(r["refused"] for r in ans)
    grounded = sum(r["grounded"] for r in rows) / len(rows)
    avg_ms = 1000 * sum(times) / len(times)

    print(f"\nRetrieval eval   mode={mode}  k={k}  embeddings={model}")
    print(f"{len(rows)} questions: {len(ans)} answerable, {len(oos)} out-of-scope")
    print("-" * 88)
    for r in rows:
        item = r["item"]
        mark = "PASS" if r["grounded"] else "FAIL"
        hit = f"rank={round(1 / r['rr']) if r['rr'] else '-'}" if item["answerable"] else "      "
        ref = " refused" if r["refused"] else ""
        print(f"  [{mark}] {item['kind']:<10} {hit}  top={r['top']:6.2f}{ref:<8}  {item['question'][:48]}")
    print("-" * 88)
    by_kind = []
    for kind in ("original", "exact", "paraphrase", "multi"):
        rs = [r for r in ans if r["item"]["kind"] == kind]
        by_kind.append(f"{kind} {sum(r['hit'] for r in rs)}/{len(rs)}")
    cut = f"cutoff {cutoff}" if cutoff is not None else "no relevance cutoff"
    single = [r for r in ans if len(r["item"]["relevant_ids"]) == 1]
    top1 = sum(r["rr"] == 1.0 for r in single)
    mrr = sum(r["rr"] for r in ans) / len(ans)
    print(f"  hit-rate@{k} (answerable)        : {hits}/{len(ans)} = {hits / len(ans):.1%}")
    print(f"      {' | '.join(by_kind)}   (multi = both passages)")
    print(f"  hit@1 (single-passage questions): {top1}/{len(single)} = {top1 / len(single):.1%}")
    print(f"  MRR (answerable)                : {mrr:.3f}")
    print(f"  correct refusals (out-of-scope) : {refusals}/{len(oos)}   ({cut})")
    print(f"  answerable wrongly refused      : {wrong}/{len(ans)}")
    print(f"  grounded-response rate          : {grounded:.1%}")
    faiths = [r["faith"] for r in ans if r["faith"] is not None]
    if faiths:
        orig = [r["faith"] for r in ans if r["faith"] is not None and r["item"]["kind"] == "original"]
        print(f"  mean answer faithfulness        : {sum(faiths) / len(faiths):.1%} (all answerable), "
              f"{sum(orig) / len(orig):.1%} (original 9)")
    print(f"  avg retrieval time              : {avg_ms:.1f} ms/query")
    print()
    return {"hit_rate": hits / len(ans), "grounded": grounded}


def _sweep(rows):
    """Refusals vs wrongly-refused answerable questions, for cutoffs between
    the observed top scores (a question is refused when its top < cutoff)."""
    ans = [r["top"] for r in rows if r["item"]["answerable"]]
    oos = [r["top"] for r in rows if not r["item"]["answerable"]]
    print("Cutoff sweep on the best chunk's score (refuse when score < cutoff):")
    print(f"  answerable top scores  : min {min(ans):.2f}, sorted low: "
          + ", ".join(f"{s:.2f}" for s in sorted(ans)[:6]))
    print(f"  out-of-scope top scores: " + ", ".join(f"{s:.2f}" for s in sorted(oos)))
    scores = sorted(set(round(s, 2) for s in ans + oos))
    cuts = sorted(set([round((a + b) / 2, 3) for a, b in zip(scores, scores[1:])]))
    print("  cutoff   OOS refused   answerable wrongly refused")
    for c in cuts:
        refused = sum(s < c for s in oos)
        wrong = sum(s < c for s in ans)
        if wrong <= 3:
            print(f"  {c:7.3f}   {refused}/{len(oos)}           {wrong}/{len(ans)}")
    print()


def _make_generator():
    """Return f(question, contexts) -> answer using Gemini + the RAG prompt,
    waiting out a 429 once."""
    from google.api_core.exceptions import TooManyRequests
    from langchain_google_genai import ChatGoogleGenerativeAI
    from agents.prompt_templates import RAG_PROMPT_TEMPLATE
    from agents.rag_agent import CHAT_MODEL, message_text
    from services.embeddings import GEMINI_TRANSPORT

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("--generate needs GEMINI_API_KEY (backend/.env)")
    llm = ChatGoogleGenerativeAI(  # type: ignore[call-arg]
        model=CHAT_MODEL, temperature=0.0, google_api_key=key, transport=GEMINI_TRANSPORT
    )

    def _gen(question, contexts):
        prompt = RAG_PROMPT_TEMPLATE.format(context="\n\n".join(contexts), question=question)
        for attempt in (1, 2):
            try:
                return message_text(llm.invoke(prompt).content)
            except TooManyRequests:
                if attempt == 2:
                    raise
                print("    (Gemini rate limit; waiting 65s and retrying)", flush=True)
                time.sleep(65)

    return _gen


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="RAG retrieval & grounding eval")
    ap.add_argument("--mode", choices=MODES, default=None,
                    help="retrieval mode (default: the app's RETRIEVAL_MODE setting)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--sweep", action="store_true", help="print a relevance-cutoff sweep")
    ap.add_argument("--cutoff", default="default",
                    help="relevance cutoff: a number, 'off', or 'default' (the app's for this mode)")
    ap.add_argument("--generate", action="store_true",
                    help="score faithfulness on real Gemini answers (needs a valid GEMINI_API_KEY)")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between Gemini calls with --generate")
    args = ap.parse_args()

    mode = args.mode or os.getenv("RETRIEVAL_MODE") or "vector"
    cutoff = args.cutoff if args.cutoff == "default" else (
        None if args.cutoff.lower() in ("off", "none") else float(args.cutoff))
    ok, res = run(mode=mode, k=args.k, threshold=args.threshold, generate=args.generate,
                  pause=args.pause, sweep=args.sweep, cutoff=cutoff)
    if not ok:
        print(f"FAIL: below threshold {args.threshold:.0%}  "
              f"(hit-rate={res['hit_rate']:.0%}, grounded={res['grounded']:.0%})")
        sys.exit(1)
    print(f"PASS: hit-rate={res['hit_rate']:.0%}, grounded={res['grounded']:.0%}  "
          f"(threshold {args.threshold:.0%})")


if __name__ == "__main__":
    main()
