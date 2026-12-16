"""Evaluate retrieval (and optionally generation) on eval/questions.jsonl.

    python -m eval.run_eval                     # retrieval: bm25 vs dense vs hybrid
    python -m eval.run_eval --generate          # + answer accuracy / citations / refusals (needs GROQ_API_KEY)

Gold labels: each question names candidate documents and an `evidence` regex; the gold set is
every page of those documents whose text matches the regex. This keeps labels auditable and
counts the same fact appearing in several documents (e.g. Hindi + English versions) as relevant.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from krishi_rag.parse import load_pages
from krishi_rag.retrieve import MODES, Retriever

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def load_questions() -> list[dict]:
    with (EVAL_DIR / "questions.jsonl").open(encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    pages = load_pages()
    for q in qs:
        if q["type"] == "unanswerable":
            q["gold"] = set()
            continue
        rx = re.compile(q["evidence"], re.IGNORECASE)
        q["gold"] = {f"{p['doc_id']}:{p['page']}" for p in pages
                     if p["doc_id"] in q["docs"] and rx.search(norm(p["text"]))}
        if not q["gold"]:
            raise ValueError(f"{q['id']}: evidence regex matched no page — fix the label")
    return qs


def page_key(chunk: dict) -> str:
    return f"{chunk['doc_id']}:{chunk['page']}"


def retrieval_metrics(retriever: Retriever, qs: list[dict], mode: str, k: int = 10,
                      rewrites: dict | None = None) -> dict:
    """mode is a Retriever mode, 'hybrid+rewrite' (hybrid search on the LLM's English rewrite,
    as the app does) or 'hybrid+fused-rewrite' (original and rewrite rankings fused)."""
    rows = []
    t0 = time.perf_counter()
    for q in qs:
        rw = (rewrites or {}).get(q["id"])
        if mode == "hybrid+rewrite":
            hits = retriever.search(rw or q["q"], k=k, mode="hybrid")
        elif mode == "hybrid+fused-rewrite":
            hits = retriever.search(q["q"], k=k, mode="hybrid", extra_queries=[rw] if rw else None)
        else:
            hits = retriever.search(q["q"], k=k, mode=mode)
        keys = [page_key(h.chunk) for h in hits]
        rank = next((i for i, key in enumerate(keys, 1) if key in q["gold"]), None)
        rows.append({"id": q["id"], "type": q["type"], "rank": rank})
    latency_ms = (time.perf_counter() - t0) / len(qs) * 1000

    def agg(subset):
        n = len(subset)
        return {
            "n": n,
            "hit@1": sum(r["rank"] == 1 for r in subset) / n,
            "hit@3": sum(r["rank"] is not None and r["rank"] <= 3 for r in subset) / n,
            "hit@5": sum(r["rank"] is not None and r["rank"] <= 5 for r in subset) / n,
            "mrr@10": sum(1 / r["rank"] for r in subset if r["rank"]) / n,
        }

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    return {"mode": mode, "all": agg(rows), "by_type": {t: agg(v) for t, v in by_type.items()},
            "latency_ms": latency_ms, "rows": rows}


def get_rewrites(qs: list[dict]) -> dict:
    """English rewrites for non-English questions (cached so reruns don't spend API calls)."""
    from krishi_rag.generate import get_client, rewrite_query

    cache_file = RESULTS_DIR / "rewrites.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    client = get_client()
    for q in qs:
        if q["q"] not in cache:
            cache[q["q"]] = rewrite_query(q["q"], client)
            cache_file.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return {q["id"]: cache[q["q"]] for q in qs}


def generation_metrics(retriever: Retriever, qs: list[dict], k: int, models: list[str],
                       rewrites: dict, fresh: bool = False) -> dict:
    """Answers are cached in generation_rows.json keyed by question + retrieved chunks, so reruns
    only pay for questions whose context changed, and a run stopped by the free-tier daily quota
    can be resumed later."""
    from krishi_rag.generate import QuotaExhausted, generate, get_client, is_refusal, query_style
    from krishi_rag.text import detect_lang

    client = get_client()
    cache_file = RESULTS_DIR / "generation_rows.json"
    cache = {} if fresh or not cache_file.exists() else json.loads(cache_file.read_text("utf-8"))
    rows = []
    for q in qs:
        rw = rewrites.get(q["id"])
        hits = retriever.search(rw or q["q"], k=k, mode="hybrid")
        hit_ids = [h.chunk["id"] for h in hits]
        if q["id"] in cache and cache[q["id"]].get("hit_ids") == hit_ids:
            rows.append(cache[q["id"]])
            continue
        t0 = time.perf_counter()
        try:
            ans = generate(q["q"], hits, client=client, models=models)
        except QuotaExhausted as e:
            print(f"  stopping early: {e}; rerun later to resume")
            break
        dt = time.perf_counter() - t0
        text = ans.text
        row = {"id": q["id"], "type": q["type"], "model": ans.model, "answer": text,
               "cited": ans.cited, "latency_s": round(dt, 2), "refused": is_refusal(text),
               "rewrite": rw, "hit_ids": hit_ids}
        if q["type"] == "unanswerable":
            row["correct"] = row["refused"]
        else:
            row["correct"] = all(re.search(m, text, re.IGNORECASE) for m in q["must"])
            cited_keys = [page_key(hits[i - 1].chunk) for i in ans.cited]
            row["has_citation"] = bool(ans.cited)
            row["citation_precision"] = (sum(k_ in q["gold"] for k_ in cited_keys) / len(cited_keys)
                                         if cited_keys else 0.0)
            row["context_has_gold"] = any(page_key(h.chunk) in q["gold"] for h in hits)
        want = query_style(q["q"])
        row["lang_ok"] = (detect_lang(text) == "hi") if want == "Hindi" else (detect_lang(text) == "en")
        rows.append(row)
        cache[q["id"]] = row
        cache_file.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {q['id']:<5} {'OK ' if row['correct'] else 'BAD'} cites={ans.cited} "
              f"{ans.model} {dt:.1f}s", flush=True)
        time.sleep(1)

    ans_rows = [r for r in rows if r["type"] != "unanswerable"]
    un_rows = [r for r in rows if r["type"] == "unanswerable"]
    by_type = defaultdict(list)
    for r in ans_rows:
        by_type[r["type"]].append(r["correct"])
    return {
        "models_used": sorted({r["model"] for r in rows}),
        "n_answered": len(rows),
        "answer_accuracy": sum(r["correct"] for r in ans_rows) / len(ans_rows),
        "accuracy_by_type": {t: sum(v) / len(v) for t, v in by_type.items()},
        "accuracy_when_context_has_gold": (
            sum(r["correct"] for r in ans_rows if r["context_has_gold"])
            / max(1, sum(r["context_has_gold"] for r in ans_rows))),
        "citation_rate": sum(r["has_citation"] for r in ans_rows) / len(ans_rows),
        "citation_precision": statistics.mean(r["citation_precision"] for r in ans_rows),
        "refusal_on_unanswerable": sum(r["refused"] for r in un_rows) / max(1, len(un_rows)),
        "false_refusal_on_answerable": sum(r["refused"] for r in ans_rows) / len(ans_rows),
        "language_match": sum(r["lang_ok"] for r in rows) / len(rows),
        "median_latency_s": statistics.median(r["latency_s"] for r in rows),
        "rows": rows,
    }


def fmt(x: float) -> str:
    return f"{x * 100:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--k", type=int, default=6, help="chunks passed to the LLM")
    ap.add_argument("--model", default=None, help="answer with only this model (default: app's chain)")
    ap.add_argument("--fresh", action="store_true", help="ignore cached generation rows")
    ap.add_argument("--index", default=None, help="index dir (default: data/index)")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM query-rewrite mode")
    args = ap.parse_args()

    qs = load_questions()
    answerable = [q for q in qs if q["type"] != "unanswerable"]
    print(f"{len(qs)} questions ({len(answerable)} answerable); "
          f"avg gold pages/question = {statistics.mean(len(q['gold']) for q in answerable):.1f}")
    retriever = Retriever(Path(args.index)) if args.index else Retriever()
    RESULTS_DIR.mkdir(exist_ok=True)

    from krishi_rag.config import ANSWER_MODELS
    from krishi_rag.generate import get_client
    models = [args.model] if args.model else ANSWER_MODELS
    llm = get_client() is not None and not args.no_llm
    rewrites = get_rewrites(qs) if llm else {}
    modes = [*MODES, "hybrid+fused-rewrite", "hybrid+rewrite"] if llm else list(MODES)
    results = {"embed_model": retriever.meta["embed_model"], "n_chunks": len(retriever.chunks),
               "retrieval": [retrieval_metrics(retriever, answerable, m, rewrites=rewrites)
                             for m in modes]}
    lines = [f"### Retrieval ({len(answerable)} answerable questions, "
             f"{len(retriever.chunks)} chunks, `{results['embed_model']}`)\n",
             "| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results["retrieval"]:
        a, bt = r["all"], r["by_type"]
        lines.append(f"| {r['mode']} | {fmt(a['hit@1'])} | {fmt(a['hit@3'])} | {fmt(a['hit@5'])} | "
                     f"{fmt(a['mrr@10'])} | {fmt(bt['en']['hit@5'])} | {fmt(bt['hi']['hit@5'])} | "
                     f"{fmt(bt['cross']['hit@5'])} | {fmt(bt['hinglish']['hit@5'])} |")
    lines.append("\nPer-language columns are Hit@5.")

    if args.generate:
        if not llm:
            raise SystemExit("GROQ_API_KEY not set; cannot run generation eval")
        g = generation_metrics(retriever, qs, args.k, models, rewrites, args.fresh)
        results["generation"] = g
        lines += [f"\n### Generation ({g['n_answered']}/{len(qs)} questions; models: "
                  f"{', '.join(f'`{m}`' for m in g['models_used'])}; hybrid+rewrite retrieval, "
                  f"top-{args.k} chunks)\n",
                  "| Metric | Value |", "|---|---|",
                  f"| Answer accuracy (all key facts present) | {fmt(g['answer_accuracy'])}% |",
                  f"| ...when retrieved context contains the answer | "
                  f"{fmt(g['accuracy_when_context_has_gold'])}% |",
                  f"| Answers with ≥1 citation | {fmt(g['citation_rate'])}% |",
                  f"| Citation precision (cited page is a gold page) | {fmt(g['citation_precision'])}% |",
                  f"| Correct refusal on out-of-scope questions | {fmt(g['refusal_on_unanswerable'])}% |",
                  f"| False refusal on answerable questions | {fmt(g['false_refusal_on_answerable'])}% |",
                  f"| Reply language matches question | {fmt(g['language_match'])}% |",
                  f"| Median generation latency | {g['median_latency_s']:.2f}s |"]
        lines.append("\nAccuracy by question type: " + ", ".join(
            f"{t} {fmt(v)}%" for t, v in g["accuracy_by_type"].items()))

    report = "\n".join(lines)
    print("\n" + report)
    tag = results["embed_model"].split("/")[-1]
    (RESULTS_DIR / f"results_{tag}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=list), encoding="utf-8")
    (RESULTS_DIR / f"report_{tag}.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
