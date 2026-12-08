"""
eval_retrieval.py - evaluate BookFinder's BM25 and semantic retrievers.

Each WhatsThatBook query has exactly ONE gold book, so for every query we find
the rank of that book in the retriever's results and compute:
  Recall@k, MRR, nDCG@10, and Precision@10 (capped at 0.1 with one relevant book).

Example:
  python eval_retrieval.py --queries data/wtb_test.jsonl --methods bm25 semantic
"""
import argparse
import json
import math
import os

CUTOFFS = [1, 5, 10, 20, 50, 100]


def load_queries(path, query_field="question", gold_field="book_id", limit=None):
    """Reads a .jsonl (one object per line) or .json (list) file of labeled queries."""
    with open(path, "r") as f:
        if path.endswith(".jsonl"):
            rows = [json.loads(line) for line in f if line.strip()]
        else:
            rows = json.load(f)
    if rows and (query_field not in rows[0] or gold_field not in rows[0]):
        raise KeyError(f"Expected fields '{query_field}' and '{gold_field}'. "
                       f"This file has: {list(rows[0].keys())}. Use --query-field / --gold-field.")
    pairs = [(r[query_field], str(r[gold_field])) for r in rows]
    return pairs[:limit] if limit else pairs


def rank_of_gold(ranked_ids, gold_id):
    """1-based rank of the gold book, or None if it is not retrieved."""
    for i, doc_id in enumerate(ranked_ids, start=1):
        if doc_id == gold_id:
            return i
    return None


def compute_metrics(ranks, cutoffs=CUTOFFS, ndcg_k=10, mrr_k=100):
    n = len(ranks)
    out = {"n_queries": n}
    for k in cutoffs:
        out[f"recall@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n
    out[f"mrr@{mrr_k}"] = sum(1 / r for r in ranks if r is not None and r <= mrr_k) / n
    # one relevant item: ideal DCG is 1, so nDCG = 1 / log2(rank + 1)
    out[f"ndcg@{ndcg_k}"] = sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= ndcg_k) / n
    out[f"precision@{ndcg_k}"] = out[f"recall@{ndcg_k}"] / ndcg_k
    return out


def run_bm25(pairs, db, index_dir, k1, b, depth):
    from tqdm import tqdm
    from pyserini.search.lucene import LuceneSearcher
    from bm25_retrieval import search_book_db
    searcher = LuceneSearcher(index_dir)
    searcher.set_bm25(k1=k1, b=b)
    ranks = []
    for q, gold in tqdm(pairs, desc="BM25"):
        res = search_book_db(searcher, db, q, k=depth)
        ranks.append(rank_of_gold([r["id"] for r in res], gold))
    return ranks


def run_semantic(pairs, db, faiss_dir, depth, device="cpu"):
    from tqdm import tqdm
    from sentence_transformers import SentenceTransformer
    from semantic_retrieval import load_faiss_db, search_book_db, build_faiss_db
    model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1", device=device)
    if not os.path.exists(faiss_dir):
        print("No FAISS index found - building it now (one-time, a few minutes)...")
        build_faiss_db(db, model, faiss_dir)
    idx, ids = load_faiss_db(faiss_dir)
    ranks = []
    for q, gold in tqdm(pairs, desc="Semantic"):
        res = search_book_db(model, idx, ids, db, q, k=depth)
        ranks.append(rank_of_gold([r["id"] for r in res], gold))
    return ranks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", required=True, help="labeled queries file (.jsonl or .json)")
    p.add_argument("--query-field", default="question")
    p.add_argument("--gold-field", default="book_id")
    p.add_argument("--methods", nargs="+", default=["bm25", "semantic"], choices=["bm25", "semantic"])
    p.add_argument("--db", default="data/whatsthatbook_14441_gold_books.jsonl")
    p.add_argument("--bm25-index", default="book_index")
    p.add_argument("--faiss-dir", default="faiss_index")
    p.add_argument("--depth", type=int, default=100, help="how many results to retrieve per query")
    p.add_argument("--limit", type=int, default=None, help="only use the first N queries (for quick tests)")
    p.add_argument("--out", default="eval_results.json")
    p.add_argument("--device", default="cpu", help="device for the embedding model (cpu is safest on Mac)")
    args = p.parse_args()

    from bm25_retrieval import load_book_db
    db = load_book_db(args.db)
    pairs = load_queries(args.queries, args.query_field, args.gold_field, args.limit)
    missing = sum(1 for _, g in pairs if g not in db)
    if missing:
        print(f"Warning: {missing} gold ids are not in the book database.")

    results = {}
    for method in args.methods:
        if method == "bm25":
            ranks = run_bm25(pairs, db, args.bm25_index, 0.9, 0.4, args.depth)
        else:
            ranks = run_semantic(pairs, db, args.faiss_dir, args.depth, args.device)
        results[method] = {"metrics": compute_metrics(ranks), "ranks": ranks}
        print(f"\n{method.upper()} done: " + ", ".join(f"{k}={v:.4f}" for k, v in results[method]["metrics"].items() if k != "n_queries"))
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print()
    for method, r in results.items():
        print(method.upper())
        for name, value in r["metrics"].items():
            print(f"  {name:<14} {value:.4f}" if name != "n_queries" else f"  {name:<14} {value}")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved per-query ranks and metrics to {args.out}")


if __name__ == "__main__":
    main()