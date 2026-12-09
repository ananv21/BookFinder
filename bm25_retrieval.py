import json
from pyserini.search.lucene import LuceneSearcher


#referenced mp1 code
def load_book_db(file):
    db = {}
    with open(file, 'r') as f:
        for line in f:
            rec = json.loads(line)
            db[rec["id"]] = rec
    return db


#referenced mp1 code
def search_book_db(s, db, q, k=10):
    words = q.split()
    q = " ".join(words[:500])
    hits = s.search(q, k=k)
    res = []
    for hit in hits:
        rec = db[hit.docid]
        res.append({
            "id": hit.docid,
            "score": hit.score,
            "title": rec["title"],
            "author": rec["author"],
        })
    return res


def results_see(res):
    rank = 1
    for r in res:
        print(f"{rank}. {r['title']} by {r['author']} (score: {round(r['score'], 3)})")
        rank = rank + 1


def book_finder():
    db = load_book_db("src_data/whatsthatbook_14441_gold_books.jsonl")
    s = LuceneSearcher("book_index")
    s.set_bm25(k1=0.9, b=0.4)

    while True:
        print()
        q = input("Describe the book (or type quit): ")
        if q == "quit":
            break
        res = search_book_db(s, db, q, k=10)
        results_see(res)


if __name__ == "__main__":
    book_finder()
