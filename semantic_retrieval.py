import os
os.environ["OMP_NUM_THREADS"] = "1"
import json
import faiss
from sentence_transformers import SentenceTransformer
from bm25_retrieval import load_book_db, results_see


def book_txt(rec):
    desc = rec["description"]
    if len(desc) > 376:
        desc = desc[376:]
    desc = desc.replace("...more", "").strip()
    genres = ", ".join(rec["genres"])
    return f"{rec['title']} by {rec['author']}. {genres}. {desc}"


#referenced mp1 code
def build_faiss_db(db, m, folder):
    os.makedirs(folder, exist_ok=True)
    ids = []
    txts = []
    for i in db:
        ids.append(i)
        txts.append(book_txt(db[i]))
    #print(txts[0])
    emb = m.encode(txts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    #print(emb.shape)
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    faiss.write_index(idx, os.path.join(folder, "books.index"))
    with open(os.path.join(folder, "ids.json"), 'w') as f:
        json.dump(ids, f)


def load_faiss_db(folder):
    idx = faiss.read_index(os.path.join(folder, "books.index"))
    with open(os.path.join(folder, "ids.json"), 'r') as f:
        ids = json.load(f)
    return idx, ids


#referenced mp1 code
def search_book_db(m, idx, ids, db, q, k=10):
    q_emb = m.encode([q], normalize_embeddings=True)
    scores, rows = idx.search(q_emb, k)
    res = []
    for i in range(k):
        book_id = ids[rows[0][i]]
        rec = db[book_id]
        res.append({
            "id": book_id,
            "score": float(scores[0][i]),
            "title": rec["title"],
            "author": rec["author"],
        })
    return res


def book_finder():
    db = load_book_db("src_data/whatsthatbook_14441_gold_books.jsonl")
    m = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")
    folder = "faiss_index"

    if not os.path.exists(folder):
        print("building faiss index")
        build_faiss_db(db, m, folder)
    idx, ids = load_faiss_db(folder)
    #print("books:", len(db), "vectors:", idx.ntotal)

    while True:
        print()
        q = input("Describe the book (or type quit): ")
        if q == "quit":
            break
        res = search_book_db(m, idx, ids, db, q, k=10)
        results_see(res)


if __name__ == "__main__":
    book_finder()
