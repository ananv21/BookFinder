import os
os.environ["OMP_NUM_THREADS"] = "1"
import streamlit as st
from pyserini.search.lucene import LuceneSearcher
from sentence_transformers import SentenceTransformer

from bm25_retrieval import load_book_db, search_book_db
import semantic_retrieval


@st.cache_resource
def load_resources():
    books = load_book_db("src_data/whatsthatbook_14441_gold_books.jsonl")
    searcher = LuceneSearcher("book_index")
    searcher.set_bm25(k1=0.9, b=0.4)
    return books, searcher


@st.cache_resource
def load_semantic(_books):
    m = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")
    if not os.path.exists("faiss_index"):
        semantic_retrieval.build_faiss_db(_books, m, "faiss_index")
    idx, ids = semantic_retrieval.load_faiss_db("faiss_index")
    return m, idx, ids


st.title("BookFinder")
st.write("Describe a book you remember and we will try to find it.")

books, searcher = load_resources()

query = st.text_area("Book description", height=150)
method = st.radio("Search method", ["BM25", "Semantic"], horizontal=True)
top_k = st.slider("Number of results", 1, 20, 10)

if st.button("Search") and query.strip():
    if method == "BM25":
        results = search_book_db(searcher, books, query, k=top_k)
    else:
        m, idx, ids = load_semantic(books)
        results = semantic_retrieval.search_book_db(m, idx, ids, books, query, k=top_k)
    if not results:
        st.write("No results found.")
    for rank, r in enumerate(results, start=1):
        record = books[r["id"]]
        st.subheader(f"{rank}. {r['title']}")
        st.write(f"by {r['author']} | score: {r['score']:.3f}")
        with st.expander("Description"):
            st.write(record.get("description", ""))
