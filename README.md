Data files:
1) **data.zip**: Contains **whatsthatbook_14441_gold_books.jsonl**, the raw book dataset from the "What's that Book?" Hugging Face repository. There are 14441 records totally; each corresponds to a unique book (with fields like title, author, description, etc.)
2) **processed_corpus.zip**: Cleaned and processed book dataset for indexing use
3) **book_index.zip**: BM25-index over books in the "What's that Book?" dataset

Code files:
1) **preprocess_and_index.py**: Contains functionalities for preprocessing and indexing the "What's that Book" gold books dataset
2) **bm25_retrieval.py**: Functions for implementing BM25-based retrieval over the book index
3) **semantic_retrieval.py**: Functions for implementing semantic retrieval over books via FAISS embeddings
4) **UI.py**: Code for running the streamlit-based UI interface for our project 

**IMPORTANT -> Instructions for running the project on your local machine:**
1) Clone this repository: ```git clone https://github.com/ananv21/BookFinder.git```
2) Navigate to the "BookFinder" directory.
3) Install requirements:
```pip install -r requirements.txt```
4) Unzip data.zip and book_index.zip
5) Bring up UI: ```streamlit run UI.py```

## Evaluation

Measures how well BM25 and semantic search find the right book for a forum post
from the What's That Book dev split (1,444 queries, one correct book each).

Setup (same env as the app):

unzip eval_data.zip

Run:

```
python eval_retrieval.py \
  --queries data/whatsthatbook_14441_gold_posts_dev_1444.split_with_val.jsonl \
  --out dev_results.json
```

Options: `--methods bm25 semantic`, `--limit 50` (quick test), `--depth 100`,
`--device cpu` (default; avoids the Apple MPS crash).

Output: `dev_results.json` with Recall@{1,5,10,20,50,100}, MRR@100, nDCG@10 and
Precision@10 per method, plus the gold book's rank for every query.

Metrics: Recall@k, MRR@100 and nDCG@10 are the main ones. Precision@10 and
F-score are not informative here because each query has exactly one relevant
book (Precision@10 is capped at 0.1).

Results (dev, n=1444):

| Metric | BM25 | Semantic |
|---|---|---|
| Recall@10 | 0.096 | 0.204 |
| Recall@100 | 0.222 | 0.397 |
| MRR@100 | 0.058 | 0.116 |
| nDCG@10 | 0.064 | 0.131 |
