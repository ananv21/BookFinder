# CS 410 Final Project: BookFinder
This repository contains the source code for **BookFinder**, our final project for CS 410, Fall 2026. This is a software that allows you to input the description of a book you don't recall the name of, and outputs a list of book candidates that fit that description.

## Files
### Data files:
1) **src_data.zip**: Contains **whatsthatbook_14441_gold_books.jsonl**, the raw book dataset from the "What's that Book?" Hugging Face repository. There are 14441 records totally; each corresponds to a unique book (with fields like title, author, description, etc.)
2) **processed_corpus.zip**: Cleaned and processed book dataset for indexing use
3) **book_index.zip**: BM25-index over books in the "What's that Book?" dataset

### Code files:
1) **preprocess_and_index.py**: Contains functionalities for preprocessing and indexing the "What's that Book" gold books dataset
2) **bm25_retrieval.py**: Functions for implementing BM25-based retrieval over the book index
3) **semantic_retrieval.py**: Functions for implementing semantic retrieval over books via FAISS embeddings
4) **UI.py**: Code for running the streamlit-based UI interface for our project

### Evaluation files:
1) **eval_retrieval.py**: Functions for evaluating our retrieval methods
2) **dev_results.json**: Contains the results that are reported below in the 'Evaluation' section
3) **eval_data.zip**: Data used for evaluation

Required packages are in **requirements.txt**.

## Local Setup
You can run our software locally via your IDE terminal (VSCode, Cursor, etc.) using the following steps:
1) Clone this repository: ```git clone https://github.com/ananv21/BookFinder.git```
2) Navigate to the "BookFinder" directory.
3) Install requirements:
```pip install -r requirements.txt```
4) Unzip src_data.zip and book_index.zip
5) Bring up UI: ```streamlit run UI.py```

## Using the Software
If your local setup is successful, you should see a window that looks like this on your browser:
<img width="891" height="580" alt="Screenshot 2026-12-07 at 7 26 47 PM" src="https://github.com/user-attachments/assets/b59fdc3d-af9f-42a5-9b6d-d155054e7b7b" />
1) Enter a description of the book you're looking for in the text box below 'Book description'
2) The slider allows you to control the number of results you want to see (minimum 1; maximum 20).
3) Choose the search method you want to use (BM25 or Semantic Search). **Note: The first-time use of the 'Semantic' search option builds the FAISS index (~30 seconds) and saves it to faiss_index/. Subsequent searches are much faster.**
4) Click on the 'Search' button; the names, authors, and descriptions of the books that match the description you provided will be displayed below, in decreasing order of BM25/semantic search retrieval score.
<img width="589" height="671" alt="Screenshot 2026-12-07 at 7 29 48 PM" src="https://github.com/user-attachments/assets/3d9e5f58-151b-4570-9de2-82c75d44bbfc" />

## Implementation
The implementation of our software is as follows:
### 1. Data
Our software uses the ‘What’s that Book’ dataset to create its searchable index. This dataset contains 14,441 query-book pairs collected from Goodreads - each query corresponds to a unique book. More information about this data can be found here: https://huggingface.co/datasets/nlpkevinl/whatsthatbook
### 2. Retrieval methods
We have implemented 2 different retrieval methods to identify the book candidates most relevant to the description input by a user:
#### a) BM25-based search
The Pyserini library was used to build a BM25 index over the processed 'What's that Book' data, and BM25-based retrieval functionalities were implemented to identify relevant candidates from this index based on the user's input.
#### b) Semantic search
For each book, a short text was built from its title, author, genres, + cleaned description; it was then embedded using multi-qa-MiniLM-L6-cos-v1 sentence-transformers model. The embeddings are stored in a FAISS index (cosine similarity) saved to faiss_index/. At search time, the user's description is embedded with the same model and the closest books are returned. The index is built automatically the first time semantic search is run.
### 3. User interface
The UI was built with Streamlit (UI.py). The book data + BM25 index are loaded once when the app starts; they're cached, so later searches are fast. The user types a book description, picks a search method (BM25 or Semantic) + chooses the number of results (1-20). On Search, the chosen method runs; the books are shown in ranked order with title, author, score + a dropdown for the description. The semantic model + FAISS index only load the first time Semantic is used; they're cached after that.

### 4. Evaluation
Measures how well BM25 and semantic search find the right book for a forum post
from the What's That Book dev split (1,444 queries, one correct book each).

Setup (same env as the app):

unzip data/eval_data.zip

Run:

```
python eval_retrieval.py \
  --queries src_data/whatsthatbook_14441_gold_posts_dev_1444.split_with_val.jsonl \
  --out dev_results.json
```

Options: `--methods bm25 semantic`, `--limit 50` (quick test), `--depth 100`,
`--device cpu` (default; avoids the Apple MPS crash).

Output: `dev_results.json` with Recall@{1,5,10,20,50,100}, MRR@100, nDCG@10 and
Precision@10 per method, plus the gold book's rank for every query.

Metrics: Recall@k, MRR@100 and nDCG@10 are the main ones. Precision@10 and
F-score are not informative here because each query has exactly one relevant
book (Precision@10 is capped at 0.1).

## Evaluation Results

Evaluated on the What's That Book dev split (1,444 queries, one correct book each, 14,441 books).

| Metric | BM25 | Semantic |
|---|---|---|
| Recall@1 | 0.040 | 0.073 |
| Recall@10 | 0.096 | 0.204 |
| Recall@100 | 0.222 | 0.397 |
| MRR@100 | 0.058 | 0.116 |
| nDCG@10 | 0.064 | 0.131 |

**Key findings**
- Semantic search (MiniLM + FAISS) roughly doubles BM25 on every metric
  (Recall@10: 0.204 vs 0.096; MRR@100: 0.116 vs 0.058). Queries are vague,
  from-memory descriptions that share few words with book blurbs, so meaning-based
  matching beats keyword matching.
- This is a hard task with 14,441 candidates and one correct book per query.
  Semantic search ranks the right book in the top 10 about 300x more often than
  random guessing (20.4% vs 0.07%).
- The methods are complementary: BM25 finds 104 books that semantic search misses.
  The union of both methods' hits covers up to about 47% Recall@100 (vs 40% for
  semantic alone), an upper bound that motivates a hybrid approach.
- Recall@1 (7%) is far below Recall@100 (40%), so re-ranking could move more of
  the books already found in the top 100 toward the top of the list.
- Precision@10 and F-score are not used for comparison because each query has one
  correct book (Precision@10 is capped at 0.1).

**Limitations / next steps:** results are on the dev split with untuned baselines.
Next steps are hybrid fusion, a stronger embedding model, query cleaning, and
cross-encoder re-ranking, with final numbers reported on the test split.

 Raw results: `dev_results.json`.
