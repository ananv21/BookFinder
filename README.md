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
5) Bring up UI: ```streamlit run UI.py```. Choose BM25 or Semantic search in the UI. The first Semantic search builds the FAISS index (~30 seconds) and saves it to faiss_index/, then later searches are fast.
