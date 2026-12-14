# RAG-Based Dataset Chatbot

A modular **Retrieval-Augmented Generation (RAG)** chatbot built with **Python, Pandas, Sentence Transformers, FAISS, Groq API, and Streamlit**. It loads, cleans, indexes, and answers questions strictly from a supplied CSV or JSON dataset (configured by default for `data/kiet_cleaned_dataset.csv`)—refusing unsupported or out-of-dataset questions with:

> `I could not find this information in the provided dataset.`

---

## Features

- **CSV & JSON Dataset Loading & Cleaning (`src/data_loader.py`):** Loads and cleans `.csv` and `.json` datasets via Pandas (`utf-8-sig`/`latin-1` fallback, whitespace normalization, missing/null handling, and deduplication).
- **Schema-Aware Document Preparation (`src/preprocessing.py`):**
  - Supports both FAQ (`Question`/`Answer`) datasets and rich structured source datasets (`record_id`, `campus_code`, `section`, `subsection`, `source_title`, `content`).
  - Excludes `dataset_policy` governance meta-rows (`META-001`–`META-003`) from the vector index so they cannot hijack factual retrieval, while enforcing their campus-attribution and missing-data rules in the LLM prompt.
- **Semantic Embeddings & FAISS Index (`src/embeddings.py`, `src/vector_store.py`):** Generates L2-normalized embeddings with `all-MiniLM-L6-v2` and stores them in a cosine-similarity `FAISS IndexFlatIP` index (with disk `save`/`load` persistence).
- **Hybrid Campus-Aware & Grounded Retrieval (`src/retriever.py`, `src/llm.py`):**
  1. **Hybrid Retrieval, Campus Isolation & Typo Recovery (`0.45`, `Top-K = 5`):** Combines FAISS cosine similarity with IDF-weighted rare-term matching, isolates campus-specific queries (`KIET` Main, `KIEK`, `KIEW`), recovers minor typos against dataset vocabulary, and rejects weak/unrelated queries before calling the LLM.
  2. **Strict Grounding Prompt (`src/llm.py`):** Instructs Groq LLM (`temperature=0.0`) to respect campus attribution, distinguish `source_content` from `general_knowledge` checklists, cite source dates/historical status, and return the exact fallback sentence when answers are unavailable.
- **Interactive Streamlit Chat UI (`app.py`):** Clean chat interface driven by `.env` configuration that maintains conversation history, displays inline source citations and retrieved source records (`record_id`, `campus_code`, `section`, `source_url`, similarity scores), and includes a dataset preview and clear-chat option.

---

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Data Processing | Pandas |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS (`faiss-cpu`, `IndexFlatIP`) |
| LLM | Groq API (`llama-3.1-8b-instant` / `llama-3.3-70b-versatile`) |
| Frontend UI | Streamlit |

---

## Project Structure

```text
simplyfi-rag-dataset-chatbot/
├── data/
│   └── kiet_cleaned_dataset.csv # Cleaned & standardized KIET dataset (542 rows)
├── scripts/
│   ├── prepare_dataset.py       # Dataset cleaning & standardization utility
│   └── evaluate_rag.py          # 12-case RAG evaluation runner
├── src/
│   ├── __init__.py
│   ├── config.py                # Environment & RAG settings
│   ├── data_loader.py           # CSV/JSON loading & cleaning
│   ├── preprocessing.py         # Record formatting & text chunking
│   ├── embeddings.py            # SentenceTransformer wrapper
│   ├── vector_store.py          # FAISS index & save/load persistence
│   ├── retriever.py             # Top-K, campus-aware & threshold retriever
│   ├── llm.py                   # Groq LLM client & strict grounding prompt
│   └── chatbot.py               # End-to-end RAG orchestration
├── app.py                       # Streamlit chat application
├── requirements.txt
├── .env.example
├── .gitignore
├── test_report.md
└── README.md
```

---

## Installation & Setup

1. **Navigate to the project directory and create a virtual environment:**

   ```powershell
   cd simplyfi-rag-dataset-chatbot
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**

   Copy `.env.example` to `.env` and add your Groq API key (never commit `.env`):

   ```powershell
   copy .env.example .env
   ```

   Edit `.env`:

   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL=llama-3.1-8b-instant
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   TOP_K=5
   SIMILARITY_THRESHOLD=0.45
   ```

---

## Running the Application

Start the Streamlit app:

```powershell
streamlit run app.py
```

---

## Running the 12-Case Evaluation

```powershell
python scripts/evaluate_rag.py
```

---

## Sample Questions & Expected Behavior

| Type | Sample Question | Expected Behavior |
| --- | --- | --- |
| Factual (GROUP) | `What are the three campuses under KIET Group of Institutions?` | Lists KIET (Main), KIET II (KIEK), and KIEW (Women's Engineering Campus). |
| Factual (KIEK) | `What is the published B.Tech tuition fee for KIET II?` | Cites Rs. 43,000 (Convenor CAT-A) / Rs. 1,29,000 (Management CAT-B) from the historical fee PDF. |
| Factual (KIEW) | `Are hostel facilities available at KIEW Women's campus?` | Cites KIEW Mandatory Disclosure (10.05.2024): Boys Hostel and Girls Hostel listed as Not Available. |
| Unsupported | `What is the weather forecast in Kakinada today?` | Returns `"I could not find this information in the provided dataset."` |
