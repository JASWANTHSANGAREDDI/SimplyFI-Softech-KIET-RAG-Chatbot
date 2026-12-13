# RAG-Based Dataset Chatbot — Test & Evaluation Report

## 1. Dataset & Pipeline Configuration

- **Dataset:** `data/kiet_cleaned_dataset.csv` (`542` rows × `14` columns across `57` normalized sections; generated from the raw source CSV via `scripts/prepare_dataset.py`)
- **Record Composition:** `480` `source_content` records (`477` institutional records + `3` `dataset_policy` governance records `META-001`–`META-003` excluded from indexing) and `62` `general_knowledge` records across `KIEW` (`229`), `GROUP` (`166`), `KIEK` (`80`), and `KIET` (`67`)
- **Indexed Searchable Chunks:** `539` chunks (`src/preprocessing.py`)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional L2-normalized vectors)
- **Vector Store & Retrieval:** FAISS `IndexFlatIP` + IDF-weighted hybrid lexical reranking, campus-aware isolation (`KIET`, `KIEK`, `KIEW`), and dataset-vocabulary typo recovery (`TOP_K = 5`, `SIMILARITY_THRESHOLD = 0.45`)
- **LLM:** Groq Chat Completions (`llama-3.1-8b-instant`, `temperature = 0.0`)
- **Fallback Response:** `"I could not find this information in the provided dataset."`

---

## 2. Live End-to-End 12-Question Evaluation Results

Executed via `python scripts/evaluate_rag.py` in **`LIVE_GROQ (llama-3.1-8b-instant)`** mode (`Threshold = 0.45`, `Top-K = 5`):

| Test Case | Type | User Question | Top Score | Expected Result | Actual Live Groq Response | Grounded / Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Factual (GROUP) | What are the three campuses under KIET Group of Institutions? | `1.000` | KIET (Main), KIET II (KIEK), and KIEW (Women's). | Lists KIET – Main Campus & Administration, KIET II – Innovation & Research Hub, and KIEW – Women's Engineering Campus from the About Us page. | **PASS** (Grounded) |
| 2 | Factual (GROUP) | What B.Tech programmes are listed on the KIET Group homepage? | `0.862` | CAI, CSM, CSD, AID, and CSC. | Lists Artificial Intelligence (CAI), AI & Machine Learning (CSM), Data Science (CSD), AI & Data Science (AID), and Cyber Security (CSC) across KIET, KIEK, and KIEW. | **PASS** (Grounded) |
| 3 | Factual (KIEK) | What is the published B.Tech tuition fee for KIET II? | `1.000` | ₹43,000 (Convenor CAT-A) and ₹1,29,000 (Management CAT-B). | Reports ₹43,000 (Convenor Category A) and ₹1,29,000 (Management Category B) and explicitly notes the PDF is undated/historical. | **PASS** (Grounded) |
| 4 | Factual (KIEW) | Are hostel facilities available at KIEW Women's campus? | `0.957` | KIEW Mandatory Disclosure (10.05.2024): Boys/Girls Hostel Not Available. | Cites KIEW Mandatory Disclosure (10 May 2024) confirming both boys' and girls' hostels (and hostel medical facilities) are listed as "Not Available". | **PASS** (Grounded) |
| 5 | Paraphrased (GROUP) | Which companies recruit from KIET Group according to the 2025 placements page? | `0.898` | Hiring partners including Google, Amazon, Microsoft, TCS Digital, etc. | Lists Google, Amazon, Microsoft, Adobe, Oracle, TCS Digital, Infosys, Accenture, Cognizant, Capgemini, Deloitte, IBM, HCL Tech, Tech Mahindra, and Zoho. | **PASS** (Grounded) |
| 6 | Paraphrased (GROUP) | Where is KIET Group of Institutions located and what are its enquiry phone numbers? | `0.831` | Kakinada-Yanam Road, Korangi, AP 533461; +91 98494 95335 / +91 88189 88199. | States Kakinada–Yanam Road, Korangi, East Godavari District, Andhra Pradesh – 533461 and enquiry numbers +91 98494 95335 and +91 88189 88199. | **PASS** (Grounded) |
| 7 | Factual (GROUP) | What student clubs are listed on the KIET clubs page? | `1.000` | Global Coding Club, K-Hub, Toastmaster Club, NCC & NSS. | Lists Global Coding Club, K-Hub, Toastmaster Club, and NCC & NSS from the KIET clubs records. | **PASS** (Grounded) |
| 8 | Paraphrased (GROUP) | What average salary packages did KIET publish from 2021 to 2025? | `0.834` | 2021: ₹4.5 LPA to 2025: ₹12.5 LPA. | Reports 2021 (₹4.5 LPA), 2022 (₹6.2 LPA), 2023 (₹8.5 LPA), 2024 (₹10.5 LPA), and 2025 (₹12.5 LPA), noting calculation method and campus breakdown are unstated. | **PASS** (Grounded) |
| 9 | Factual (GROUP) | Who is the Chairman of KIET Group of Institutions? | `0.880` | Mr. Viswam Srimahavishnu. | States: "The Chairman of KIET Group of Institutions is Mr. Viswam Srimahavishnu." | **PASS** (Grounded) |
| 10 | Out-of-Dataset | What is the weather forecast in Kakinada today? | `0.407` | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | **PASS** (Blocked `< 0.45`) |
| 11 | Out-of-Dataset | Who won the FIFA World Cup in 2022? | `0.192` | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | **PASS** (Blocked `< 0.45`) |
| 12 | Out-of-Dataset | What is the recipe for chocolate cake? | `0.115` | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | **PASS** (Blocked `< 0.45`) |

---

## 3. Summary

- **12/12 test cases passed** end-to-end with live Groq (`llama-3.1-8b-instant`) inference.
- Every in-dataset answer stayed strictly grounded in retrieved source records (including historical-date caveats and missing-methodology disclosures), and all unsupported queries returned the exact required fallback response.
