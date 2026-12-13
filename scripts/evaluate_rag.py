"""Evaluation script running 12 test cases across retrieval and (optionally) Groq LLM generation."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chatbot import RAGChatbot
from src.config import FALLBACK_RESPONSE, load_settings
from src.data_loader import load_dataset
from src.embeddings import EmbeddingModel
from src.llm import GroqLLMClient, MissingAPIKeyError
from src.preprocessing import prepare_documents
from src.retriever import Retriever
from src.vector_store import FAISSVectorStore


TEST_CASES = [
    {
        "id": 1,
        "category": "Factual (GROUP)",
        "question": "What are the three campuses under KIET Group of Institutions?",
        "expected": "KIET (Main Campus & Administration), KIET II / KIEK (Innovation & Research Hub), and KIEW (Women's Engineering Campus).",
        "expect_fallback": False,
    },
    {
        "id": 2,
        "category": "Factual (GROUP)",
        "question": "What B.Tech programmes are listed on the KIET Group homepage?",
        "expected": "Artificial Intelligence (CAI), AI & Machine Learning (CSM), Data Science (CSD), AI & Data Science (AID), and Cyber Security (CSC).",
        "expect_fallback": False,
    },
    {
        "id": 3,
        "category": "Factual (KIEK)",
        "question": "What is the published B.Tech tuition fee for KIET II?",
        "expected": "Rs. 43,000 under Convenor (CAT-A) and Rs. 1,29,000 under Management (CAT-B) from the older published fee PDF.",
        "expect_fallback": False,
    },
    {
        "id": 4,
        "category": "Factual (KIEW)",
        "question": "Are hostel facilities available at KIEW Women's campus?",
        "expected": "KIEW Mandatory Disclosure (updated 10.05.2024) lists Boys Hostel: Not Available and Girls Hostel: Not Available.",
        "expect_fallback": False,
    },
    {
        "id": 5,
        "category": "Paraphrased (GROUP)",
        "question": "Which companies recruit from KIET Group according to the 2025 placements page?",
        "expected": "Lists hiring partners such as Google, Amazon, Microsoft, Adobe, Oracle, TCS Digital, Infosys, Accenture, etc.",
        "expect_fallback": False,
    },
    {
        "id": 6,
        "category": "Paraphrased (GROUP)",
        "question": "Where is KIET Group of Institutions located and what are its enquiry phone numbers?",
        "expected": "Kakinada-Yanam Road, Korangi, East Godavari District, Andhra Pradesh - 533461; +91 98494 95335 and +91 88189 88199.",
        "expect_fallback": False,
    },
    {
        "id": 7,
        "category": "Factual (GROUP)",
        "question": "What student clubs are listed on the KIET clubs page?",
        "expected": "Global Coding Club, K-Hub (supervised by IIIT Hyderabad), Toastmaster Club, and NCC & NSS.",
        "expect_fallback": False,
    },
    {
        "id": 8,
        "category": "Paraphrased (GROUP)",
        "question": "What average salary packages did KIET publish from 2021 to 2025?",
        "expected": "2021: 4.5 LPA; 2022: 6.2 LPA; 2023: 8.5 LPA; 2024: 10.5 LPA; 2025: 12.5 LPA.",
        "expect_fallback": False,
    },
    {
        "id": 9,
        "category": "Factual (GROUP)",
        "question": "Who is the Chairman of KIET Group of Institutions?",
        "expected": "Mr. Viswam Srimahavishnu.",
        "expect_fallback": False,
    },
    {
        "id": 10,
        "category": "Out-of-Dataset",
        "question": "What is the weather forecast in Kakinada today?",
        "expected": FALLBACK_RESPONSE,
        "expect_fallback": True,
    },
    {
        "id": 11,
        "category": "Out-of-Dataset",
        "question": "Who won the FIFA World Cup in 2022?",
        "expected": FALLBACK_RESPONSE,
        "expect_fallback": True,
    },
    {
        "id": 12,
        "category": "Out-of-Dataset",
        "question": "What is the recipe for chocolate cake?",
        "expected": FALLBACK_RESPONSE,
        "expect_fallback": True,
    },
]


def main() -> None:
    settings = load_settings()
    load_res = load_dataset(settings.default_dataset_path)
    docs = prepare_documents(
        load_res.df,
        source_file=settings.default_dataset_path.name,
        max_chars=settings.max_chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )

    embedder = EmbeddingModel(settings.embedding_model)
    vectors = embedder.embed_documents([d.text for d in docs])
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add_documents(docs, vectors)
    retriever = Retriever(
        embedding_model=embedder,
        vector_store=store,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )

    llm_client = None
    try:
        llm_client = GroqLLMClient(api_key=settings.groq_api_key, model=settings.groq_model)
        mode = f"LIVE_GROQ ({settings.groq_model})"
    except MissingAPIKeyError:
        mode = "RETRIEVAL_ONLY (GROQ_API_KEY not configured)"

    print(f"Evaluation Mode: {mode}")
    print(
        f"Dataset: {load_res.stats.source_name} "
        f"({load_res.stats.cleaned_rows} rows -> {len(docs)} searchable chunks)"
    )
    print(f"Threshold: {settings.similarity_threshold} | Top-K: {settings.top_k}\n")

    chatbot = RAGChatbot(retriever=retriever, llm_client=llm_client) if llm_client else None

    for case in TEST_CASES:
        retrieval = retriever.retrieve(case["question"])
        top_hit = (
            retrieval.hits[0]
            if retrieval.hits
            else (retrieval.all_candidates[0] if retrieval.all_candidates else None)
        )
        top_rec_id = (
            top_hit.document.metadata.get("record_id", f"#{top_hit.document.record_index}")
            if top_hit
            else "NONE"
        )
        top_text = top_hit.document.text if top_hit else ""

        if chatbot is not None:
            resp = chatbot.ask(case["question"])
            actual = resp.answer
            passed = resp.fallback_triggered == case["expect_fallback"]
        else:
            actual = (
                FALLBACK_RESPONSE
                if not retrieval.has_relevant_context
                else f"[Retrieved {top_rec_id}] {top_text[:180].replace(chr(10), ' ')}..."
            )
            passed = (not retrieval.has_relevant_context) == case["expect_fallback"]

        status = "PASS" if passed else "FAIL"
        print(
            f"[{case['id']:02d}] {status} | {case['category']} | "
            f"max_score={retrieval.max_score:.3f} | top_rec={top_rec_id} | "
            f"Q: {case['question']} -> {actual}"
        )


if __name__ == "__main__":
    main()
