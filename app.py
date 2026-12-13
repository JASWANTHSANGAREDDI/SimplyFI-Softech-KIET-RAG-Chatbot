"""Streamlit Chat UI for the RAG-Based Dataset Chatbot."""

import io
from pathlib import Path
from typing import Any

import streamlit as st

from src.chatbot import GREETING_RESPONSE, RAGChatbot
from src.config import FALLBACK_RESPONSE, load_settings
from src.data_loader import DatasetLoadResult, load_dataset
from src.embeddings import EmbeddingModel
from src.llm import GroqLLMClient, LLMError, MissingAPIKeyError
from src.preprocessing import Document, prepare_documents
from src.retriever import Retriever
from src.vector_store import FAISSVectorStore


st.set_page_config(
    page_title="RAG Dataset Chatbot",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def get_embedding_model(model_name: str) -> EmbeddingModel:
    """Load and cache the Sentence Transformer model across reruns."""
    return EmbeddingModel(model_name=model_name)


@st.cache_resource(show_spinner="Indexing dataset into FAISS vector store...")
def build_knowledge_base(
    dataset_bytes: bytes,
    filename: str,
    embedding_model_name: str,
    max_chunk_chars: int,
    chunk_overlap_chars: int,
    default_top_k: int,
    default_threshold: float,
) -> tuple[DatasetLoadResult, list[Document], Retriever]:
    """Load, clean, chunk, embed, index, and cache the Retriever once per dataset."""
    load_result = load_dataset(io.BytesIO(dataset_bytes), filename=filename)
    documents = prepare_documents(
        load_result.df,
        source_file=filename,
        max_chars=max_chunk_chars,
        overlap_chars=chunk_overlap_chars,
    )
    embedder = get_embedding_model(embedding_model_name)
    embeddings = embedder.embed_documents([doc.text for doc in documents])
    vector_store = FAISSVectorStore(dimension=embedder.dimension)
    vector_store.add_documents(documents, embeddings)
    retriever = Retriever(
        embedding_model=embedder,
        vector_store=vector_store,
        top_k=default_top_k,
        similarity_threshold=default_threshold,
    )
    return load_result, documents, retriever


def _render_sources(
    sources: list[dict[str, Any]],
    max_score: float,
    fallback_triggered: bool,
    corrected_query: str | None = None,
) -> None:
    """Render retrieved source records and similarity scores beneath an assistant message."""
    if corrected_query:
        st.caption(f"Interpreted query as: *{corrected_query}*")

    if fallback_triggered:
        st.caption(
            f"Grounding guard: no sufficiently supported answer in dataset "
            f"(top similarity score: {max_score:.3f})."
        )
        return

    if not sources:
        return

    citations = []
    for src in sources:
        meta = src.get("metadata") or {}
        rec_id = meta.get("record_id") or f"#{src['record_index']}"
        campus = meta.get("campus_code", "")
        citations.append(
            f"{rec_id} ({campus}, {src['score']:.2f})" if campus else f"{rec_id} ({src['score']:.2f})"
        )
    st.caption(f"Source Citations: {', '.join(citations)}")

    with st.expander(f"Retrieved Source Records ({len(sources)}) | Top Score: {max_score:.3f}"):
        for src in sources:
            meta = src.get("metadata") or {}
            rec_id = meta.get("record_id") or f"#{src['record_index']}"
            campus = meta.get("campus_code", "")
            section = meta.get("section", "")
            url = meta.get("source_url", "")
            header = f"**Source {src['rank']}** — Record `{rec_id}`"
            if campus:
                header += f" | Campus: `{campus}`"
            if section:
                header += f" | Section: `{section}`"
            header += f" | Similarity: `{src['score']:.3f}`"
            st.markdown(header)
            if url:
                st.caption(f"Source URL: {url}")
            st.code(src["text"], language="text")


def main() -> None:
    settings = load_settings()

    st.title("RAG-Based Dataset Chatbot")
    st.markdown(
        "Ask questions grounded strictly in the loaded dataset. "
        "Powered by **Sentence Transformers**, **FAISS**, and **Groq LLM**."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    default_path = Path(settings.default_dataset_path)
    if not default_path.exists():
        st.error(f"Dataset not found at `{default_path}`.")
        return

    try:
        dataset_bytes = default_path.read_bytes()
        load_result, documents, retriever = build_knowledge_base(
            dataset_bytes=dataset_bytes,
            filename=default_path.name,
            embedding_model_name=settings.embedding_model,
            max_chunk_chars=settings.max_chunk_chars,
            chunk_overlap_chars=settings.chunk_overlap_chars,
            default_top_k=settings.top_k,
            default_threshold=settings.similarity_threshold,
        )
    except Exception as exc:
        st.error(f"Failed to load and index dataset: {exc}")
        return

    with st.sidebar:
        st.header("Dataset & Status")
        stats = load_result.stats
        st.markdown(
            f"- **Dataset:** `{stats.source_name}`\n"
            f"- **Records:** `{stats.cleaned_rows}`\n"
            f"- **Indexed Chunks:** `{len(documents)}`"
        )

        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            st.warning("`GROQ_API_KEY` is not set in `.env`. Add your key to `.env` to chat.")

        with st.expander("Preview Dataset"):
            st.dataframe(load_result.df, width="stretch", height=220)

        st.subheader("Sample Questions")
        st.markdown(
            "- *What are the three campuses under KIET Group of Institutions?*\n"
            "- *What courses are offered at KIET Main campus?*\n"
            "- *What is the published B.Tech tuition fee for KIET II?*\n"
            "- *What is the weather forecast in Kakinada today?*"
        )

        if st.button("Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    # Display conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(
                    sources=message.get("sources", []),
                    max_score=message.get("max_score", 0.0),
                    fallback_triggered=message.get("fallback_triggered", False),
                    corrected_query=message.get("corrected_query"),
                )

    # Chat input
    user_question = st.chat_input("Ask a question about the dataset...")
    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant records and generating grounded answer..."):
                try:
                    llm_client = GroqLLMClient(
                        api_key=settings.groq_api_key,
                        model=settings.groq_model,
                    )
                    chatbot = RAGChatbot(retriever=retriever, llm_client=llm_client)

                    history_for_llm = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                        if not m.get("fallback_triggered")
                        and m.get("content") not in (FALLBACK_RESPONSE, GREETING_RESPONSE)
                    ]
                    response = chatbot.ask(
                        question=user_question,
                        chat_history=history_for_llm,
                        top_k=settings.top_k,
                        similarity_threshold=settings.similarity_threshold,
                        model=settings.groq_model,
                    )

                    serialized_sources = [
                        {
                            "rank": hit.rank,
                            "record_index": hit.document.record_index,
                            "score": hit.score,
                            "text": hit.document.text,
                            "metadata": hit.document.metadata,
                        }
                        for hit in response.sources
                    ]

                    st.markdown(response.answer)
                    _render_sources(
                        sources=serialized_sources,
                        max_score=response.max_score,
                        fallback_triggered=response.fallback_triggered,
                        corrected_query=response.corrected_query,
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": serialized_sources,
                            "max_score": response.max_score,
                            "fallback_triggered": response.fallback_triggered,
                            "corrected_query": response.corrected_query,
                        }
                    )
                except (MissingAPIKeyError, LLMError) as exc:
                    st.session_state.messages.pop()
                    st.error(f"Configuration / LLM Error: {exc}")
                except Exception as exc:
                    st.session_state.messages.pop()
                    st.error(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()
