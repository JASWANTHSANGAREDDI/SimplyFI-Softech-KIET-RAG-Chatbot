"""End-to-end RAG chatbot orchestration combining retrieval and grounded generation."""

from dataclasses import dataclass
import re
from typing import Sequence

from src.config import FALLBACK_RESPONSE
from src.llm import GroqLLMClient
from src.retriever import Retriever
from src.vector_store import SearchHit


_GREETING_PATTERN = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|namaste|greetings)[!.?\s]*$",
    re.I,
)

GREETING_RESPONSE = (
    "Hello! Ask me any question about the loaded dataset "
    "(for example: courses, admissions, fees, placements, hostels, or campus facilities)."
)


@dataclass(frozen=True)
class ChatResponse:
    """Structured chatbot output including answer, source citations, and grounding metadata."""

    question: str
    answer: str
    sources: list[SearchHit]
    all_candidates: list[SearchHit]
    max_score: float
    fallback_triggered: bool
    corrected_query: str | None = None


class RAGChatbot:
    """Orchestrates semantic retrieval and strict context-grounded LLM answering."""

    def __init__(self, retriever: Retriever, llm_client: GroqLLMClient) -> None:
        self.retriever = retriever
        self.llm_client = llm_client

    def ask(
        self,
        question: str,
        chat_history: Sequence[dict[str, str]] | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        model: str | None = None,
    ) -> ChatResponse:
        """Process a user question through retrieval, threshold check, and grounded LLM generation."""
        cleaned = " ".join(str(question).split())
        if _GREETING_PATTERN.match(cleaned):
            return ChatResponse(
                question=cleaned,
                answer=GREETING_RESPONSE,
                sources=[],
                all_candidates=[],
                max_score=1.0,
                fallback_triggered=False,
            )

        retrieval = self.retriever.retrieve(
            query=cleaned,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        # Reject weak/irrelevant queries before invoking the LLM to prevent hallucination
        if not retrieval.has_relevant_context:
            return ChatResponse(
                question=retrieval.query,
                answer=FALLBACK_RESPONSE,
                sources=[],
                all_candidates=retrieval.all_candidates,
                max_score=retrieval.max_score,
                fallback_triggered=True,
            )

        effective_question = retrieval.corrected_query or retrieval.query
        answer = self.llm_client.generate_answer(
            question=effective_question,
            hits=retrieval.hits,
            chat_history=chat_history,
            model=model,
        )
        fallback_triggered = answer.strip() == FALLBACK_RESPONSE

        return ChatResponse(
            question=retrieval.query,
            answer=answer,
            sources=[] if fallback_triggered else retrieval.hits,
            all_candidates=retrieval.all_candidates,
            max_score=retrieval.max_score,
            fallback_triggered=fallback_triggered,
            corrected_query=retrieval.corrected_query,
        )
