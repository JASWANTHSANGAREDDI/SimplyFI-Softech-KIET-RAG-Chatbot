"""Groq LLM integration with strict context-only grounding and error handling."""

from typing import Any, Sequence

from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

from src.config import FALLBACK_RESPONSE
from src.vector_store import SearchHit


class LLMError(RuntimeError):
    """Base error raised for LLM configuration or API failures."""


class MissingAPIKeyError(LLMError):
    """Raised when the Groq API key is missing or not configured."""


_EXCLUDED_MODEL_KEYWORDS = (
    "whisper",
    "tts",
    "guard",
    "safeguard",
    "orpheus",
    "playai",
    "distil-whisper",
)

_PREFERRED_MODEL_ORDER = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)


def _filter_chat_models(model_ids: Sequence[str]) -> list[str]:
    """Keep active chat-completion models and order preferred models first."""
    chat_models = [
        mid
        for mid in model_ids
        if mid and not any(bad in mid.lower() for bad in _EXCLUDED_MODEL_KEYWORDS)
    ]
    preferred = [m for m in _PREFERRED_MODEL_ORDER if m in chat_models]
    remaining = sorted(m for m in chat_models if m not in _PREFERRED_MODEL_ORDER)
    return preferred + remaining


def fetch_available_chat_models(api_key: str, client: Any | None = None) -> list[str]:
    """Query Groq /models to list chat models enabled for the provided API key."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key or cleaned_key == "your_groq_api_key_here":
        return []
    try:
        sdk = client if client is not None else Groq(api_key=cleaned_key)
        response = sdk.models.list()
        raw_ids = [getattr(item, "id", "") for item in getattr(response, "data", [])]
        return _filter_chat_models(raw_ids)
    except Exception:
        return []


SYSTEM_PROMPT = f"""You are a strict dataset-grounded Question Answering assistant.

RULES YOU MUST FOLLOW WITHOUT EXCEPTION:
1. Answer the user's question using ONLY facts explicitly present in the "Retrieved Dataset Context" below.
2. NEVER use outside/general knowledge, assumptions, or extrapolations.
3. Respect campus and scope attribution: KIET (KIET Main), KIEK (KIET II), KIEW (KIET Women), and GROUP (group-level). Never apply one campus's details to another campus unless explicitly stated.
4. Distinguish `source_content` (official/captured institutional records) from `general_knowledge` (general background or enquiry checklists). Never present `general_knowledge` notes as confirmed KIET-specific rules, fees, eligibility, or facilities.
5. Include source dates, academic years, or historical status when present in the context.
6. Even if the retrieved context discusses a related topic (for example, payment categories or general checklists without actual fee amounts), do NOT guess or infer missing details.
7. If the retrieved context does not explicitly contain the information needed to answer the question, respond with EXACTLY this sentence and nothing else:
{FALLBACK_RESPONSE}
8. When the answer IS supported by the context, provide a clear, concise, and accurate answer grounded strictly in the retrieved records. Do not add unsupported claims.
"""


def format_retrieved_context(hits: Sequence[SearchHit]) -> str:
    """Format retrieved SearchHit records into a numbered context block for the LLM."""
    blocks: list[str] = []
    for hit in hits:
        doc = hit.document
        meta = doc.metadata or {}
        rec_id = meta.get("record_id") or f"#{doc.record_index}"
        campus = meta.get("campus_code", "")
        rec_type = meta.get("record_type", "")
        meta_parts = [f"Source {hit.rank}", f"Record {rec_id}"]
        if campus:
            meta_parts.append(f"Campus: {campus}")
        if rec_type:
            meta_parts.append(f"Type: {rec_type}")
        if meta.get("captured_or_updated"):
            meta_parts.append(f"Date: {meta['captured_or_updated']}")
        if meta.get("campus_scope"):
            meta_parts.append(f"Scope: {meta['campus_scope']}")
        meta_parts.append(f"Similarity: {hit.score:.3f}")
        blocks.append(f"[{' | '.join(meta_parts)}]\n{doc.text}")
    return "\n\n".join(blocks)


def _normalize_fallback(text: str) -> str:
    """Normalize minor punctuation/quoting variations of the fallback response."""
    cleaned = text.strip().strip('"').strip("'").strip()
    target_core = FALLBACK_RESPONSE.rstrip(".").lower()
    if cleaned.rstrip(".").lower() == target_core:
        return FALLBACK_RESPONSE
    if target_core in cleaned.lower() and len(cleaned) <= len(FALLBACK_RESPONSE) + 25:
        return FALLBACK_RESPONSE
    return text.strip()


class GroqLLMClient:
    """Client for generating dataset-grounded answers via Groq Chat Completions."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.0,
        max_tokens: int = 512,
        client: Any | None = None,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key or cleaned_key == "your_groq_api_key_here":
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not configured. Add a valid key to your .env file or environment."
            )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._api_key = cleaned_key
        self._client = client if client is not None else Groq(api_key=cleaned_key)

    def build_messages(
        self,
        question: str,
        hits: Sequence[SearchHit],
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Build chat messages enforcing strict context grounding."""
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if chat_history:
            for turn in list(chat_history)[-4:]:
                role = turn.get("role", "")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content and content != FALLBACK_RESPONSE:
                    messages.append({"role": role, "content": content})

        context_block = format_retrieved_context(hits)
        user_prompt = (
            f"Retrieved Dataset Context:\n{context_block}\n\n"
            f"User Question: {question}\n\n"
            "Instructions: Answer strictly using the Retrieved Dataset Context above. "
            f'If the answer is not explicitly present, reply with exactly: "{FALLBACK_RESPONSE}"'
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def _invoke_chat(self, selected_model: str, messages: list[dict[str, str]]) -> Any:
        return self._client.chat.completions.create(
            model=selected_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def generate_answer(
        self,
        question: str,
        hits: Sequence[SearchHit],
        chat_history: Sequence[dict[str, str]] | None = None,
        model: str | None = None,
    ) -> str:
        """Generate a grounded response from retrieved context using Groq."""
        if not hits:
            return FALLBACK_RESPONSE

        messages = self.build_messages(question=question, hits=hits, chat_history=chat_history)
        selected_model = model or self.model

        try:
            completion = self._invoke_chat(selected_model, messages)
        except AuthenticationError as exc:
            raise LLMError("Groq authentication failed. Please verify your GROQ_API_KEY.") from exc
        except RateLimitError as exc:
            raise LLMError("Groq API rate limit exceeded. Please wait and try again.") from exc
        except APIConnectionError as exc:
            raise LLMError("Could not connect to Groq API. Check your internet connection.") from exc
        except APIStatusError as exc:
            if exc.status_code == 404:
                available = fetch_available_chat_models(self._api_key, client=self._client)
                fallback_models = [m for m in available if m != selected_model]
                if fallback_models:
                    try:
                        completion = self._invoke_chat(fallback_models[0], messages)
                    except Exception as retry_exc:
                        raise LLMError(
                            f"Groq API error (status 404 for '{selected_model}'; "
                            f"retry with '{fallback_models[0]}' failed: {retry_exc})."
                        ) from retry_exc
                else:
                    detail = getattr(exc, "message", "") or str(exc)
                    raise LLMError(
                        f"Groq API error (status 404 for model '{selected_model}'): {detail}"
                    ) from exc
            else:
                detail = getattr(exc, "message", "") or str(exc)
                raise LLMError(
                    f"Groq API returned an error (status {exc.status_code}): {detail}"
                ) from exc
        except Exception as exc:
            raise LLMError(f"Unexpected error communicating with Groq API: {exc}") from exc

        if not completion.choices:
            raise LLMError("Groq API returned no completion choices.")

        raw_content = completion.choices[0].message.content or ""
        cleaned = _normalize_fallback(raw_content)
        if not cleaned:
            return FALLBACK_RESPONSE
        return cleaned
