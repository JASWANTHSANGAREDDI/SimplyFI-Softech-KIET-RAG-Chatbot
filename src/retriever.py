"""Hybrid semantic + IDF-lexical retrieval with campus awareness and typo recovery."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re

from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore, SearchHit


_CAMPUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("KIEW", re.compile(r"\b(?:kiew|kiet[\s-]*w|kietw)\b|women'?s\s+(?:engineering\s+)?campus", re.I)),
    ("KIEK", re.compile(r"\b(?:kiek|kiet[\s-]*(?:ii|2))\b", re.I)),
    ("KIET", re.compile(r"\b(?:kiet[\s-]+main|main\s+campus)\b", re.I)),
)

_STOPWORDS = frozenset(
    {
        "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
        "does", "did", "done", "have", "has", "had", "will", "would", "could",
        "should", "can", "may", "might", "must", "are", "was", "were", "been",
        "being", "this", "that", "these", "those", "there", "here", "from",
        "with", "about", "into", "your", "their", "they", "them", "some", "any",
        "many", "much", "more", "most", "please", "the", "and", "for", "listed",
    }
)


def _tokenize(text: str) -> list[str]:
    """Normalize punctuation inside acronyms (e.g., B.Tech -> btech) and extract tokens."""
    normalized = text.lower().replace(".", "")
    return re.findall(r"[a-z0-9]{2,}", normalized)


def detect_target_campus(query: str) -> str | None:
    """Detect if the query explicitly targets a single campus (KIET, KIEK, or KIEW)."""
    for campus_code, pattern in _CAMPUS_PATTERNS:
        if pattern.search(query):
            return campus_code
    return None


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of a semantic retrieval query against the vector store."""

    query: str
    hits: list[SearchHit]
    all_candidates: list[SearchHit]
    max_score: float
    threshold: float
    has_relevant_context: bool
    target_campus: str | None = None
    corrected_query: str | None = None


class Retriever:
    """Retrieves top-k documents using dense cosine similarity + IDF-lexical hybrid scoring."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FAISSVectorStore,
        top_k: int = 5,
        similarity_threshold: float = 0.45,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1.0 and 1.0.")

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self._has_structured_meta = any(
            bool(doc.metadata.get("campus_code") or doc.metadata.get("record_type"))
            for doc in self.vector_store.documents
        )
        self._doc_tokens, self._idf = self._build_lexical_index()
        self._vocab_all, self._vocab_counts = self._build_vocabulary()

    def _build_lexical_index(self) -> tuple[list[set[str]], dict[str, float]]:
        """Precompute normalized token sets and IDF weights for hybrid keyword matching."""
        doc_tokens: list[set[str]] = []
        df: Counter[str] = Counter()
        for doc in self.vector_store.documents:
            tokens = set(_tokenize(doc.text))
            doc_tokens.append(tokens)
            df.update(tokens)

        n_docs = max(1, len(self.vector_store.documents))
        idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}
        return doc_tokens, idf

    def _build_vocabulary(self) -> tuple[set[str], dict[str, int]]:
        """Extract exact dataset vocabulary and frequent domain terms for typo recovery."""
        counts: Counter[str] = Counter()
        header_terms: set[str] = set()

        for doc in self.vector_store.documents:
            tokens = set(re.findall(r"[a-zA-Z]{3,}", doc.text.lower()))
            counts.update(tokens)
            meta = doc.metadata or {}
            for key in ("campus_code", "section", "subsection"):
                val = str(meta.get(key, "")).lower()
                header_terms.update(re.findall(r"[a-zA-Z]{3,}", val))

        vocab_all = set(counts.keys())
        vocab_counts = {
            word: int(cnt)
            for word, cnt in counts.items()
            if (cnt >= 3 or word in header_terms) and len(word) >= 4 and word not in _STOPWORDS
        }
        return vocab_all, vocab_counts

    def _best_domain_match(self, token: str) -> str | None:
        """Find best symmetric fuzzy match in domain vocabulary, tie-broken by frequency."""
        best_word: str | None = None
        best_rank: tuple[float, int] = (0.0, 0)

        for candidate, freq in self._vocab_counts.items():
            if abs(len(candidate) - len(token)) > 2:
                continue
            sim = max(
                SequenceMatcher(None, token, candidate).ratio(),
                SequenceMatcher(None, candidate, token).ratio(),
            )
            if sim >= 0.75:
                rank = (round(sim, 3), freq)
                if rank > best_rank:
                    best_rank = rank
                    best_word = candidate
        return best_word

    def _correct_typos(self, query: str) -> str | None:
        """Correct misspelled query words against frequent dataset domain terms."""
        if not self._vocab_counts:
            return None

        changed = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal changed
            word = match.group(0)
            lower = word.lower()
            if len(lower) < 4 or lower in _STOPWORDS or lower in self._vocab_all:
                return word
            best = self._best_domain_match(lower)
            if best:
                changed = True
                return best
            return word

        corrected = re.sub(r"[A-Za-z]+", _replace, query)
        return corrected if changed and corrected.lower() != query.lower() else None

    def _lexical_bonus(self, query_terms: list[str], doc_idx: int) -> tuple[float, bool]:
        """Compute IDF-weighted rare-term overlap so generic corpus terms don't outrank exact answers."""
        if not query_terms or doc_idx >= len(self._doc_tokens):
            return 0.0, False

        doc_terms = self._doc_tokens[doc_idx]
        total_idf = 0.0
        matched_idf = 0.0
        has_rare_match = False

        for term in query_terms:
            weight = self._idf.get(term, 4.5)
            # Down-weight ultra-common corpus terms (e.g., kiet, group, college)
            effective_weight = weight if weight >= 2.5 else 0.15 * weight
            total_idf += effective_weight
            if term in doc_terms:
                matched_idf += effective_weight
                if weight >= 3.2:
                    has_rare_match = True

        if total_idf <= 0.0:
            return 0.0, False
        ratio = matched_idf / total_idf
        return ratio, has_rare_match

    def _run_search(
        self,
        query_text: str,
        effective_k: int,
        effective_threshold: float,
    ) -> tuple[list[SearchHit], list[SearchHit], str | None]:
        """Run hybrid dense + IDF-lexical search with campus isolation and source prioritization."""
        target_campus = detect_target_campus(query_text)
        has_structured_meta = self._has_structured_meta

        query_embedding = self.embedding_model.embed_query(query_text)
        total_docs = self.vector_store.size
        if total_docs == 0:
            return [], [], target_campus

        # Search full index when compact (<= 5000 docs) so rare-keyword matches are never missed
        search_k = total_docs if total_docs <= 5000 else min(max(effective_k * 12, 60), total_docs)
        raw_hits = self.vector_store.search(query_embedding, top_k=search_k)

        query_terms = [t for t in _tokenize(query_text) if t not in _STOPWORDS and len(t) >= 3]
        doc_index_map = {doc.doc_id: idx for idx, doc in enumerate(self.vector_store.documents)}

        scored_hits: list[tuple[SearchHit, float]] = []
        for hit in raw_hits:
            idx = doc_index_map.get(hit.document.doc_id, -1)
            lex_ratio, has_rare_match = self._lexical_bonus(query_terms, idx)
            # Combine dense score with bounded rare-term lexical boost
            hybrid_score = hit.score + (0.35 * lex_ratio)
            passes = hit.score >= effective_threshold or (
                has_rare_match and lex_ratio >= 0.35 and hit.score >= 0.32 and hybrid_score >= effective_threshold
            )
            if passes:
                scored_hits.append((hit, hybrid_score))

        if target_campus and has_structured_meta:
            campus_hits = [
                item for item in scored_hits if item[0].document.metadata.get("campus_code") == target_campus
            ]
            group_hits = [
                item for item in scored_hits if item[0].document.metadata.get("campus_code") == "GROUP"
            ]
            selected_pool = campus_hits + group_hits
        else:
            selected_pool = scored_hits

        if selected_pool:
            def _rank_key(item: tuple[SearchHit, float]) -> tuple[int, int, float]:
                hit, hybrid_score = item
                meta = hit.document.metadata
                is_gk = (
                    1
                    if has_structured_meta and meta.get("record_type", "source_content") == "general_knowledge"
                    else 0
                )
                campus = meta.get("campus_code", "")
                if target_campus:
                    campus_priority = 0 if campus == target_campus else 1
                    adjusted = hybrid_score
                else:
                    campus_priority = 0
                    adjusted = hybrid_score + (0.04 if campus == "GROUP" else 0.0)
                return (is_gk, campus_priority, -adjusted)

            selected_pool = sorted(selected_pool, key=_rank_key)

        selected_hits = [
            SearchHit(document=hit.document, score=min(1.0, max(hit.score, hybrid_score)), rank=idx)
            for idx, (hit, hybrid_score) in enumerate(selected_pool[:effective_k], start=1)
        ]
        return selected_hits, raw_hits[:effective_k], target_campus

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Embed the query, run hybrid search, and recover from minor typos."""
        cleaned_query = " ".join(str(query).split())
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        effective_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            similarity_threshold if similarity_threshold is not None else self.similarity_threshold
        )

        selected_hits, candidates, target_campus = self._run_search(
            cleaned_query, effective_k, effective_threshold
        )
        corrected_query: str | None = None

        candidate_fix = self._correct_typos(cleaned_query)
        if candidate_fix:
            fix_threshold = effective_threshold if selected_hits else max(effective_threshold, 0.50)
            fix_hits, fix_candidates, fix_campus = self._run_search(
                candidate_fix, effective_k, fix_threshold
            )
            if fix_hits and (not selected_hits or fix_hits[0].score > selected_hits[0].score):
                selected_hits = fix_hits
                candidates = fix_candidates
                target_campus = fix_campus
                corrected_query = candidate_fix

        max_score = selected_hits[0].score if selected_hits else (candidates[0].score if candidates else 0.0)

        return RetrievalResult(
            query=cleaned_query,
            hits=selected_hits,
            all_candidates=candidates,
            max_score=max_score,
            threshold=effective_threshold,
            has_relevant_context=len(selected_hits) > 0,
            target_campus=target_campus,
            corrected_query=corrected_query,
        )
