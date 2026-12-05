import re
import unicodedata
from collections.abc import Sequence

from langchain_core.documents import Document

TOP_DOCS_FOR_CONFIDENCE = 3
MIN_KEYWORD_LENGTH = 3
CONFIDENCE_WEIGHT_COVERAGE = 0.6
CONFIDENCE_WEIGHT_AVG_MATCH = 0.2
CONFIDENCE_MAX_DOC_BONUS = 0.1
CONFIDENCE_MAX_CONTENT_BONUS = 0.1
CONFIDENCE_DOC_BONUS_DENOMINATOR = 4.0
CONFIDENCE_CONTENT_BONUS_DENOMINATOR = 500.0
MIN_CONFIDENCE_FALLBACK = 0.3

WORD_PATTERN = re.compile(r"\b\w+\b")
STOPWORDS: frozenset[str] = frozenset(
    {
        "como",
        "con",
        "cual",
        "cuando",
        "del",
        "desde",
        "donde",
        "esta",
        "este",
        "esto",
        "las",
        "los",
        "mas",
        "para",
        "pero",
        "por",
        "que",
        "sin",
        "sobre",
        "una",
        "uno",
        "and",
        "for",
        "from",
        "how",
        "that",
        "the",
        "this",
        "what",
        "with",
    }
)


class ConfidenceCalculator:
    """Calculates an answer confidence score (0.0 to 1.0) from retrieved documents."""

    def calculate(self, query: str, documents: Sequence[Document]) -> float:
        """Estimate answer confidence based on keyword coverage and document relevance."""
        if not documents:
            return 0.0

        top_documents = documents[:TOP_DOCS_FOR_CONFIDENCE]
        doc_token_sets: list[set[str]] = []
        total_words = 0

        for document in top_documents:
            tokens = self._tokenize(document.page_content)
            total_words += len(tokens)
            doc_token_sets.append(set(tokens))

        if total_words == 0:
            return 0.0

        query_keywords = self._extract_keywords(query)
        if not query_keywords:
            return MIN_CONFIDENCE_FALLBACK

        matched_keywords: set[str] = set()
        doc_match_ratios: list[float] = []

        for doc_tokens in doc_token_sets:
            overlap = query_keywords & doc_tokens
            matched_keywords.update(overlap)
            doc_match_ratios.append(len(overlap) / len(query_keywords))

        coverage = len(matched_keywords) / len(query_keywords)
        if coverage == 0.0:
            return 0.0

        avg_doc_match = sum(doc_match_ratios) / len(doc_match_ratios)
        doc_bonus = (
            min(len(documents) / CONFIDENCE_DOC_BONUS_DENOMINATOR, 1.0)
            * CONFIDENCE_MAX_DOC_BONUS
            * coverage
        )
        content_bonus = (
            min(total_words / CONFIDENCE_CONTENT_BONUS_DENOMINATOR, 1.0)
            * CONFIDENCE_MAX_CONTENT_BONUS
            * coverage
        )

        confidence = (
            coverage * CONFIDENCE_WEIGHT_COVERAGE
            + avg_doc_match * CONFIDENCE_WEIGHT_AVG_MATCH
            + doc_bonus
            + content_bonus
        )

        return round(min(confidence, 1.0), 2)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase text, strip accents, and return alphanumeric word tokens."""
        normalized = unicodedata.normalize("NFKD", text.lower())

        ascii_like = "".join(
            char
            for char in normalized
            if not unicodedata.combining(char)
        )

        return WORD_PATTERN.findall(ascii_like)

    @classmethod
    def _extract_keywords(cls, text: str) -> set[str]:
        """Extract normalized non-stopword keywords meeting the minimum length."""
        return {
            token
            for token in cls._tokenize(text)
            if len(token) >= MIN_KEYWORD_LENGTH and token not in STOPWORDS
        }
