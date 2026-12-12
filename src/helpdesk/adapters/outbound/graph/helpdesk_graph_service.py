import logging
from operator import add
from typing import Annotated, Any, TypedDict

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from helpdesk.adapters.outbound.vectorstore.vector_rag_service import (
    VectorRAGService,
)
from helpdesk.config import Settings, get_settings

logger = logging.getLogger(__name__)


class HelpdeskState(TypedDict):
    query: str
    category: str  # determines if the answer is automatic or needs to be escalated
    rag_answer: str | None
    confidence: float
    sources: list[str]
    rag_context: str | None
    human_required: bool
    human_answer: str | None
    final_answer: str | None
    history: Annotated[list[str], add]


class HelpdeskGraphService:
    """LangGraph-based service for orchestrating helpdesk ticket resolution."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm: ChatOpenAI | None = None,
        rag: VectorRAGService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or self._create_llm()
        self.rag = rag or VectorRAGService(
            chroma_path=self.settings.chromadb_path,
            settings=self.settings,
        )
        self.graph: Any | None = None

    def process_rag(self, state: HelpdeskState) -> dict[str, Any]:
        """Query the RAG service with the ticket query and return state updates."""
        query = state.get("query", "").strip()
        if not query:
            logger.warning("Skipping RAG search because query is empty")
            return {
                "rag_answer": None,
                "confidence": 0.0,
                "sources": [],
                "history": [
                    "RAG search skipped: empty query",
                ],
            }

        logger.info("Processing RAG search for helpdesk query")
        result = self.rag.search(query)

        return {
            "rag_answer": result.answer,
            "confidence": result.confidence,
            "sources": list(result.sources),
            "rag_context": result.answer,
            "history": [
                "RAG search completed (MultiQueryRetriever)",
                f"Confidence={result.confidence:.2f}",
                f"Sources={len(result.sources)}",
                f"Sufficient context={result.has_sufficient_context}",
            ],
        }

    def _create_llm(self) -> ChatOpenAI:
        """Validate LLM configuration and instantiate the ChatOpenAI client."""
        api_key = self._get_validated_api_key()
        llm_model = self.settings.graph_llm_model.strip()

        if not llm_model:
            raise ValueError("GRAPH_LLM_MODEL must be configured in the environment")

        logger.info(
            f"Creating ChatOpenAI client for helpdesk graph (model={llm_model}, "
            f"temperature={self.settings.graph_llm_temperature})"
        )

        return ChatOpenAI(
            model=llm_model,
            temperature=self.settings.graph_llm_temperature,
            timeout=self.settings.graph_llm_timeout,
            api_key=api_key,
        )

    def _get_validated_api_key(self) -> SecretStr:
        """Ensure OPENAI_API_KEY is configured and non-empty."""
        api_key = self.settings.openai_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError("OPENAI_API_KEY must be configured in the environment")

        return api_key
