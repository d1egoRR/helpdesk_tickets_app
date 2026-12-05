import logging
from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from helpdesk.adapters.outbound.vectorstore.confidence_calculator import ConfidenceCalculator
from helpdesk.adapters.outbound.vectorstore.prompts import (
    VECTOR_RAG_MULTIQUERY_PROMPT,
    VECTOR_RAG_PROMPT,
)
from helpdesk.adapters.outbound.vectorstore.schemas import RAGLLMResponse, RAGSearchResult
from helpdesk.config import Settings, get_settings

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)

MSG_RAG_UNAVAILABLE = "RAG system is not available. Please check the configuration."
MSG_NO_RELEVANT_INFO = "No relevant information was found in the knowledge base."
MSG_NO_USEFUL_CONTENT = "Documents were found but contained no usable content."
MSG_INTERNAL_SEARCH_ERROR = "An internal error occurred while processing the search."


class VectorRAGService:
    """Service for loading ChromaDB, retrieving documents, and generating RAG answers."""

    def __init__(
        self,
        chroma_path: Path | str | None = None,
        *,
        settings: Settings | None = None,
        confidence_calculator: ConfidenceCalculator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.chroma_path = (
            Path(chroma_path) if chroma_path is not None else self.settings.chromadb_path
        )
        self.collection_name = self.settings.chroma_collection_name
        self.confidence_calculator = confidence_calculator or ConfidenceCalculator()
        self.embeddings = self._create_embeddings()
        self.llm = self._create_llm()
        self.vectorstore = self._load_vectorstore()
        self.retriever = self._create_retriever()

    def search(self, query: str) -> RAGSearchResult:
        """Search the knowledge base with MultiQueryRetriever and generate a structured answer."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty")

        if self.retriever is None:
            logger.warning("RAG retriever is not initialized")
            return self._empty_result(MSG_RAG_UNAVAILABLE)

        try:
            documents = self.retriever.invoke(cleaned_query)
            if not documents:
                return self._empty_result(MSG_NO_RELEVANT_INFO)

            context, sources, used_documents = self._extract_context_and_sources(documents)
            if not context:
                return self._empty_result(MSG_NO_USEFUL_CONTENT)

            llm_response = self._generate_response(cleaned_query, context)
            confidence = (
                self.confidence_calculator.calculate(cleaned_query, used_documents)
                if llm_response.has_sufficient_context
                else 0.0
            )

            return RAGSearchResult(
                answer=llm_response.answer,
                has_sufficient_context=llm_response.has_sufficient_context,
                confidence=confidence,
                sources=sources,
            )
        except Exception:
            logger.exception("Error during RAG search")
            return self._empty_result(MSG_INTERNAL_SEARCH_ERROR)

    def _create_embeddings(self) -> OpenAIEmbeddings:
        """Validate embedding configuration and instantiate the OpenAIEmbeddings client."""
        api_key = self._get_validated_api_key()
        embeddings_model = self.settings.embeddings_model.strip()

        if not embeddings_model:
            raise ValueError("EMBEDDINGS_MODEL must be configured in the environment")

        logger.info(f"Creating OpenAIEmbeddings client (model={embeddings_model})")

        return OpenAIEmbeddings(
            model=embeddings_model,
            api_key=api_key,
        )

    def _create_llm(self) -> ChatOpenAI:
        """Validate LLM configuration and instantiate the ChatOpenAI client."""
        api_key = self._get_validated_api_key()
        llm_model = self.settings.rag_llm_model.strip()

        if not llm_model:
            raise ValueError("RAG_LLM_MODEL must be configured in the environment")

        logger.info(
            f"Creating ChatOpenAI client (model={llm_model}, "
            f"temperature={self.settings.rag_llm_temperature})"
        )

        return ChatOpenAI(
            model=llm_model,
            temperature=self.settings.rag_llm_temperature,
            timeout=self.settings.rag_llm_timeout,
            api_key=api_key,
        )

    def _load_vectorstore(self) -> Chroma:
        """Load the persisted ChromaDB vector store directly from the configured path."""
        logger.info(
            f"Loading ChromaDB vector store from {self.chroma_path} "
            f"(collection={self.collection_name})"
        )

        return Chroma(
            persist_directory=str(self.chroma_path),
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
        )

    def _create_retriever(self) -> MultiQueryRetriever:
        """Create a MultiQueryRetriever backed by the loaded Chroma vector store and LLM."""
        base_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.settings.rag_search_k}
        )

        logger.info(f"Creating MultiQueryRetriever (k={self.settings.rag_search_k})")

        return MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=self.llm,
            prompt=VECTOR_RAG_MULTIQUERY_PROMPT,
            include_original=True,
        )

    def _generate_response(self, query: str, context: str) -> RAGLLMResponse:
        """Generate a structured LLM response for the user query using the retrieved context."""
        try:
            messages = VECTOR_RAG_PROMPT.format_messages(
                context=context,
                question=query,
            )

            structured_llm = self.llm.with_structured_output(RAGLLMResponse)
            return structured_llm.invoke(messages)
        except Exception:
            logger.exception("Error generating response with LLM")
            raise

    def _extract_context_and_sources(
        self,
        documents: Sequence[Document],
    ) -> tuple[str, list[str], list[Document]]:
        """Build numbered context text, deduplicated source names, and non-empty documents."""
        context_parts: list[str] = []
        sources: list[str] = []
        used_documents: list[Document] = []

        for document in documents[: self.settings.rag_search_k]:
            content = document.page_content.strip()
            if not content:
                continue

            used_documents.append(document)
            context_parts.append(f"Document {len(context_parts) + 1}: {content}")

            filename = str(document.metadata.get("filename") or f"doc_{len(used_documents)}")
            if filename not in sources:
                sources.append(filename)

        return "\n\n".join(context_parts), sources, used_documents

    @staticmethod
    def _empty_result(answer: str) -> RAGSearchResult:
        """Build a fallback RAGSearchResult with zero confidence and no sources."""
        return RAGSearchResult(
            answer=answer,
            has_sufficient_context=False,
            confidence=0.0,
            sources=[],
        )

    def _get_validated_api_key(self) -> SecretStr:
        """Ensure OPENAI_API_KEY is configured and non-empty."""
        api_key = self.settings.openai_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError("OPENAI_API_KEY must be configured in the environment")

        return api_key
