from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from pydantic import SecretStr, ValidationError

import helpdesk.adapters.outbound.vectorstore.vector_rag_service as rag_module
from helpdesk.adapters.outbound.vectorstore import (
    ConfidenceCalculator,
    RAGLLMResponse,
    RAGSearchResult,
    VectorRAGService,
)
from helpdesk.adapters.outbound.vectorstore.prompts import VECTOR_RAG_MULTIQUERY_PROMPT
from helpdesk.config import Settings


class FakeEmbeddings:
    def __init__(self, *, model: str, api_key: SecretStr) -> None:
        self.model = model
        self.api_key = api_key


class FakeStructuredLLM:
    def __init__(self, parent: "FakeChatOpenAI", schema: type[Any]) -> None:
        self.parent = parent
        self.schema = schema

    def invoke(self, messages: Any) -> Any:
        self.parent.invoked_messages.append(messages)
        if self.parent.error is not None:
            raise self.parent.error
        return self.parent.structured_response


class FakeChatOpenAI:
    def __init__(
        self,
        *,
        model: str,
        temperature: float,
        timeout: float,
        api_key: SecretStr,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.api_key = api_key
        self.invoked_messages: list[Any] = []
        self.structured_schemas: list[type[Any]] = []
        self.structured_response: Any = RAGLLMResponse(
            answer="  Test response  ",
            has_sufficient_context=True,
        )
        self.error: Exception | None = None

    def with_structured_output(self, schema: type[Any]) -> FakeStructuredLLM:
        self.structured_schemas.append(schema)
        return FakeStructuredLLM(parent=self, schema=schema)


class FakeBaseRetriever:
    def __init__(self, *, search_kwargs: dict[str, Any]) -> None:
        self.search_kwargs = search_kwargs


class FakeChroma:
    def __init__(
        self,
        *,
        persist_directory: str,
        embedding_function: Any,
        collection_name: str,
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function
        self.collection_name = collection_name

    def as_retriever(self, *, search_kwargs: dict[str, Any]) -> FakeBaseRetriever:
        return FakeBaseRetriever(search_kwargs=dict(search_kwargs))


class FakeMultiQueryRetriever:
    def __init__(
        self,
        *,
        retriever: Any,
        llm: Any,
        prompt: Any,
        include_original: bool,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        self.include_original = include_original
        self.documents: list[Document] = []
        self.invoked_queries: list[str] = []
        self.error: Exception | None = None

    def invoke(self, query: str) -> list[Document]:
        self.invoked_queries.append(query)
        if self.error is not None:
            raise self.error
        return list(self.documents)


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "openai_api_key": SecretStr("test-openai-key"),
        "chromadb_path": Path("./test_chroma"),
        "chroma_collection_name": "test_collection",
        "embeddings_model": "text-embedding-3-large",
        "rag_llm_model": "gpt-4o-mini",
        "rag_llm_temperature": 0.0,
        "rag_llm_timeout": 25.0,
        "rag_search_k": 3,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _patch_dependencies(monkeypatch: pytest.MonkeyPatch) -> list[FakeMultiQueryRetriever]:
    created_retrievers: list[FakeMultiQueryRetriever] = []

    class FakeMultiQueryRetrieverFactory:
        @classmethod
        def from_llm(
            cls,
            *,
            retriever: Any,
            llm: Any,
            prompt: Any,
            include_original: bool,
        ) -> FakeMultiQueryRetriever:
            instance = FakeMultiQueryRetriever(
                retriever=retriever,
                llm=llm,
                prompt=prompt,
                include_original=include_original,
            )
            created_retrievers.append(instance)
            return instance

    monkeypatch.setattr(rag_module, "OpenAIEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(rag_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(rag_module, "Chroma", FakeChroma)
    monkeypatch.setattr(rag_module, "MultiQueryRetriever", FakeMultiQueryRetrieverFactory)
    return created_retrievers


def test_init_builds_embeddings_llm_vectorstore_and_retriever_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())

    assert service.chroma_path == Path("./test_chroma")
    assert service.collection_name == "test_collection"
    assert isinstance(service.confidence_calculator, ConfidenceCalculator)

    assert isinstance(service.embeddings, FakeEmbeddings)
    assert service.embeddings.model == "text-embedding-3-large"
    assert service.embeddings.api_key.get_secret_value() == "test-openai-key"

    assert isinstance(service.llm, FakeChatOpenAI)
    assert service.llm.model == "gpt-4o-mini"
    assert service.llm.temperature == 0.0
    assert service.llm.timeout == 25.0

    assert isinstance(service.vectorstore, FakeChroma)
    assert service.vectorstore.persist_directory == str(Path("./test_chroma"))
    assert service.vectorstore.embedding_function is service.embeddings
    assert service.vectorstore.collection_name == "test_collection"

    assert len(created) == 1
    assert service.retriever is created[0]
    assert service.retriever.llm is service.llm
    assert service.retriever.prompt is VECTOR_RAG_MULTIQUERY_PROMPT
    assert service.retriever.include_original is True
    assert service.retriever.retriever.search_kwargs == {"k": 3}


def test_init_accepts_injected_confidence_calculator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    custom_calculator = ConfidenceCalculator()

    service = VectorRAGService(
        settings=_make_settings(),
        confidence_calculator=custom_calculator,
    )

    assert service.confidence_calculator is custom_calculator


def test_init_respects_chroma_path_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(chroma_path="/custom/chroma_dir", settings=_make_settings())

    assert service.chroma_path == Path("/custom/chroma_dir")
    assert service.vectorstore.persist_directory == "/custom/chroma_dir"


def test_init_fails_when_openai_api_key_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        VectorRAGService(settings=_make_settings(openai_api_key=None))


def test_init_fails_when_embeddings_model_is_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="EMBEDDINGS_MODEL"):
        VectorRAGService(settings=_make_settings(embeddings_model="   "))


def test_init_fails_when_rag_llm_model_is_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="RAG_LLM_MODEL"):
        VectorRAGService(settings=_make_settings(rag_llm_model="   "))


def test_generate_response_returns_structured_rag_llm_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())

    result = service._generate_response(
        query="¿Cómo reseteo mi contraseña?",
        context="Para resetear tu contraseña haz clic en Olvidé mi contraseña.",
    )

    assert isinstance(result, RAGLLMResponse)
    assert result.answer == "Test response"
    assert result.has_sufficient_context is True
    assert service.llm.structured_schemas == [RAGLLMResponse]
    assert len(service.llm.invoked_messages) == 1
    formatted_text = service.llm.invoked_messages[0][0].content
    assert "Para resetear tu contraseña haz clic en Olvidé mi contraseña." in formatted_text
    assert "¿Cómo reseteo mi contraseña?" in formatted_text


def test_generate_response_logs_and_reraises_on_llm_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.llm.error = RuntimeError("LLM timeout")

    with pytest.raises(RuntimeError, match="LLM timeout"):
        service._generate_response(query="Error 500", context="Contexto de prueba")

    assert "Error generating response with LLM" in caplog.text


def test_search_rejects_empty_query(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.search("   ")


def test_search_handles_unavailable_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.retriever = None  # type: ignore[assignment]

    result = service.search("How do I reset my password?")

    assert result == RAGSearchResult(
        answer=rag_module.MSG_RAG_UNAVAILABLE,
        has_sufficient_context=False,
        confidence=0.0,
        sources=[],
    )


def test_search_handles_no_documents_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.retriever.documents = []

    result = service.search("Unknown issue")

    assert result == RAGSearchResult(
        answer=rag_module.MSG_NO_RELEVANT_INFO,
        has_sufficient_context=False,
        confidence=0.0,
        sources=[],
    )


def test_search_handles_documents_without_usable_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.retriever.documents = [
        Document(page_content="   ", metadata={"filename": "faq"}),
        Document(page_content="\n\t", metadata={"filename": "manual"}),
    ]

    result = service.search("How do I reset my password?")

    assert result == RAGSearchResult(
        answer=rag_module.MSG_NO_USEFUL_CONTENT,
        has_sufficient_context=False,
        confidence=0.0,
        sources=[],
    )


def test_search_returns_structured_answer_sources_and_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings(rag_search_k=3))
    service.retriever.documents = [
        Document(page_content="   ", metadata={"filename": "ignored"}),
        Document(
            page_content="Guía para el reseteo de contraseña desde el perfil.",
            metadata={"filename": "faq"},
        ),
        Document(
            page_content="Opciones adicionales de reseteo de contraseña por correo.",
            metadata={"filename": "faq"},
        ),
        Document(
            page_content="Cuarto documento que no debe incluirse por rag_search_k=3.",
            metadata={"filename": "manual"},
        ),
    ]
    service.llm.structured_response = RAGLLMResponse(
        answer="Puedes resetear tu contraseña desde tu perfil.",
        has_sufficient_context=True,
    )

    result = service.search("  ¿Cómo reseteo mi contraseña?  ")

    assert isinstance(result, RAGSearchResult)
    assert result.answer == "Puedes resetear tu contraseña desde tu perfil."
    assert result.has_sufficient_context is True
    assert result.confidence >= 0.8
    assert result.sources == ["faq"]
    assert service.retriever.invoked_queries == ["¿Cómo reseteo mi contraseña?"]
    formatted_text = service.llm.invoked_messages[0][0].content
    assert "Document 1: Guía para el reseteo de contraseña desde el perfil." in formatted_text
    assert "Document 2: Opciones adicionales de reseteo de contraseña por correo." in formatted_text
    assert "Cuarto documento" not in formatted_text


def test_search_forces_zero_confidence_when_context_is_insufficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.retriever.documents = [
        Document(
            page_content="Guía para el reseteo de contraseña desde el perfil.",
            metadata={},
        ),
    ]
    service.llm.structured_response = RAGLLMResponse(
        answer="The provided context does not contain enough information.",
        has_sufficient_context=False,
    )

    result = service.search("¿Cómo reseteo mi contraseña?")

    assert result.has_sufficient_context is False
    assert result.confidence == 0.0
    assert result.sources == ["doc_1"]


def test_search_logs_and_returns_safe_message_on_internal_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _patch_dependencies(monkeypatch)
    service = VectorRAGService(settings=_make_settings())
    service.retriever.error = RuntimeError("Sensitive internal database path /secret/db")

    result = service.search("Error 500")

    assert result == RAGSearchResult(
        answer=rag_module.MSG_INTERNAL_SEARCH_ERROR,
        has_sufficient_context=False,
        confidence=0.0,
        sources=[],
    )
    assert "/secret/db" not in result.answer
    assert "Error during RAG search" in caplog.text


def test_settings_validates_rag_llm_fields() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_llm_temperature=-0.1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_llm_timeout=0)
