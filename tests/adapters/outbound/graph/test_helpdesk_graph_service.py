from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

import helpdesk.adapters.outbound.graph.helpdesk_graph_service as graph_module
from helpdesk.adapters.outbound.graph import HelpdeskGraphService, HelpdeskState
from helpdesk.adapters.outbound.vectorstore import RAGSearchResult
from helpdesk.config import Settings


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


class FakeVectorRAGService:
    def __init__(
        self,
        chroma_path: Path | str | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.chroma_path = chroma_path
        self.settings = settings
        self.invoked_queries: list[str] = []
        self.search_result = RAGSearchResult(
            answer="Default RAG answer",
            has_sufficient_context=True,
            confidence=0.85,
            sources=["faq"],
        )

    def search(self, query: str) -> RAGSearchResult:
        self.invoked_queries.append(query)
        return self.search_result


def _make_state(**overrides: Any) -> HelpdeskState:
    state: HelpdeskState = {
        "query": "How do I reset my password?",
        "category": "",
        "rag_answer": None,
        "confidence": 0.0,
        "sources": [],
        "rag_context": None,
        "human_required": False,
        "human_answer": None,
        "final_answer": None,
        "history": [],
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "openai_api_key": SecretStr("test-openai-key"),
        "chromadb_path": Path("./test_chroma"),
        "graph_llm_model": "gpt-4o-mini",
        "graph_llm_temperature": 0.0,
        "graph_llm_timeout": 25.0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _patch_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(graph_module, "VectorRAGService", FakeVectorRAGService)


def test_init_without_arguments_creates_llm_rag_and_none_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    settings = _make_settings()
    monkeypatch.setattr(graph_module, "get_settings", lambda: settings)

    service = HelpdeskGraphService()

    assert service.settings is settings
    assert isinstance(service.llm, FakeChatOpenAI)
    assert service.llm.model == "gpt-4o-mini"
    assert service.llm.temperature == 0.0
    assert service.llm.timeout == 25.0
    assert service.llm.api_key.get_secret_value() == "test-openai-key"

    assert isinstance(service.rag, FakeVectorRAGService)
    assert service.rag.chroma_path == Path("./test_chroma")
    assert service.rag.settings is settings

    assert service.graph is None


def test_init_accepts_injected_llm_and_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unexpected_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Default factory should not be called when dependency is injected")

    monkeypatch.setattr(graph_module, "ChatOpenAI", _unexpected_call)
    monkeypatch.setattr(graph_module, "VectorRAGService", _unexpected_call)

    injected_llm = object()
    injected_rag = object()
    settings = _make_settings(openai_api_key=None)

    service = HelpdeskGraphService(
        settings=settings,
        llm=injected_llm,  # type: ignore[arg-type]
        rag=injected_rag,  # type: ignore[arg-type]
    )

    assert service.llm is injected_llm
    assert service.rag is injected_rag
    assert service.graph is None


def test_init_fails_when_openai_api_key_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        HelpdeskGraphService(settings=_make_settings(openai_api_key=None))

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        HelpdeskGraphService(settings=_make_settings(openai_api_key=SecretStr("   ")))


def test_init_fails_when_graph_llm_model_is_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_dependencies(monkeypatch)

    with pytest.raises(ValueError, match="GRAPH_LLM_MODEL"):
        HelpdeskGraphService(settings=_make_settings(graph_llm_model="   "))


def test_settings_validates_graph_llm_fields() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, graph_llm_temperature=-0.1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, graph_llm_temperature=2.1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, graph_llm_timeout=0)


def test_process_rag_returns_updated_state_fields_and_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="Reset your password from the profile settings page.",
        has_sufficient_context=True,
        confidence=0.92,
        sources=["faq", "manual"],
    )

    update = service.process_rag(_make_state(query="  How do I reset my password?  "))

    assert service.rag.invoked_queries == ["How do I reset my password?"]
    assert update["rag_answer"] == "Reset your password from the profile settings page."
    assert update["rag_context"] == "Reset your password from the profile settings page."
    assert update["confidence"] == 0.92
    assert update["sources"] == ["faq", "manual"]
    assert update["history"] == [
        "RAG search completed (MultiQueryRetriever)",
        "Confidence=0.92",
        "Sources=2",
        "Sufficient context=True",
    ]


def test_process_rag_handles_insufficient_context_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="No relevant information was found in the knowledge base.",
        has_sufficient_context=False,
        confidence=0.0,
        sources=[],
    )

    update = service.process_rag(_make_state(query="Unknown issue"))

    assert service.rag.invoked_queries == ["Unknown issue"]
    assert update["rag_answer"] == "No relevant information was found in the knowledge base."
    assert update["rag_context"] == "No relevant information was found in the knowledge base."
    assert update["confidence"] == 0.0
    assert update["sources"] == []
    assert update["history"] == [
        "RAG search completed (MultiQueryRetriever)",
        "Confidence=0.00",
        "Sources=0",
        "Sufficient context=False",
    ]


def test_process_rag_skips_search_when_query_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.process_rag(_make_state(query="   "))

    assert service.rag.invoked_queries == []
    assert update == {
        "rag_answer": None,
        "confidence": 0.0,
        "sources": [],
        "history": ["RAG search skipped: empty query"],
    }
