from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr, ValidationError

import helpdesk.adapters.outbound.graph.helpdesk_graph_service as graph_module
from helpdesk.adapters.outbound.graph import (
    ClassificationLLMResponse,
    GraphNode,
    GraphRoute,
    HelpdeskGraphService,
    HelpdeskState,
    TicketCategory,
)
from helpdesk.adapters.outbound.vectorstore import RAGSearchResult
from helpdesk.config import Settings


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
        self.structured_response: Any = ClassificationLLMResponse(
            category=TicketCategory.AUTOMATIC,
            justification="La base de conocimiento responde completamente la consulta.",
        )
        self.error: Exception | None = None

    def with_structured_output(self, schema: type[Any]) -> FakeStructuredLLM:
        self.structured_schemas.append(schema)
        return FakeStructuredLLM(parent=self, schema=schema)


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


def test_classify_with_context_returns_automatic_category_and_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.AUTOMATIC,
        justification="Procedimiento estándar con alta confianza en la documentación.",
    )

    state = _make_state(
        query="¿Cómo reseteo mi contraseña?",
        rag_context="Puedes resetear tu contraseña desde el perfil.",
        confidence=0.88,
    )

    update = service.classify_with_context(state)

    assert update == {
        "category": TicketCategory.AUTOMATIC,
        "history": [
            "Classified as: automatic",
            "Justification: Procedimiento estándar con alta confianza en la documentación.",
        ],
    }
    assert service.llm.structured_schemas == [ClassificationLLMResponse]
    assert len(service.llm.invoked_messages) == 1
    formatted_text = service.llm.invoked_messages[0][0].content
    assert "¿Cómo reseteo mi contraseña?" in formatted_text
    assert "Puedes resetear tu contraseña desde el perfil." in formatted_text
    assert "0.88" in formatted_text


def test_classify_with_context_returns_escalated_category_and_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.ESCALATED,
        justification="Requiere acceso a sistemas internos de facturación.",
    )

    state = _make_state(
        query="Necesito reembolso de factura duplicada",
        rag_context="No se encontró información suficiente.",
        confidence=0.25,
    )

    update = service.classify_with_context(state)

    assert update == {
        "category": TicketCategory.ESCALATED,
        "history": [
            "Classified as: escalated",
            "Justification: Requiere acceso a sistemas internos de facturación.",
        ],
    }


def test_classify_with_context_escalates_without_llm_when_query_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.classify_with_context(_make_state(query="   ", confidence=0.95))

    assert service.llm.invoked_messages == []
    assert update == {
        "category": TicketCategory.ESCALATED,
        "history": [
            "Classification skipped: empty query",
            "Classified as: escalated",
        ],
    }


def test_classify_with_context_falls_back_to_automatic_on_error_with_high_confidence(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.llm.error = RuntimeError("OpenAI timeout")

    update = service.classify_with_context(
        _make_state(
            query="¿Cómo cambio mi contraseña?",
            rag_context="Guía de contraseña.",
            confidence=0.60,
        )
    )

    assert update == {
        "category": TicketCategory.AUTOMATIC,
        "history": [
            "Classification error, using confidence fallback (0.60): automatic",
        ],
    }
    assert "Error classifying helpdesk query" in caplog.text


def test_classify_with_context_falls_back_to_escalated_on_error_with_low_confidence(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.llm.error = RuntimeError("OpenAI rate limit")

    update = service.classify_with_context(
        _make_state(
            query="Error crítico en servidor de pagos",
            rag_context="",
            confidence=0.59,
        )
    )

    assert update == {
        "category": TicketCategory.ESCALATED,
        "history": [
            "Classification error, using confidence fallback (0.59): escalated",
        ],
    }
    assert "Error classifying helpdesk query" in caplog.text


def test_process_escalation_marks_human_required_and_updates_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.process_escalation(_make_state())

    assert update == {
        "human_required": True,
        "history": [
            "Escalated to human agent, awaiting intervention...",
        ],
    }


def test_process_human_response_sets_final_answer_when_human_answer_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.process_human_response(
        _make_state(human_answer="  We have refunded your duplicate invoice.  ")
    )

    assert update == {
        "final_answer": "We have refunded your duplicate invoice.",
        "history": [
            "Human agent provided a response",
        ],
    }


@pytest.mark.parametrize("human_answer", [None, "", "   "])
def test_process_human_response_waits_when_human_answer_is_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    human_answer: str | None,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.process_human_response(_make_state(human_answer=human_answer))

    assert "final_answer" not in update
    assert update == {
        "history": [
            "Awaiting human agent response...",
        ],
    }


def test_generate_final_response_keeps_existing_human_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.generate_final_response(
        _make_state(
            final_answer="We have refunded your duplicate invoice.",
            rag_answer="Ignored RAG answer",
            sources=["faq"],
        )
    )

    assert "final_answer" not in update
    assert update == {
        "history": [
            "Final response generated by human agent",
        ],
    }


def test_generate_final_response_builds_automatic_answer_with_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.generate_final_response(
        _make_state(
            final_answer=None,
            rag_answer="  Reset your password from the profile settings page.  ",
            sources=["faq", "  ", "manual"],
        )
    )

    assert update == {
        "final_answer": (
            "Reset your password from the profile settings page.\n\n"
            "Sources consulted: faq, manual"
        ),
        "history": [
            "Final response generated automatically",
        ],
    }


def test_generate_final_response_builds_automatic_answer_without_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    update = service.generate_final_response(
        _make_state(
            final_answer="",
            rag_answer="Reset your password from the profile settings page.",
            sources=[],
        )
    )

    assert update == {
        "final_answer": "Reset your password from the profile settings page.",
        "history": [
            "Final response generated automatically",
        ],
    }


@pytest.mark.parametrize("category", [TicketCategory.AUTOMATIC, "automatic", "  AUTOMATIC  "])
def test_decide_from_classification_routes_automatic_to_final_response(
    monkeypatch: pytest.MonkeyPatch,
    category: str,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    route = service.decide_from_classification(_make_state(category=category))

    assert route == GraphRoute.FINAL_RESPONSE


@pytest.mark.parametrize("category", [TicketCategory.ESCALATED, "", "   ", "unknown"])
def test_decide_from_classification_routes_non_automatic_to_escalate(
    monkeypatch: pytest.MonkeyPatch,
    category: str,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    route = service.decide_from_classification(_make_state(category=category))

    assert route == GraphRoute.ESCALATE


def test_decide_from_human_routes_to_process_human_when_answer_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    route = service.decide_from_human(
        _make_state(human_answer="  Issue resolved manually by support.  ")
    )

    assert route == GraphRoute.PROCESS_HUMAN


@pytest.mark.parametrize("human_answer", [None, "", "   "])
def test_decide_from_human_routes_to_wait_when_answer_is_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    human_answer: str | None,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    route = service.decide_from_human(_make_state(human_answer=human_answer))

    assert route == GraphRoute.WAIT


def test_create_graph_registers_nodes_and_assigns_graph_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())

    graph = service.create_graph()

    assert isinstance(graph, StateGraph)
    assert service.graph is graph
    assert set(graph.nodes.keys()) == {
        GraphNode.PROCESS_RAG,
        GraphNode.CLASSIFY_WITH_CONTEXT,
        GraphNode.PROCESS_ESCALATION,
        GraphNode.PROCESS_HUMAN_RESPONSE,
        GraphNode.GENERATE_FINAL_RESPONSE,
    }


def test_create_graph_executes_automatic_flow_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="Reset your password from profile settings.",
        has_sufficient_context=True,
        confidence=0.91,
        sources=["faq", "manual"],
    )
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.AUTOMATIC,
        justification="Standard documented password reset flow.",
    )

    compiled = service.create_graph().compile()
    result = compiled.invoke(_make_state(query="How do I reset my password?"))

    assert result["category"] == TicketCategory.AUTOMATIC
    assert result["human_required"] is False
    assert result["final_answer"] == (
        "Reset your password from profile settings.\n\nSources consulted: faq, manual"
    )
    assert result["history"] == [
        "RAG search completed (MultiQueryRetriever)",
        "Confidence=0.91",
        "Sources=2",
        "Sufficient context=True",
        "Classified as: automatic",
        "Justification: Standard documented password reset flow.",
        "Final response generated automatically",
    ]


def test_create_graph_executes_escalation_wait_flow_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="No relevant information was found in the knowledge base.",
        has_sufficient_context=False,
        confidence=0.10,
        sources=[],
    )
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.ESCALATED,
        justification="Requires billing system access.",
    )

    compiled = service.create_graph().compile()
    result = compiled.invoke(_make_state(query="Refund duplicate invoice"))

    assert result["category"] == TicketCategory.ESCALATED
    assert result["human_required"] is True
    assert result["final_answer"] is None
    assert result["history"] == [
        "RAG search completed (MultiQueryRetriever)",
        "Confidence=0.10",
        "Sources=0",
        "Sufficient context=False",
        "Classified as: escalated",
        "Justification: Requires billing system access.",
        "Escalated to human agent, awaiting intervention...",
    ]


def test_create_graph_executes_escalation_with_human_response_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="No relevant information was found in the knowledge base.",
        has_sufficient_context=False,
        confidence=0.15,
        sources=[],
    )
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.ESCALATED,
        justification="Requires manual refund approval.",
    )

    compiled = service.create_graph().compile()
    result = compiled.invoke(
        _make_state(
            query="Refund duplicate invoice",
            human_answer="Your refund has been issued.",
        )
    )

    assert result["category"] == TicketCategory.ESCALATED
    assert result["human_required"] is True
    assert result["final_answer"] == "Your refund has been issued."
    assert result["history"] == [
        "RAG search completed (MultiQueryRetriever)",
        "Confidence=0.15",
        "Sources=0",
        "Sufficient context=False",
        "Classified as: escalated",
        "Justification: Requires manual refund approval.",
        "Escalated to human agent, awaiting intervention...",
        "Human agent provided a response",
    ]


def test_compile_creates_graph_sqlite_db_and_returns_compiled_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_dependencies(monkeypatch)
    db_path = tmp_path / "checkpoints" / "helpdesk.db"
    service = HelpdeskGraphService(settings=_make_settings(checkpoint_db_path=db_path))

    compiled = service.compile()
    try:
        assert isinstance(service.graph, StateGraph)
        assert isinstance(compiled, CompiledStateGraph)
        assert isinstance(compiled.checkpointer, SqliteSaver)
        assert compiled.interrupt_before_nodes == [GraphNode.PROCESS_HUMAN_RESPONSE]
        assert db_path.exists()
    finally:
        assert isinstance(compiled.checkpointer, SqliteSaver)
        compiled.checkpointer.conn.close()


def test_compile_persists_state_and_interrupts_before_human_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_dependencies(monkeypatch)
    service = HelpdeskGraphService(settings=_make_settings())
    service.rag.search_result = RAGSearchResult(
        answer="No relevant information was found.",
        has_sufficient_context=False,
        confidence=0.15,
        sources=[],
    )
    service.llm.structured_response = ClassificationLLMResponse(
        category=TicketCategory.ESCALATED,
        justification="Requires manual refund approval.",
    )

    db_path = tmp_path / "helpdesk.db"
    compiled = service.compile(db_path=db_path)
    config = {"configurable": {"thread_id": "ticket-123"}}

    try:
        paused_result = compiled.invoke(
            _make_state(
                query="Refund duplicate invoice",
                human_answer="Your refund has been issued.",
            ),
            config=config,
        )

        snapshot = compiled.get_state(config)
        assert snapshot.next == (GraphNode.PROCESS_HUMAN_RESPONSE,)
        assert paused_result["human_required"] is True
        assert paused_result["final_answer"] is None
        assert snapshot.values["category"] == TicketCategory.ESCALATED

        resumed_result = compiled.invoke(None, config=config)

        assert resumed_result["final_answer"] == "Your refund has been issued."
        assert compiled.get_state(config).next == ()
        assert resumed_result["history"][-1] == "Human agent provided a response"
    finally:
        assert isinstance(compiled.checkpointer, SqliteSaver)
        compiled.checkpointer.conn.close()


def test_build_instantiates_compiles_and_returns_compiled_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_dependencies(monkeypatch)
    db_path = tmp_path / "built_helpdesk.db"
    settings = _make_settings(checkpoint_db_path=db_path)
    monkeypatch.setattr(graph_module, "get_settings", lambda: settings)

    compiled = HelpdeskGraphService.build()
    try:
        assert isinstance(compiled, CompiledStateGraph)
        assert isinstance(compiled.checkpointer, SqliteSaver)
        assert compiled.interrupt_before_nodes == [GraphNode.PROCESS_HUMAN_RESPONSE]
        assert db_path.exists()
    finally:
        assert isinstance(compiled.checkpointer, SqliteSaver)
        compiled.checkpointer.conn.close()
