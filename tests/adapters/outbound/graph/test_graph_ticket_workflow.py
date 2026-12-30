from types import SimpleNamespace
from typing import Any

import pytest

from helpdesk.adapters.outbound.graph import (
    ClassificationLLMResponse,
    HelpdeskGraphService,
    TicketCategory,
)
from helpdesk.adapters.outbound.graph.graph_ticket_workflow import GraphTicketWorkflow
from helpdesk.adapters.outbound.vectorstore import RAGSearchResult
from helpdesk.config import Settings
from helpdesk.domain.ticket import TicketStatus


class FakeLLM:
    def __init__(self, category: TicketCategory) -> None:
        self.category = category

    def with_structured_output(self, _: type[Any]) -> Any:
        response = ClassificationLLMResponse(category=self.category, justification="test")
        return SimpleNamespace(invoke=lambda _messages: response)


class FakeRAG:
    def search(self, query: str) -> RAGSearchResult:
        return RAGSearchResult(
            answer="KB answer", has_sufficient_context=True, confidence=0.8, sources=["faq"]
        )


def _workflow(category: TicketCategory) -> GraphTicketWorkflow:
    service = HelpdeskGraphService(
        settings=Settings(_env_file=None),
        llm=FakeLLM(category),  # type: ignore[arg-type]
        rag=FakeRAG(),  # type: ignore[arg-type]
    )
    return GraphTicketWorkflow(service.compile(db_path=":memory:"))


def test_automatic_ticket_is_resolved_on_submit() -> None:
    workflow = _workflow(TicketCategory.AUTOMATIC)

    ticket = workflow.submit("TK-1", "How do I reset my password?")

    assert ticket.status == TicketStatus.RESOLVED
    assert ticket.final_answer is not None
    assert "KB answer" in ticket.final_answer
    assert workflow.list_pending() == []


def test_escalated_ticket_waits_then_resolves_with_human_answer() -> None:
    workflow = _workflow(TicketCategory.ESCALATED)

    ticket = workflow.submit("TK-2", "Refund duplicate invoice")
    assert ticket.status == TicketStatus.PENDING_HUMAN
    assert [t.ticket_id for t in workflow.list_pending()] == ["TK-2"]

    resolved = workflow.answer("TK-2", "Your refund has been issued.")

    assert resolved.status == TicketStatus.RESOLVED
    assert resolved.final_answer == "Your refund has been issued."
    assert workflow.list_pending() == []


def test_get_unknown_ticket_returns_none() -> None:
    assert _workflow(TicketCategory.AUTOMATIC).get("TK-NONE") is None


@pytest.mark.parametrize("category", [TicketCategory.AUTOMATIC])
def test_get_returns_submitted_ticket(category: TicketCategory) -> None:
    workflow = _workflow(category)
    workflow.submit("TK-3", "query")

    ticket = workflow.get("TK-3")

    assert ticket is not None
    assert ticket.query == "query"
    assert ticket.sources == ["faq"]
