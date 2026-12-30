from typing import Any

from langgraph.graph.state import CompiledStateGraph

from helpdesk.adapters.outbound.graph.helpdesk_graph_service import HelpdeskState
from helpdesk.domain.ticket import Ticket, TicketStatus


class GraphTicketWorkflow:
    """Implements TicketWorkflowPort on top of the compiled LangGraph helpdesk graph.

    The ticket id is used as the LangGraph thread id, so the SQLite checkpointer
    keeps the ticket state between requests.
    """

    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    def submit(self, ticket_id: str, query: str) -> Ticket:
        initial_state = HelpdeskState(
            query=query,
            category="",
            rag_answer=None,
            confidence=0.0,
            sources=[],
            rag_context=None,
            human_required=False,
            human_answer=None,
            final_answer=None,
            history=[],
        )
        self._graph.invoke(initial_state, config=self._config(ticket_id))
        ticket = self.get(ticket_id)
        assert ticket is not None
        return ticket

    def get(self, ticket_id: str) -> Ticket | None:
        snapshot = self._graph.get_state(self._config(ticket_id))
        if not snapshot.values:
            return None
        return self._to_ticket(ticket_id, snapshot.values)

    def list_pending(self) -> list[Ticket]:
        thread_ids: dict[str, None] = {}
        for checkpoint in self._graph.checkpointer.list(None):  # type: ignore[union-attr]
            thread_ids[checkpoint.config["configurable"]["thread_id"]] = None

        tickets = (self.get(thread_id) for thread_id in thread_ids)
        return [
            ticket
            for ticket in tickets
            if ticket is not None and ticket.status == TicketStatus.PENDING_HUMAN
        ]

    def answer(self, ticket_id: str, answer: str) -> Ticket:
        config = self._config(ticket_id)
        self._graph.update_state(config, {"human_answer": answer})
        self._graph.invoke(None, config=config)
        ticket = self.get(ticket_id)
        assert ticket is not None
        return ticket

    @staticmethod
    def _config(ticket_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": ticket_id}}

    @staticmethod
    def _to_ticket(ticket_id: str, values: dict[str, Any]) -> Ticket:
        final_answer = values.get("final_answer")
        return Ticket(
            ticket_id=ticket_id,
            query=values.get("query", ""),
            status=TicketStatus.RESOLVED if final_answer else TicketStatus.PENDING_HUMAN,
            category=str(values.get("category") or ""),
            confidence=values.get("confidence", 0.0),
            sources=list(values.get("sources") or []),
            rag_answer=values.get("rag_answer"),
            final_answer=final_answer,
            history=list(values.get("history") or []),
        )
