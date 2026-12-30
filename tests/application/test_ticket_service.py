import pytest

from helpdesk.application.ticket_service import (
    TicketNotFoundError,
    TicketNotPendingError,
    TicketService,
)
from helpdesk.domain.ticket import Ticket, TicketStatus


class FakeWorkflow:
    def __init__(self) -> None:
        self.tickets: dict[str, Ticket] = {}

    def submit(self, ticket_id: str, query: str) -> Ticket:
        ticket = Ticket(ticket_id=ticket_id, query=query, status=TicketStatus.PENDING_HUMAN)
        self.tickets[ticket_id] = ticket
        return ticket

    def get(self, ticket_id: str) -> Ticket | None:
        return self.tickets.get(ticket_id)

    def list_pending(self) -> list[Ticket]:
        return [t for t in self.tickets.values() if t.status == TicketStatus.PENDING_HUMAN]

    def answer(self, ticket_id: str, answer: str) -> Ticket:
        ticket = Ticket(
            ticket_id=ticket_id,
            query=self.tickets[ticket_id].query,
            status=TicketStatus.RESOLVED,
            final_answer=answer,
        )
        self.tickets[ticket_id] = ticket
        return ticket


def test_create_ticket_generates_id() -> None:
    ticket = TicketService(FakeWorkflow()).create_ticket("help")

    assert ticket.ticket_id.startswith("TK-")
    assert ticket.query == "help"


def test_get_unknown_ticket_raises() -> None:
    with pytest.raises(TicketNotFoundError):
        TicketService(FakeWorkflow()).get_ticket("TK-NONE")


def test_answer_resolves_pending_ticket() -> None:
    service = TicketService(FakeWorkflow())
    ticket = service.create_ticket("help")

    resolved = service.answer_ticket(ticket.ticket_id, "done")

    assert resolved.status == TicketStatus.RESOLVED
    assert resolved.final_answer == "done"
    assert service.list_pending_tickets() == []


def test_answer_non_pending_ticket_raises() -> None:
    service = TicketService(FakeWorkflow())
    ticket = service.create_ticket("help")
    service.answer_ticket(ticket.ticket_id, "done")

    with pytest.raises(TicketNotPendingError):
        service.answer_ticket(ticket.ticket_id, "again")


def test_answer_unknown_ticket_raises() -> None:
    with pytest.raises(TicketNotFoundError):
        TicketService(FakeWorkflow()).answer_ticket("TK-NONE", "x")
