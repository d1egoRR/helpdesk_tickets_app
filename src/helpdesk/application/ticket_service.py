import uuid

from helpdesk.application.ports import TicketWorkflowPort
from helpdesk.domain.ticket import Ticket, TicketStatus


class TicketNotFoundError(Exception):
    """Raised when a ticket does not exist."""


class TicketNotPendingError(Exception):
    """Raised when a human answer is sent to a ticket that is not awaiting one."""


class TicketService:
    """Application use cases for helpdesk tickets."""

    def __init__(self, workflow: TicketWorkflowPort) -> None:
        self._workflow = workflow

    def create_ticket(self, query: str) -> Ticket:
        ticket_id = f"TK-{uuid.uuid4().hex[:6].upper()}"
        return self._workflow.submit(ticket_id, query)

    def get_ticket(self, ticket_id: str) -> Ticket:
        ticket = self._workflow.get(ticket_id)
        if ticket is None:
            raise TicketNotFoundError(ticket_id)
        return ticket

    def list_pending_tickets(self) -> list[Ticket]:
        return self._workflow.list_pending()

    def answer_ticket(self, ticket_id: str, answer: str) -> Ticket:
        ticket = self.get_ticket(ticket_id)
        if ticket.status != TicketStatus.PENDING_HUMAN:
            raise TicketNotPendingError(ticket_id)
        return self._workflow.answer(ticket_id, answer)
