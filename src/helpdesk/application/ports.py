from typing import Protocol

from helpdesk.domain.ticket import Ticket


class TicketWorkflowPort(Protocol):
    """Outbound port that runs and persists the ticket resolution workflow."""

    def submit(self, ticket_id: str, query: str) -> Ticket:
        """Run the workflow for a new ticket."""
        ...

    def get(self, ticket_id: str) -> Ticket | None:
        """Return the ticket, or None when it does not exist."""
        ...

    def list_pending(self) -> list[Ticket]:
        """Return tickets waiting for a human agent answer."""
        ...

    def answer(self, ticket_id: str, answer: str) -> Ticket:
        """Provide the human answer and resume the workflow."""
        ...
