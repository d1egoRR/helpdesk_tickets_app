from dataclasses import dataclass, field
from enum import StrEnum


class TicketStatus(StrEnum):
    """Lifecycle status of a helpdesk ticket."""

    PENDING_HUMAN = "pending_human"
    RESOLVED = "resolved"


@dataclass(frozen=True, slots=True)
class Ticket:
    """A helpdesk ticket and the outcome of its processing."""

    ticket_id: str
    query: str
    status: TicketStatus
    category: str = ""
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    rag_answer: str | None = None
    final_answer: str | None = None
    history: list[str] = field(default_factory=list)
