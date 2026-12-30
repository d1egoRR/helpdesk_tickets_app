from pydantic import BaseModel, ConfigDict, Field

from helpdesk.domain.ticket import Ticket, TicketStatus


class CreateTicketRequest(BaseModel):
    """Payload to open a new ticket."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)


class HumanAnswerRequest(BaseModel):
    """Payload with the human agent answer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str = Field(min_length=1, max_length=5000)


class TicketResponse(BaseModel):
    """Ticket representation returned by the API."""

    ticket_id: str
    status: TicketStatus
    query: str
    category: str
    confidence: float
    sources: list[str]
    rag_answer: str | None
    final_answer: str | None
    history: list[str]

    @classmethod
    def from_ticket(cls, ticket: Ticket) -> "TicketResponse":
        return cls(
            ticket_id=ticket.ticket_id,
            status=ticket.status,
            query=ticket.query,
            category=ticket.category,
            confidence=ticket.confidence,
            sources=ticket.sources,
            rag_answer=ticket.rag_answer,
            final_answer=ticket.final_answer,
            history=ticket.history,
        )
