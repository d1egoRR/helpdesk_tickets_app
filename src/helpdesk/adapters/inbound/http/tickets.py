from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from helpdesk.adapters.inbound.http.schemas import (
    CreateTicketRequest,
    HumanAnswerRequest,
    TicketResponse,
)
from helpdesk.application.ticket_service import (
    TicketNotFoundError,
    TicketNotPendingError,
    TicketService,
)

router = APIRouter(prefix="/tickets", tags=["tickets"])


def get_ticket_service(request: Request) -> TicketService:
    """Return the application ticket service, building it lazily on first use."""
    state = request.app.state
    if state.ticket_service is None:
        state.ticket_service = state.ticket_service_factory()
    return state.ticket_service


TicketServiceDep = Annotated[TicketService, Depends(get_ticket_service)]


@router.post(
    "",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a ticket",
)
def create_ticket(body: CreateTicketRequest, service: TicketServiceDep) -> TicketResponse:
    """Process a query; it is answered automatically or escalated to a human agent."""
    return TicketResponse.from_ticket(service.create_ticket(body.query))


@router.get(
    "/pending",
    response_model=list[TicketResponse],
    summary="List tickets awaiting a human answer",
)
def list_pending_tickets(service: TicketServiceDep) -> list[TicketResponse]:
    return [TicketResponse.from_ticket(t) for t in service.list_pending_tickets()]


@router.get("/{ticket_id}", response_model=TicketResponse, summary="Get ticket status")
def get_ticket(ticket_id: str, service: TicketServiceDep) -> TicketResponse:
    try:
        return TicketResponse.from_ticket(service.get_ticket(ticket_id))
    except TicketNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found") from None


@router.post(
    "/{ticket_id}/human-answer",
    response_model=TicketResponse,
    summary="Provide the human agent answer",
)
def answer_ticket(
    ticket_id: str, body: HumanAnswerRequest, service: TicketServiceDep
) -> TicketResponse:
    try:
        return TicketResponse.from_ticket(service.answer_ticket(ticket_id, body.answer))
    except TicketNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found") from None
    except TicketNotPendingError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Ticket is not awaiting a human answer"
        ) from None
