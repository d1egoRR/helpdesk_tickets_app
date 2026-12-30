from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from helpdesk.adapters.inbound.http.health import router as health_router
from helpdesk.adapters.inbound.http.tickets import router as tickets_router
from helpdesk.adapters.outbound.graph.graph_ticket_workflow import GraphTicketWorkflow
from helpdesk.adapters.outbound.graph.helpdesk_graph_service import HelpdeskGraphService
from helpdesk.application.ticket_service import TicketService
from helpdesk.config import Settings, get_settings


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and graceful shutdown lifecycle."""
    yield


def build_ticket_service() -> TicketService:
    """Compose the ticket service with the LangGraph workflow adapter."""
    return TicketService(GraphTicketWorkflow(HelpdeskGraphService.build()))


def create_app(
    settings: Settings | None = None,
    ticket_service: TicketService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance.

    The ticket service is built lazily on first use unless one is injected.
    """
    app_settings = settings or get_settings()
    app = FastAPI(
        title=app_settings.app_name,
        lifespan=lifespan,
    )
    app.state.ticket_service = ticket_service
    app.state.ticket_service_factory = build_ticket_service
    app.include_router(health_router)
    app.include_router(tickets_router)
    return app


app = create_app()
