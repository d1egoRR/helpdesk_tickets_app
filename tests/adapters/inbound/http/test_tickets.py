from fastapi.testclient import TestClient

from helpdesk.application.ticket_service import TicketService
from helpdesk.config import Settings
from helpdesk.domain.ticket import Ticket, TicketStatus
from helpdesk.main import create_app


class FakeWorkflow:
    def __init__(self) -> None:
        self.tickets: dict[str, Ticket] = {}

    def submit(self, ticket_id: str, query: str) -> Ticket:
        resolved = "password" in query
        ticket = Ticket(
            ticket_id=ticket_id,
            query=query,
            status=TicketStatus.RESOLVED if resolved else TicketStatus.PENDING_HUMAN,
            final_answer="Reset it from settings." if resolved else None,
        )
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


def _client() -> TestClient:
    app = create_app(
        settings=Settings(_env_file=None),
        ticket_service=TicketService(FakeWorkflow()),
    )
    return TestClient(app)


def test_create_ticket_resolved_automatically() -> None:
    response = _client().post("/tickets", json={"query": "forgot password"})

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "resolved"
    assert body["final_answer"] == "Reset it from settings."


def test_create_ticket_rejects_empty_query() -> None:
    assert _client().post("/tickets", json={"query": "  "}).status_code == 422


def test_human_in_the_loop_flow() -> None:
    client = _client()
    ticket_id = client.post("/tickets", json={"query": "refund"}).json()["ticket_id"]

    assert client.get(f"/tickets/{ticket_id}").json()["status"] == "pending_human"
    pending = client.get("/tickets/pending").json()
    assert [t["ticket_id"] for t in pending] == [ticket_id]

    answered = client.post(f"/tickets/{ticket_id}/human-answer", json={"answer": "Refunded."})
    assert answered.status_code == 200

    final = client.get(f"/tickets/{ticket_id}").json()
    assert final["status"] == "resolved"
    assert final["final_answer"] == "Refunded."
    assert client.get("/tickets/pending").json() == []


def test_get_unknown_ticket_returns_404() -> None:
    assert _client().get("/tickets/TK-NONE").status_code == 404


def test_answer_unknown_ticket_returns_404() -> None:
    response = _client().post("/tickets/TK-NONE/human-answer", json={"answer": "x"})
    assert response.status_code == 404


def test_answer_resolved_ticket_returns_409() -> None:
    client = _client()
    ticket_id = client.post("/tickets", json={"query": "forgot password"}).json()["ticket_id"]

    response = client.post(f"/tickets/{ticket_id}/human-answer", json={"answer": "x"})

    assert response.status_code == 409
