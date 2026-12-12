from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TicketCategory(StrEnum):
    """Classification outcomes for helpdesk ticket routing."""

    AUTOMATIC = "automatic"
    ESCALATED = "escalated"


class GraphRoute(StrEnum):
    """Conditional routing outcomes for LangGraph conditional edges."""

    FINAL_RESPONSE = "final_response"
    ESCALATE = "escalate"
    PROCESS_HUMAN = "process_human"
    WAIT = "wait"


class ClassificationLLMResponse(BaseModel):
    """Structured output returned by the LLM when classifying a ticket with RAG context."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: TicketCategory = Field(
        description=(
            "Use 'automatic' if the knowledge base context completely answers the query "
            "with good confidence (>0.6) and is a standard procedure; otherwise use 'escalated'."
        )
    )
    justification: str = Field(
        min_length=1,
        description="Brief justification for the classification decision (maximum 20 words).",
    )
