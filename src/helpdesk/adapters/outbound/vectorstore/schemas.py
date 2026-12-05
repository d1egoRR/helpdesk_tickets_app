from pydantic import BaseModel, ConfigDict, Field


class RAGLLMResponse(BaseModel):
    """Structured output returned by the LLM from retrieved knowledge context."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str = Field(
        description=(
            "Clear, direct, and helpful answer grounded strictly in the provided context."
        )
    )
    has_sufficient_context: bool = Field(
        description=(
            "True if the provided context contains enough information to resolve the "
            "user's question; False otherwise."
        )
    )


class RAGSearchResult(BaseModel):
    """Structured result returned by VectorRAGService.search."""

    answer: str
    has_sufficient_context: bool
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
