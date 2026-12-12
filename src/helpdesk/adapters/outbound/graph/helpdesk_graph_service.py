import logging
import sqlite3
from operator import add
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr

from helpdesk.adapters.outbound.graph.prompts import CLASSIFY_WITH_CONTEXT_PROMPT
from helpdesk.adapters.outbound.graph.schemas import (
    ClassificationLLMResponse,
    GraphNode,
    GraphRoute,
    TicketCategory,
)
from helpdesk.adapters.outbound.vectorstore.vector_rag_service import (
    VectorRAGService,
)
from helpdesk.config import Settings, get_settings

logger = logging.getLogger(__name__)

AUTO_CONFIDENCE_THRESHOLD = 0.60


class HelpdeskState(TypedDict):
    query: str
    category: str  # determines if the answer is automatic or needs to be escalated
    rag_answer: str | None
    confidence: float
    sources: list[str]
    rag_context: str | None
    human_required: bool
    human_answer: str | None
    final_answer: str | None
    history: Annotated[list[str], add]


class HelpdeskGraphService:
    """LangGraph-based service for orchestrating helpdesk ticket resolution."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm: ChatOpenAI | None = None,
        rag: VectorRAGService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or self._create_llm()
        self.rag = rag or VectorRAGService(
            chroma_path=self.settings.chromadb_path,
            settings=self.settings,
        )
        self.graph: StateGraph | None = None

    @staticmethod
    def build(db_path: Path | str | None = None) -> CompiledStateGraph:
        """Instantiate the service, compile the helpdesk graph, and return it."""
        service = HelpdeskGraphService()
        return service.compile(db_path=db_path)

    def process_rag(self, state: HelpdeskState) -> dict[str, Any]:
        """Query the RAG service with the ticket query and return state updates."""
        query = state.get("query", "").strip()
        if not query:
            logger.warning("Skipping RAG search because query is empty")
            return {
                "rag_answer": None,
                "confidence": 0.0,
                "sources": [],
                "history": [
                    "RAG search skipped: empty query",
                ],
            }

        logger.info("Processing RAG search for helpdesk query")
        result = self.rag.search(query)

        return {
            "rag_answer": result.answer,
            "confidence": result.confidence,
            "sources": list(result.sources),
            "rag_context": result.answer,
            "history": [
                "RAG search completed (MultiQueryRetriever)",
                f"Confidence={result.confidence:.2f}",
                f"Sources={len(result.sources)}",
                f"Sufficient context={result.has_sufficient_context}",
            ],
        }

    def classify_with_context(self, state: HelpdeskState) -> dict[str, Any]:
        """Classify whether the query can be answered automatically or must be escalated."""
        query = state.get("query", "").strip()
        rag_context = state.get("rag_context") or ""
        confidence = state.get("confidence", 0.0)

        if not query:
            logger.warning("Skipping classification because query is empty; escalating ticket")
            return {
                "category": TicketCategory.ESCALATED,
                "history": [
                    "Classification skipped: empty query",
                    f"Classified as: {TicketCategory.ESCALATED}",
                ],
            }

        try:
            messages = CLASSIFY_WITH_CONTEXT_PROMPT.format_messages(
                query=query,
                rag_context=rag_context,
                confidence=f"{confidence:.2f}",
            )

            structured_llm = self.llm.with_structured_output(ClassificationLLMResponse)
            response = structured_llm.invoke(messages)

            return {
                "category": response.category,
                "history": [
                    f"Classified as: {response.category}",
                    f"Justification: {response.justification}",
                ],
            }
        except Exception:
            logger.exception(
                "Error classifying helpdesk query; falling back to confidence threshold"
            )

            category = (
                TicketCategory.AUTOMATIC
                if confidence >= AUTO_CONFIDENCE_THRESHOLD
                else TicketCategory.ESCALATED
            )

            return {
                "category": category,
                "history": [
                    f"Classification error, using confidence fallback ({confidence:.2f}): "
                    f"{category}",
                ],
            }

    def process_escalation(self, state: HelpdeskState) -> dict[str, Any]:
        """Mark the ticket as requiring human intervention."""
        logger.info("Escalating helpdesk ticket to human agent")
        return {
            "human_required": True,
            "history": [
                "Escalated to human agent, awaiting intervention...",
            ],
        }

    def process_human_response(self, state: HelpdeskState) -> dict[str, Any]:
        """Promote the human agent's answer to final_answer when available."""
        human_answer = (state.get("human_answer") or "").strip()

        if human_answer:
            logger.info("Processing human agent response")
            return {
                "final_answer": human_answer,
                "history": [
                    "Human agent provided a response",
                ],
            }

        logger.info("Awaiting human agent response")
        return {
            "history": [
                "Awaiting human agent response...",
            ],
        }

    def generate_final_response(self, state: HelpdeskState) -> dict[str, Any]:
        """Finalize the response from either the human answer or the automatic RAG output."""
        existing_final_answer = (state.get("final_answer") or "").strip()

        if existing_final_answer:
            logger.info("Using human-provided final response")
            return {
                "history": [
                    "Final response generated by human agent",
                ],
            }

        logger.info("Generating automatic final response from RAG output")
        rag_answer = (state.get("rag_answer") or "").strip()
        sources = [
            source.strip()
            for source in (state.get("sources") or [])
            if source.strip()
        ]

        final_answer = rag_answer
        if sources:
            sources_str = ", ".join(sources)
            final_answer = (
                f"{final_answer}\n\nSources consulted: {sources_str}"
                if final_answer
                else f"Sources consulted: {sources_str}"
            )

        return {
            "final_answer": final_answer,
            "history": [
                "Final response generated automatically",
            ],
        }

    def decide_from_classification(self, state: HelpdeskState) -> GraphRoute:
        """Route to final response when automatic, otherwise escalate to a human."""
        category = (state.get("category") or TicketCategory.ESCALATED).strip().lower()

        if category == TicketCategory.AUTOMATIC:
            return GraphRoute.FINAL_RESPONSE

        return GraphRoute.ESCALATE

    def decide_from_human(self, state: HelpdeskState) -> GraphRoute:
        """Route to human response processing when an answer is present, otherwise wait."""
        human_answer = (state.get("human_answer") or "").strip()

        if human_answer:
            return GraphRoute.PROCESS_HUMAN

        return GraphRoute.WAIT

    def create_graph(self) -> StateGraph:
        """Build the helpdesk StateGraph with all nodes, edges, and conditional routes."""
        graph = StateGraph(HelpdeskState)

        graph.add_node(GraphNode.PROCESS_RAG, self.process_rag)
        graph.add_node(GraphNode.CLASSIFY_WITH_CONTEXT, self.classify_with_context)
        graph.add_node(GraphNode.PROCESS_ESCALATION, self.process_escalation)
        graph.add_node(GraphNode.PROCESS_HUMAN_RESPONSE, self.process_human_response)
        graph.add_node(GraphNode.GENERATE_FINAL_RESPONSE, self.generate_final_response)

        graph.add_edge(START, GraphNode.PROCESS_RAG)
        graph.add_edge(GraphNode.PROCESS_RAG, GraphNode.CLASSIFY_WITH_CONTEXT)

        graph.add_conditional_edges(
            GraphNode.CLASSIFY_WITH_CONTEXT,
            self.decide_from_classification,
            {
                GraphRoute.FINAL_RESPONSE: GraphNode.GENERATE_FINAL_RESPONSE,
                GraphRoute.ESCALATE: GraphNode.PROCESS_ESCALATION,
            },
        )

        graph.add_conditional_edges(
            GraphNode.PROCESS_ESCALATION,
            self.decide_from_human,
            {
                GraphRoute.PROCESS_HUMAN: GraphNode.PROCESS_HUMAN_RESPONSE,
                GraphRoute.WAIT: END,
            },
        )

        graph.add_edge(GraphNode.PROCESS_HUMAN_RESPONSE, END)
        graph.add_edge(GraphNode.GENERATE_FINAL_RESPONSE, END)

        self.graph = graph
        logger.info("Helpdesk StateGraph created successfully")
        return self.graph

    def compile(self, db_path: Path | str | None = None) -> CompiledStateGraph:
        """Create the graph if needed and compile it with a SQLite checkpointer."""
        if self.graph is None:
            self.create_graph()

        resolved_path = (
            str(db_path)
            if db_path is not None
            else str(self.settings.checkpoint_db_path)
        )
        if resolved_path != ":memory:":
            Path(resolved_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            resolved_path,
            check_same_thread=False,
        )
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()

        assert self.graph is not None
        compiled = self.graph.compile(
            checkpointer=checkpointer,
            interrupt_before=[GraphNode.PROCESS_HUMAN_RESPONSE],
        )
        logger.info(
            f"Helpdesk graph compiled with SQLite checkpointer ({resolved_path})"
        )
        return compiled

    def _create_llm(self) -> ChatOpenAI:
        """Validate LLM configuration and instantiate the ChatOpenAI client."""
        api_key = self._get_validated_api_key()
        llm_model = self.settings.graph_llm_model.strip()

        if not llm_model:
            raise ValueError("GRAPH_LLM_MODEL must be configured in the environment")

        logger.info(
            f"Creating ChatOpenAI client for helpdesk graph (model={llm_model}, "
            f"temperature={self.settings.graph_llm_temperature})"
        )

        return ChatOpenAI(
            model=llm_model,
            temperature=self.settings.graph_llm_temperature,
            timeout=self.settings.graph_llm_timeout,
            api_key=api_key,
        )

    def _get_validated_api_key(self) -> SecretStr:
        """Ensure OPENAI_API_KEY is configured and non-empty."""
        api_key = self.settings.openai_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError("OPENAI_API_KEY must be configured in the environment")

        return api_key
