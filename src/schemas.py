from typing import Any, Literal
from pydantic import BaseModel, Field


class RetrievedDoc(BaseModel):
    id: str
    title: str = ""
    text: str
    score: float


class AgentAction(BaseModel):
    thought: str = Field(..., description="Brief step-by-step reasoning based strictly on context.")
    tool_name: Literal["answer_from_context", "calculator", "insufficient_context"]
    tool_args: dict[str, Any] = Field(
        ...,
        description="Arguments for the chosen tool: {'answer': str} or {'expression': str} or {'reason': str}.",
    )
    citations: list[str] = Field(default_factory=list, description="List of cited document IDs.")
    confidence: float = Field(..., ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = "hybrid"


class QueryResponse(BaseModel):
    query: str
    action: AgentAction
    tool_output: str
    retrieved_docs: list[RetrievedDoc]
    latency_s: float
    tokens_per_sec: float
    retries_used: int
