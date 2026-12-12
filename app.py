import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.agent import LocalQuantizedAgent
from src.retriever import HybridRetriever
from src.schemas import QueryRequest, QueryResponse
from src.tools import execute_tool

CORPUS_PATH = os.getenv("CORPUS_PATH", "data/corpus.json")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
PRECISION = os.getenv("PRECISION", "nf4")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = HybridRetriever.from_json(CORPUS_PATH)
    # Set LOAD_LLM=0 if you want to test retrieval endpoints locally on CPU without loading weights
    if os.getenv("LOAD_LLM", "1") == "1":
        state["agent"] = LocalQuantizedAgent(model_id=MODEL_ID, precision=PRECISION)
    yield
    state.clear()


app = FastAPI(
    title="Local Agentic Hybrid-RAG API",
    description="Hybrid BM25 + FAISS (RRF) retrieval paired with a quantized open-weight SLM agent.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "precision": PRECISION,
        "llm_loaded": "agent" in state,
    }


@app.post("/retrieve")
def retrieve_only(req: QueryRequest):
    docs = state["retriever"].retrieve(req.query, top_k=req.top_k, mode=req.retrieval_mode)
    return {"query": req.query, "mode": req.retrieval_mode, "results": docs}


@app.post("/query", response_model=QueryResponse)
def query_agent(req: QueryRequest):
    if "agent" not in state:
        raise HTTPException(status_code=503, detail="LLM not loaded. Set LOAD_LLM=1 on a GPU host.")
    docs = state["retriever"].retrieve(req.query, top_k=req.top_k, mode=req.retrieval_mode)
    action, latency_s, tps, retries = state["agent"].run(req.query, docs)
    tool_output = execute_tool(action)
    return QueryResponse(
        query=req.query,
        action=action,
        tool_output=tool_output,
        retrieved_docs=docs,
        latency_s=round(latency_s, 3),
        tokens_per_sec=round(tps, 2),
        retries_used=retries,
    )
