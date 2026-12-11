from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.qa_engine import ClinicalQAEngine
from src.graph_builder import ICMRGraphBuilder

qa_engine: ClinicalQAEngine | None = None
graph_builder: ICMRGraphBuilder | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global qa_engine, graph_builder
    qa_engine = ClinicalQAEngine()
    graph_builder = ICMRGraphBuilder()
    yield
    qa_engine.close()
    graph_builder.close()


app = FastAPI(
    title="ICMR Clinical Knowledge Graph Q&A API",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def graph_stats():
    """Returns exact Neo4j node/relationship counts to verify >14,000 nodes."""
    return graph_builder.get_graph_stats()


@app.post("/ask")
def ask_clinical_question(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return qa_engine.answer(req.question, top_k=req.top_k)