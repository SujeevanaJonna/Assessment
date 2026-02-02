"""
FastAPI application for TechGear RAG Chatbot.
Provides REST API endpoint for chat interactions.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import os

from config import API_HOST, API_PORT, NUM_PRODUCTS
from products import generate_products, build_knowledge_base
from embeddings import split_text_into_chunks, create_documents, init_chroma_collection
from rag_chain import create_rag_responder
from workflow import build_workflow

# Request/Response models
class QueryIn(BaseModel):
    """Chat query input model."""
    query: str
    session_id: Optional[str] = None


class ResponseOut(BaseModel):
    """Chat response output model."""
    response: str
    classification: str = "unknown"
    agent_triggered: str = None


# Global state
KB_TEXT = None
CHROMA_COLLECTION = None
RAG_FN = None
GRAPH = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events for FastAPI app."""
    # Startup
    global KB_TEXT, CHROMA_COLLECTION, RAG_FN, GRAPH

    print("\n" + "="*60)
    print("🚀 TechGear RAG Chatbot - Startup")
    print("="*60)

    print(f"\n📦 Generating {NUM_PRODUCTS} products...")
    products = generate_products(n=NUM_PRODUCTS)

    print("📄 Building knowledge base...")
    KB_TEXT = build_knowledge_base(products)

    print("✂️  Splitting text into chunks...")
    chunks = split_text_into_chunks(KB_TEXT)
    print(f"   Created {len(chunks)} chunks")

    print("📝 Creating documents...")
    docs = create_documents(chunks)

    print("🗂️  Initializing ChromaDB...")
    CHROMA_COLLECTION = init_chroma_collection(docs)

    print("🧠 Building RAG responder...")
    RAG_FN = create_rag_responder(CHROMA_COLLECTION)

    print("🔀 Building LangGraph workflow...")
    GRAPH = build_workflow(RAG_FN)

    print("\n" + "="*60)
    print("✓ Startup complete! Ready to chat.")
    print("="*60 + "\n")

    yield

    # Shutdown
    print("\n🛑 Shutting down...")


# Create FastAPI app with lifespan
app = FastAPI(
    title="TechGear RAG Chatbot API",
    description="Retrieval Augmented Generation chatbot for TechGear Electronics",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve static files (HTML, CSS, JS)
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    """Serve the chatbot UI."""
    return FileResponse(os.path.join(static_dir, "index.html"))



@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "graph_ready": GRAPH is not None,
        "rag_ready": RAG_FN is not None,
    }


@app.post("/chat", response_model=ResponseOut)
async def chat_endpoint(payload: QueryIn) -> ResponseOut:
    """Chat endpoint that processes queries through the LangGraph workflow.

    Args:
        payload: JSON with "query" field

    Returns:
        JSON with "response" field, "classification", and "agent_triggered"

    Raises:
        HTTPException: If query is empty or workflow not initialized
    """
    q = payload.query
    session_id = payload.session_id

    # Manage simple in-memory session state for conversation history
    global _SESSIONS
    if '_SESSIONS' not in globals():
        _SESSIONS = {}

    history = None
    if session_id:
        history = _SESSIONS.get(session_id, [])

    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Query must be a non-empty string")

    if GRAPH is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")

    try:
        # Provide conversation history to the workflow so RAG can use it
        result = GRAPH.run("classifier", {"query": q, "history": history})
    except Exception as e:
        print(f"✗ Workflow execution failed: {e}")
        # Fallback: use RAG directly
        if RAG_FN:
            answer = RAG_FN(q)
            return ResponseOut(
                response=answer,
                classification="product",
                agent_triggered="rag"
            )
        else:
            raise HTTPException(status_code=500, detail="Chatbot error")

    # Extract response and agent info from workflow output
    if isinstance(result, dict) and "response" in result:
        classification = result.get("classification", "unknown")
        agent_triggered = result.get("agent", None)

        # Append assistant response to session history if we have a session
        if session_id is not None:
            _SESSIONS.setdefault(session_id, [])
            # Append user and assistant turns as simple dicts
            _SESSIONS[session_id].append({"role": "user", "content": q})
            _SESSIONS[session_id].append({"role": "assistant", "content": result["response"]})

        return ResponseOut(
            response=result["response"],
            classification=classification,
            agent_triggered=agent_triggered
        )
    else:
        raise HTTPException(status_code=500, detail="Invalid workflow output")


if __name__ == "__main__":
    import uvicorn

    print(f"\n🌐 Starting server on http://{API_HOST}:{API_PORT}")
    print(f"📖 API docs: http://{API_HOST}:{API_PORT}/docs\n")
    
    uvicorn.run(
        "app:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )
