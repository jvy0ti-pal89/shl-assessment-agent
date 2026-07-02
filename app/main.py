import traceback
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.agent import ShlAgent
from app.models import ChatRequest, ChatResponse

app = FastAPI(
    title="SHL Assessment Agent",
    version="1.0.0",
    description="Conversational SHL Assessment Recommendation API",
)

agent = ShlAgent()


@app.get("/health")
def health():
    """
    Health check endpoint required by SHL.
    """
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Stateless chat endpoint.

    Every request contains the full conversation history.
    """
    try:
      return agent.chat(request)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


@app.exception_handler(ValidationError)
async def pydantic_validation_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


@app.get("/")
def root():
    return {
        "message": "SHL Assessment Agent",
        "health": "/health",
        "chat": "/chat",
    }