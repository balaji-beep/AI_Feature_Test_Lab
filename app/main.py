from fastapi import FastAPI, HTTPException

from app.rag import RAGOutputError, ask
from app.schemas import AskRequest, AskResponse

app = FastAPI(title="AI Feature Testing Lab")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """
    Answer a question with retrieval-augmented generation.

    502: the model returned invalid or unusable output
    503: retrieval, indexing, or the LLM gateway failed
    500: unexpected internal error (details are not exposed)
    """
    try:
        result = ask(payload.question, payload.top_k)
        return AskResponse.model_validate(result)

    except RAGOutputError as exc:
        # Catch this before RuntimeError: RAGOutputError subclasses RuntimeError.
        raise HTTPException(
            status_code=502,
            detail="The answer model returned an invalid response.",
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc) or "The RAG service is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected internal error occurred.",
        ) from exc
