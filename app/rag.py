import argparse
import json
import time

from langchain_core.runnables import RunnableLambda

from app.config import Config
from app.llm_client import generate_answer
from app.retriever import retrieve
from app.rag_prompt import RAG_PROMPT, format_context

INSUFFICIENT_ANSWER = (
    "I could not find sufficient information "
    "in the knowledge base to answer this question."
)

# FreeLLMAPI's "auto" router can hang until the HTTP client times out.
# Use a concrete chat model when ANSWER_MODEL is missing or set to auto.
_FALLBACK_ANSWER_MODEL = "gpt-oss-20b"


class RAGOutputError(RuntimeError):
    """Raised when the model returns an invalid RAG response."""
    pass


def resolve_answer_model() -> str:
    """
    Pick the chat model that generate_answer() will send to FreeLLMAPI.

    Config.ANSWER_MODEL is often "auto". On this gateway that value can stall,
    so rag.py substitutes a known-good model without changing other files.
    """
    configured = (Config.ANSWER_MODEL or "").strip()
    if not configured or configured.lower() == "auto":
        return _FALLBACK_ANSWER_MODEL
    return configured


def call_llm(prompt_value):
    """
    Connect the LangChain prompt to our existing LLM client.
    """

    messages = prompt_value.to_messages()

    system_instruction = messages[0].content
    user_message = messages[1].content

    # llm_client.generate_answer accepts one string, so combine system + user text.
    combined_prompt = f"{system_instruction}\n\n{user_message}"

    # generate_answer reads Config.ANSWER_MODEL at call time.
    previous_model = Config.ANSWER_MODEL
    Config.ANSWER_MODEL = resolve_answer_model()
    try:
        return generate_answer(combined_prompt)
    finally:
        Config.ANSWER_MODEL = previous_model


# Construct the LangChain execution pipeline.
RAG_CHAIN = RAG_PROMPT | RunnableLambda(call_llm)


def parse_response(raw_response, chunks):
    """
    Validate the model output and its source references.
    """

    try:
        text = str(raw_response).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
            text = text.strip()
        result = json.loads(text)

    except (json.JSONDecodeError, TypeError):
        raise RAGOutputError(
            "Model did not return valid JSON."
        ) from None

    required_fields = {
        "status",
        "answer",
        "source_ids"
    }

    if (
        not isinstance(result, dict)
        or set(result.keys()) != required_fields
    ):
        raise RAGOutputError(
            "Invalid RAG response structure."
        )

    status = result["status"]
    answer = result["answer"]
    source_ids = result["source_ids"]

    if status not in ("answered", "insufficient_context"):
        raise RAGOutputError("Invalid response status.")

    if not isinstance(answer, str) or not answer.strip():
        raise RAGOutputError("Invalid answer.")

    if not isinstance(source_ids, list) or not all(
        isinstance(item, str) for item in source_ids
    ):
        raise RAGOutputError("Invalid source IDs.")

    # Build a lookup of chunks actually retrieved.
    available_chunks = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    # Reject fabricated citations.
    for source_id in source_ids:

        if source_id not in available_chunks:
            raise RAGOutputError(
                "Model cited an unknown chunk ID."
            )

    # Handle insufficient knowledge.
    if status == "insufficient_context":

        if source_ids:
            raise RAGOutputError(
                "Insufficient-context response must not cite sources."
            )

        return {
            "status": "insufficient_context",
            "answer": INSUFFICIENT_ANSWER,
            "sources": []
        }

    # A supported answer requires at least one citation.
    if not source_ids:
        raise RAGOutputError(
            "Answered response has no supporting sources."
        )

    sources = []

    # Remove repeated source IDs while retaining order.
    for source_id in dict.fromkeys(source_ids):

        chunk = available_chunks[source_id]

        sources.append({
            "chunk_id": source_id,
            "source": chunk["source"]
        })

    return {
        "status": status,
        "answer": answer.strip(),
        "sources": sources
    }


def ask(question: str, top_k: int = 3):
    """
    Execute the complete RAG workflow.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if len(question) > 2000:
        raise ValueError("Question exceeds 2000 characters.")

    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("Top K must be between 1 and 10.")

    start_time = time.perf_counter()

    # Step 1: Retrieve relevant document chunks.
    chunks = retrieve(question, top_k)

    # Step 2: Handle cases with no retrieved chunks.
    if not chunks:

        result = {
            "status": "insufficient_context",
            "answer": INSUFFICIENT_ANSWER,
            "sources": []
        }

    else:

        # Step 3: Construct context and execute LangChain.
        try:
            raw_response = RAG_CHAIN.invoke({
                "question": question,
                "context": format_context(chunks)
            })
        except Exception as exc:
            raise RuntimeError(
                "The answer model did not respond in time or the chat request failed. "
                "Check that FreeLLMAPI is running and ANSWER_MODEL is a working chat model."
            ) from exc

        # Step 4: Validate answer and citations.
        result = parse_response(raw_response, chunks)

    # Step 5: Measure complete processing time.
    elapsed_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    # Step 6: Return answer and evaluation metadata.
    return {
        "question": question,
        "top_k": top_k,
        "status": result["status"],
        "answer": result["answer"],
        "sources": result["sources"],
        "retrieved_chunks": chunks,
        "answer_model": resolve_answer_model(),
        "elapsed_ms": elapsed_ms
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AI Feature Testing Lab RAG application."
    )

    parser.add_argument("question")

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    try:
        response = ask(
            args.question,
            args.top_k
        )
    except (ValueError, RuntimeError, RAGOutputError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    print(json.dumps(
        response,
        indent=2,
        ensure_ascii=False
    ))
