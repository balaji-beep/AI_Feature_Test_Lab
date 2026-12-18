"""
Embeddings client for FreeLLMAPI (OpenAI-compatible /embeddings).

Shares BASE_URL, API_KEY, and EMBED_MODEL with the rest of the app (app/config.py).
"""

import math

import httpx

from app.config import Config

# Same order of magnitude as the chat client timeout in app/llm_client.py.
_EMBEDDING_TIMEOUT_SECONDS = 120.0


def get_embedding(text: str) -> list[float]:
    """
    Return a single embedding vector for the given text.

    Raises:
        ValueError: Empty input or an embedding payload we cannot use.
        RuntimeError: Missing config, HTTP failure, timeout, or connection error.
    """
    # --- Input validation ---------------------------------------------------
    # None or whitespace-only text is useless for retrieval; fail before calling the API.
    if text is None:
        raise ValueError("Cannot embed empty text. Provide a non-empty string.")

    cleaned = str(text).strip()
    if not cleaned:
        raise ValueError("Cannot embed empty text. Provide a non-empty string.")

    # Mirror app/llm_client.py: require an API key, but never put the key in error text.
    if not Config.API_KEY:
        raise RuntimeError("FreeLLMAPI API key is missing")

    if not Config.EMBED_MODEL:
        raise RuntimeError(
            "Embedding model is not configured. Set EMBED_MODEL in your environment."
        )

    # --- HTTP request (OpenAI-compatible POST /v1/embeddings) ----------------
    url = f"{Config.BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {Config.API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": Config.EMBED_MODEL,
        "input": cleaned,
    }

    try:
        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=_EMBEDDING_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            "Embeddings request timed out. The server may be overloaded or unreachable."
        ) from exc
    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Could not connect to the embeddings API. Check that the service is running "
            "and FREELLMAPI_BASE_URL is correct."
        ) from exc
    except httpx.HTTPStatusError as exc:
        # Report only the status code — not bodies or headers that might echo secrets.
        raise RuntimeError(
            f"Embeddings API returned HTTP {exc.response.status_code}."
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError("Embeddings request failed due to a network error.") from exc

    # --- Parse and validate response ----------------------------------------
    try:
        body = response.json()
    except ValueError as exc:
        raise ValueError("Embeddings API returned a response that is not valid JSON.") from exc

    raw_vector = _extract_embedding_vector(body)
    _validate_embedding_vector(raw_vector)

    # Normalize to plain floats for downstream vector DB / numpy-style use.
    return [float(v) for v in raw_vector]


def _extract_embedding_vector(body: object) -> list:
    """
    Read the first embedding array from a typical OpenAI-style JSON body:

      { "data": [ { "embedding": [0.1, -0.2, ...] } ] }
    """
    if not isinstance(body, dict):
        raise ValueError(
            "Embeddings API returned an unexpected response shape (expected a JSON object)."
        )

    data = body.get("data")
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("Embeddings API response is missing a non-empty 'data' list.")

    first = data[0]
    if not isinstance(first, dict):
        raise ValueError("Embeddings API returned an invalid item inside 'data'.")

    embedding = first.get("embedding")
    if not isinstance(embedding, list) or len(embedding) == 0:
        raise ValueError("Embeddings API returned an empty or missing 'embedding' vector.")

    return embedding


def _validate_embedding_vector(raw_embedding: list) -> None:
    """
    Reject vectors that would break similarity search (NaN, inf, non-numbers, all zeros).
    """
    for index, value in enumerate(raw_embedding):
        # bool is a subclass of int in Python — exclude True/False from valid floats.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Embedding value at index {index} is not a valid number.")

        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"Embedding value at index {index} is not finite (NaN or infinity)."
            )

    if all(float(v) == 0.0 for v in raw_embedding):
        raise ValueError(
            "Embedding vector is all zeros, which is not usable for similarity search."
        )


def generate_embedding(text: str) -> list[float]:
    """Backward-compatible alias used by app/retriever.py."""
    return get_embedding(text)


if __name__ == "__main__":
    demo_text = "The minimum investment is USD 25,000."
    vector = get_embedding(demo_text)
    print(f"Text: {demo_text}")
    print(f"Dimensions: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")