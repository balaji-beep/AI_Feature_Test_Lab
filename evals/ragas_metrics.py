import asyncio
import os

# Disable usage tracking before importing RAGAS.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import instructor

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
)

from app.config import Config

# FreeLLMAPI "auto" can stall on instructor/JSON judge calls until the client times out.
_FALLBACK_JUDGE_MODEL = "gpt-oss-20b"


def resolve_judge_model() -> str:
    """Use a concrete chat model when JUDGE_MODEL is missing or set to auto."""
    configured = (Config.JUDGE_MODEL or "").strip()
    if not configured or configured.lower() == "auto":
        return _FALLBACK_JUDGE_MODEL
    return configured


def create_client():
    """Connect to the existing FreeLLMAPI gateway."""

    return AsyncOpenAI(
        base_url=Config.BASE_URL,
        api_key=Config.API_KEY,
        timeout=45.0,
        max_retries=2,
    )


def create_metrics(client):
    """Configure reusable RAGAS evaluation metrics."""

    judge = llm_factory(
        resolve_judge_model(),
        provider="openai",
        client=client,
        adapter="instructor",
        mode=instructor.Mode.MD_JSON,
        temperature=0,
    )

    embeddings = embedding_factory(
        "openai",
        model=Config.EMBED_MODEL,
        client=client,
    )

    return {
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(
            llm=judge,
            embeddings=embeddings,
        ),
    }


async def smoke_test():
    """Verify that the judge detects unsupported claims."""

    async with create_client() as client:

        metrics = create_metrics(client)

        question = "What is the minimum investment?"

        context = [
            "The minimum investment amount is $50,000."
        ]

        correct_answer = (
            "The minimum investment is $50,000."
        )

        incorrect_answer = (
            "The minimum investment is $100,000."
        )

        print(f"Judge model: {resolve_judge_model()}")
        print(f"Embedding model: {Config.EMBED_MODEL}")
        print("Scoring faithfulness and answer relevancy...")

        # Score sequentially so the local gateway is not flooded with parallel judge calls.
        good = await metrics["faithfulness"].ascore(
            user_input=question,
            response=correct_answer,
            retrieved_contexts=context,
        )

        bad = await metrics["faithfulness"].ascore(
            user_input=question,
            response=incorrect_answer,
            retrieved_contexts=context,
        )

        relevant = await metrics["answer_relevancy"].ascore(
            user_input=question,
            response=correct_answer,
        )

        print(f"Grounded answer: {good.value:.4f}")
        print(f"Incorrect answer: {bad.value:.4f}")
        print(f"Answer relevancy: {relevant.value:.4f}")

        if not (good.value > bad.value):
            raise RuntimeError(
                "Judge calibration failed."
            )

        print("RAGAS smoke test passed.")


if __name__ == "__main__":
    asyncio.run(smoke_test())
