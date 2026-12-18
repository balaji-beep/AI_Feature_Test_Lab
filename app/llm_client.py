import requests

from app.config import Config


def generate_answer(question: str) -> str:

    if not Config.API_KEY:
        raise RuntimeError("FreeLLMAPI API key is missing")

    url = f"{Config.BASE_URL}/chat/completions"

    headers = {
        "Authorization": f"Bearer {Config.API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": Config.ANSWER_MODEL,
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    return result["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(generate_answer(
        "Explain artificial intelligence in one sentence."
    ))