import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    BASE_URL = os.getenv(
        "FREELLMAPI_BASE_URL",
        "http://127.0.0.1:31415/v1"
    ).rstrip("/")

    API_KEY = os.getenv("FREELLMAPI_KEY")

    ANSWER_MODEL = os.getenv("ANSWER_MODEL")
    EMBED_MODEL = os.getenv("EMBED_MODEL")
    JUDGE_MODEL = os.getenv("JUDGE_MODEL")

    CHAT_JSON_MODE = (
        os.getenv("CHAT_JSON_MODE", "false").lower()
        == "true"
    )