import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY was not found. Add it to a .env file in the project root."
        )
    return ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    max_output_tokens=2048,
    thinking_level="minimal",
    google_api_key=api_key,
)
