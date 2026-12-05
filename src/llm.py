"""LLM calls via the Groq API (free tier). Supports normal and streaming answers."""
import os

from dotenv import load_dotenv

from src.prompt import SYSTEM_PROMPT

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
_client = None


def _get_client():
    global _client
    if _client is None:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file (or Streamlit secrets).")
        _client = Groq(api_key=api_key)
    return _client


def _messages(prompt: str):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


def generate_answer(prompt: str) -> str:
    resp = _get_client().chat.completions.create(model=MODEL, messages=_messages(prompt), temperature=0)
    return (resp.choices[0].message.content or "").strip()


def stream_answer(prompt: str):
    stream = _get_client().chat.completions.create(
        model=MODEL, messages=_messages(prompt), temperature=0, stream=True
    )
    for part in stream:
        token = part.choices[0].delta.content
        if token:
            yield token
