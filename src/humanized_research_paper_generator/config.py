import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
HUMANIZER_TEMPERATURE = float(os.getenv("HUMANIZER_TEMPERATURE", "0.9"))

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
CHROMA_PERSIST_PATH = os.getenv("CHROMA_PERSIST_PATH", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "research_papers")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "2"))


def _require_api_key() -> str:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return GROQ_API_KEY


def build_llm(temperature: float | None = None) -> ChatGroq:
    return ChatGroq(
        groq_api_key=_require_api_key(),
        model=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE if temperature is None else temperature,
    )


llm = build_llm()
humanizer_llm = build_llm(temperature=HUMANIZER_TEMPERATURE)
