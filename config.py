import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent


def env_path(name, default):
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else BASE_DIR / value


def env_list(name, default):
    raw = os.getenv(name, "")
    if not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
    APP_API_KEY = os.getenv("APP_API_KEY", "").strip()

    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/LaBSE")
    DEVICE = os.getenv("DEVICE", "auto").lower()
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", "40"))

    DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
    CANDIDATE_K = int(os.getenv("CANDIDATE_K", "30"))
    RRF_K = int(os.getenv("RRF_K", "60"))

    USE_KNOWLEDGE_BASE = os.getenv("USE_KNOWLEDGE_BASE", "true").lower() == "true"
    #MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SIMILARITY_SCORE", "0.45"))
    #MIN_BM25_SCORE = float(os.getenv("MIN_BM25_SCORE", "1.5"))

    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "100")) * 1024 * 1024

    UPLOAD_DIR = env_path("UPLOAD_DIR", "data/uploads")
    DATABASE_PATH = env_path("DATABASE_PATH", "data/hybrid_rag.sqlite3")
    FAISS_INDEX_PATH = env_path("FAISS_INDEX_PATH", "data/index/labse.faiss")

    ENABLE_OCR = os.getenv("ENABLE_OCR", "false").lower() == "true"
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
    OCR_LANG = os.getenv("OCR_LANG", "ben+eng")

    # OpenAI API & Customer Service Token Engineering Budgets
    LLM_ENABLED = os.getenv("LLM_ENABLED", "true").lower() == "true"
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
    LLM_API_KEY = os.getenv("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "")).strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-6-luna").strip()
    LLM_FALLBACK_MODELS = env_list(
        "LLM_FALLBACK_MODELS",
        ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"],
    )
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "320"))
    LLM_MAX_INPUT_TOKENS = int(os.getenv("LLM_MAX_INPUT_TOKENS", "850"))
    LLM_MAX_CONTEXT_CHARS = int(os.getenv("LLM_MAX_CONTEXT_CHARS", "550"))
    LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none").strip()
    LLM_CACHE_TTL_SEC = int(os.getenv("LLM_CACHE_TTL_SEC", "3600"))
    LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "45"))