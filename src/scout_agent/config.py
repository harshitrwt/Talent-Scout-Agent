import os
from pathlib import Path
from typing import Literal

# pyrefly: ignore[missing-import]
from dotenv import load_dotenv
# pyrefly: ignore[missing-import]
from langchain_core.language_models.chat_models import BaseChatModel

# Load .env from the repository root if present.
_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")

# Search & batching thresholds
MIN_POSTINGS: int = int(os.getenv("MIN_POSTINGS", "15"))
MAX_RETRIES: int = 2
BATCH_SIZE: int = 50

# Confidence cutoffs (posting count thresholds)
CONFIDENCE_HIGH_MIN: int = 30   # 30+ postings -> High
CONFIDENCE_MEDIUM_MIN: int = 10  # 10-29 postings -> Medium; <10 -> Low

# Jobs API configuration
JOBS_PROVIDER: str = os.getenv("JOBS_PROVIDER", "auto").lower()
ADZUNA_APP_ID: str | None = os.getenv("ADZUNA_APP_ID")
ADZUNA_APP_KEY: str | None = os.getenv("ADZUNA_APP_KEY")
ADZUNA_COUNTRY: str = os.getenv("ADZUNA_COUNTRY", "us")
JOBS_API_TIMEOUT_SECONDS: float = float(os.getenv("JOBS_API_TIMEOUT_SECONDS", "15.0"))


def get_confidence_level(posting_count: int) -> Literal["High", "Medium", "Low"]:
    """Map a supporting posting count to a confidence tag."""
    if posting_count >= CONFIDENCE_HIGH_MIN:
        return "High"
    if posting_count >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Initialize the configured chat model from environment variables.

    Supports OpenAI, Anthropic, and Google Gemini. Set LLM_PROVIDER
    ('openai', 'anthropic', or 'google') and optionally LLM_MODEL,
    or let it auto-detect from whichever API key is present in .env.
    """
    provider = os.getenv("LLM_PROVIDER", "").lower()
    model = os.getenv("LLM_MODEL")

    if not provider:
        if os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
            provider = "google"
        else:
            raise ValueError(
                "No LLM API key found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "or GOOGLE_API_KEY in your .env file."
            )

    if provider == "openai":
        # pyrefly: ignore[missing-import]
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)

    if provider == "anthropic":
        # pyrefly: ignore[missing-import]
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model or "claude-3-5-sonnet-latest", temperature=temperature)

    if provider in ("google", "gemini"):
        # pyrefly: ignore[missing-import]
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            model=model or "gemini-2.0-flash",
            temperature=temperature,
            google_api_key=api_key,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")
