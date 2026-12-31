"""Central configuration. Every setting can be overridden by an environment variable or a local `.env` file."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (any OpenAI-compatible endpoint, e.g. Ollama at http://localhost:11434/v1). Unset = extractive mode.
    llm_base_url: str | None = None
    llm_model: str = "llama3.1:8b"
    llm_api_key: str = ""
    llm_timeout_s: float = 120.0

    # Retrieval / answering
    retrieval_mode: str = "dense"
    top_k: int = 5  # chosen on dev: 3 -> 5 raised citation recall by 0.09 (local/development.md, Run 4)
    # Top-1 dense (MiniLM cosine) score below which we refuse without calling the LLM.
    # Calibrated on the dev split by eval/calibrate_threshold.py (0.03 below the lowest answerable score);
    # re-calibrate whenever the embedding model, chunking or retrieval mode changes.
    min_retrieval_score: float = 0.41
    regulation_version: str = "2024-12-31"  # eCFR version date of the ingested text
    prompt_version: str = "answer_v2"


settings = Settings()
