from functools import lru_cache

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provider keys are all optional — set whichever your MODEL_NAME routes to.
    # LiteLLM picks the right one based on the model prefix (e.g. "openai/...",
    # "mistral/...", "anthropic/..."). Tavily key is required for web search.
    mistral_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    tavily_api_key: SecretStr = Field(...)

    model_name: str = "mistral/mistral-large-latest"
    requests_per_second: float = 0.5
    max_iters: int = 12
    max_attempts_per_field: int = 3

    tavily_default_time_range: str = "year"
    tavily_max_results: int = 5
    tavily_search_depth: str = "basic"

    checkpointer: str = "memory"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
