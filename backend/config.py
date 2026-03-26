from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    gemini_api_key: str
    allowed_origins: list[str] = ["http://localhost:3000"]
    max_search_results: int = 5
    scrape_timeout: int = 10
    scrape_char_limit: int = 3000
    rate_limit_per_minute: int = 10

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
