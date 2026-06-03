from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    app_port: int = 8001
    log_level: str = "INFO"

    postgres_dsn: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str

    redis_url: str
    cache_ttl_seconds: int = 300

    model_checkpoint: str = "runs/best.ckpt"
    embedding_dim: int = 512
    device: str = "cpu"

    internal_api_token: str
    human_review_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
