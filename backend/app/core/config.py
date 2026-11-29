from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralized app configuration.
    pydantic-settings automatically reads values from environment
    variables (or a .env file) and validates their types.
    """

    OPENAI_API_KEY: str
    DATABASE_URL: str
    QDRANT_URL: str

    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Instantiate once, import this everywhere else.
settings = Settings()
