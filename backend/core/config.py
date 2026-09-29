import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Adaptive Vector Index Optimizer"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./vector_optimizer.db")

    class Config:
        env_file = ".env"

settings = Settings()
