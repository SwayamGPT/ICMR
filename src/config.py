from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "icmr_password_123"

    llm_api_key: str
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    pdf_dir: str = "./data/icmr_pdfs"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()