from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""
    qdrant_collection: str = "enterprise_docs"

    # Embeddings
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_size: int = 800
    chunk_overlap: int = 100

    # LLM
    llm_provider: str = "groq"  # "ollama" | "anthropic" | "openai" | "groq"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Ollama : provider local (CPU), désactivé pour l'instant au profit de Groq (cloud,
    # bien plus rapide). A réactiver plus tard sur la machine avec un meilleur GPU en
    # repassant LLM_PROVIDER=ollama dans .env.
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Neo4j (Knowledge Graph)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "ChangeMe_please!"

    # Ingestion
    documents_dir: str = "./data/documents"

    # Conversational memory
    redis_url: str = "redis://localhost:6379/0"
    memory_ttl_seconds: int = 86400 * 30

    # Authentication
    chat_username: str = ""
    chat_password: str = ""
    admin_username: str = ""
    admin_password: str = ""
    session_secret: str = ""
    session_cookie_secure: bool = False

    # Upload safety
    max_upload_size_bytes: int = 25 * 1024 * 1024

    @model_validator(mode="after")
    def validate_production_security(self):
        if self.app_env.lower() in {"production", "prod"}:
            required = {
                "CHAT_USERNAME": self.chat_username,
                "CHAT_PASSWORD": self.chat_password,
                "ADMIN_USERNAME": self.admin_username,
                "ADMIN_PASSWORD": self.admin_password,
                "SESSION_SECRET": self.session_secret,
            }
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise ValueError(f"Missing production security settings: {', '.join(missing)}")
            if self.session_secret in {"ChangeMe_please!", "dev-only-change-me"}:
                raise ValueError("SESSION_SECRET must be changed in production")
            self.session_cookie_secure = True
        return self

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
