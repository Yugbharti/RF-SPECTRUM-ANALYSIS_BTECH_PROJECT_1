from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from .env or environment variables."""

    app_name: str = "RF Spectrum Intelligence Platform"
    app_version: str = "0.2.0"
    api_prefix: str = "/api"

    base_dir: Path = Path(__file__).resolve().parent.parent.parent
    samples_dir: Path = base_dir / "datasets" / "samples"
    trained_models_dir: Path = base_dir / "trained_models"

    # PostgreSQL (required; never falls back to SQLite)
    database_url: str = Field(default="")
    database_url_unpooled: str | None = Field(default=None)
    test_database_url: str | None = Field(default=None)

    # Neon Object Storage (S3-compatible)
    aws_access_key_id: str | None = Field(default=None)
    aws_secret_access_key: str | None = Field(default=None)
    aws_endpoint_url_s3: str | None = Field(default=None)
    aws_region: str = Field(default="us-east-1")
    neon_bucket_name: str = Field(default="uploads")

    # Persistent file storage outside the repository
    data_dir: Path = Field(default=Path.home() / "rfsi-data")
    backup_dir: Path = Field(default=Path.home() / "rfsi-backups")

    max_upload_mb: int = 100
    max_analysis_samples: int = 2**20  # 1,048,576 samples
    min_signal_samples: int = 1024

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    report_backend: str = "template"
    use_ollama_reports: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_s: float = 8.0

    model_config = SettingsConfigDict(
        env_file=(str(_REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb) * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def data_models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_data_dirs(self) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.data_models_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
