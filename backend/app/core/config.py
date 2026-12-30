"""全局配置：统一从环境变量 / 项目根目录 .env 读取。

新增配置项必须先改根目录 .env.example，再在这里加字段（AGENTS.md §5）。
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> 上溯 4 级到项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- VLM（火山方舟 Ark，OpenAI 兼容接口）----
    vlm_provider: str = "ark"
    vlm_api_key: str = ""
    vlm_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    vlm_model: str = ""
    vlm_timeout_seconds: float = 30.0

    # ---- 服务 ----
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    database_url: str = "sqlite:///./data/app.db"
    upload_dir: str = "uploads"

    # ---- Celery / Redis（集成阶段启用，骨架用进程内任务队列）----
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"

    # ---- 模型开关 / 阈值 ----
    enable_vlm: bool = True
    enable_weak_pipeline: bool = True
    conf_threshold: float = 0.45
    anomaly_threshold: float = 0.5

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / "models"

    @property
    def upload_path(self) -> Path:
        p = PROJECT_ROOT / self.upload_dir
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()