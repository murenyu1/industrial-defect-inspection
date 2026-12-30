import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"


class VlmStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"      # 调用失败，主流程不阻断
    DISABLED = "disabled"  # 未配置 / 未启用


class Report(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    summary: str = ""
    severity: Severity = Severity.NONE
    suggestions: list[str] = []
    vlm_status: VlmStatus = VlmStatus.DISABLED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))