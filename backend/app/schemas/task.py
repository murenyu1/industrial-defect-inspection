import uuid
from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.detection import DetectionResult


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class BatchTask(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = TaskStatus.PENDING
    progress: float = 0.0
    total: int = 0
    finished: int = 0
    results: list[DetectionResult] = []